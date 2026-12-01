// Atomic file publication shared by catalog, image, and chunk writers.
#pragma once
#include "platform_io.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace vcr {

inline std::int64_t current_realtime_ns() noexcept
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// What a cache publication reports to its after-publish callback: the post-rename FileStat,
// the time right after the rename, and the publication log's (epoch, sequence) of the cache
// root (0 when published without a log, or when the log's finalize failed).
struct PublishInfo {
    platform::FileStat stat{};
    std::int64_t rename_ns = 0;
    std::uint64_t pub_epoch_id = 0;
    std::uint64_t pub_seq = 0;
};

// One cache layer's publication log as a read's snapshot saw it, without exposing <sqlite3.h>.
// has_sqlite: the log existed at the snapshot, at (sqlite_epoch_id, sqlite_start_seq).
// check_sqlite(st, epoch, start_seq, force_lookup, out_evicted_after, out_unchanged): see
// SqlitePubReader::check_published_after; also set when the log did not exist yet
// (epoch 0: anything it records later was published after the snapshot).
struct DiskLayerSnapshot {
    std::string layer_root;
    bool has_sqlite = false;
    std::uint64_t sqlite_epoch_id = 0;
    std::uint64_t sqlite_start_seq = 0;
    std::function<std::optional<bool>(const platform::FileStat&, std::uint64_t, std::uint64_t,
                                      bool, bool&, bool&)> check_sqlite;
    // same_publication(st, token): whether `st` is still the publication reserved as `token`
    // that the snapshot saw at its target (see SqlitePubReader::same_publication).
    std::function<bool(const platform::FileStat&, std::int64_t)> same_publication;
};

// A file seen at its pending target during the snapshot, with its reservation token.
struct InflightCapture {
    platform::FileStat st{};
    std::int64_t token = 0;
};

// Which cache files a read may trust without verification: those visible when it started.
// start_realtime_ns: the wall clock at the snapshot, only for files no log describes.
// preexisting_inflight: files whose publication was pending at the snapshot but whose rename
//   had already made them visible (pre-existing whatever their finalize does later).
// pending_unseen: identities (device, inode) of publications pending at the snapshot whose
//   files were not visible yet: if a read meets one, it was renamed after the snapshot.
struct DiskVisibilitySnapshot {
    std::int64_t start_realtime_ns = 0;
    std::vector<InflightCapture> preexisting_inflight;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pending_unseen;
    std::vector<DiskLayerSnapshot> layers;

    // Identity (device, inode, size) and the ctime the snapshot saw (nothing changes a published
    // file's ctime; a non-participating writer reusing the inode almost always does). A
    // participant reusing the inode is told apart by its reservation (same_publication).
    const InflightCapture* find_preexisting_inflight(const platform::FileStat& st) const noexcept
    {
        if (st.inode == 0)
            return nullptr;
        for (const auto& cap : preexisting_inflight)
            if (st.device == cap.st.device && st.inode == cap.st.inode && st.size == cap.st.size &&
                st.changed.seconds == cap.st.changed.seconds && st.changed.nanoseconds == cap.st.changed.nanoseconds)
                return &cap;
        return nullptr;
    }

    bool was_preexisting_inflight(const platform::FileStat& st) const noexcept
    {
        return find_preexisting_inflight(st) != nullptr;
    }

    bool was_pending_unseen(const platform::FileStat& st) const noexcept
    {
        if (st.inode == 0)
            return false;
        for (const auto& [device, inode] : pending_unseen)
            if (st.device == device && st.inode == inode)
                return true;
        return false;
    }

    const DiskLayerSnapshot* find_layer(const std::string& layer_root) const noexcept
    {
        for (const auto& l : layers)
            if (l.layer_root == layer_root)
                return &l;
        return nullptr;
    }
};
// The temporary name a write of `path` is published from: <path>.tmp.<process>.<thread>, two
// decimal numbers, so an abandoned one is recognisable by name. The process part is a random
// tag rather than the pid: containers reuse pids while sharing a cache directory, and an
// interrupted run must not collide with a later writer's temporary. A forked child draws its
// own tag: it inherits the parent's, and its forking thread keeps the parent thread's id.
inline std::string temporary_path(const std::string& path)
{
    thread_local long tag_pid = -1;
    thread_local std::uint64_t process = 0;
    if (const long pid = platform::process_id(); tag_pid != pid) {
        process = platform::random_u64();
        tag_pid = pid;
    }
    return path + ".tmp." + std::to_string(process) + "." +
           std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

// Writes `data` to `path` atomically (temporary file + rename), creating parent directories.
// Shared atomic publication for chunk buffers, documents and streamed image files.
class AtomicFile {
public:
    explicit AtomicFile(const std::string& path) : path_(path)
    {
        const auto parent = utf8Path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        tmp_ = vcr::temporary_path(path);
        fd_ = platform::open_file(utf8Path(tmp_), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "create " + tmp_);
    }
    ~AtomicFile() { if (fd_ >= 0) ::close(fd_); if (!tmp_.empty()) { std::error_code ignored; std::filesystem::remove(utf8Path(tmp_), ignored); } }
    AtomicFile(const AtomicFile&) = delete;
    AtomicFile& operator=(const AtomicFile&) = delete;
    int fd() const noexcept { return fd_; }
    const std::string& temporary_path() const noexcept { return tmp_; }
    void reset()
    {
        if (::ftruncate(fd_, 0) || ::lseek(fd_, 0, SEEK_SET) < 0)
            throw std::system_error(errno, std::generic_category(), "truncate " + tmp_);
    }
    void write(const std::uint8_t* data, std::size_t n)
    {
        for (std::size_t done = 0; done < n;) {
            // At most 1 GiB per call: Windows write() takes a 32-bit count.
            const auto k = ::write(fd_, data+done, std::min<std::size_t>(n-done, std::size_t(1) << 30));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::system_error(k < 0 ? errno : EIO, std::generic_category(), "write " + tmp_);
            done += static_cast<std::size_t>(k);
        }
    }
    // Renames the temporary over `path`. `durable` first syncs the file to disk and, after
    // the rename, its directory, so the published file survives a crash; otherwise the OS
    // writes back in its own time (chunk and cache writes). When `published_stat` is given,
    // fills it with the published file's FileStat (post-rename ctime included) and returns
    // whether that worked; `published_ns` receives the wall clock right after the rename.
    // temporary_path() is empty once the rename happened, also when an error follows it.
    bool publish(bool durable = false, platform::FileStat* published_stat = nullptr,
                 std::int64_t* published_ns = nullptr)
    {
        if (durable && platform::fsync(fd_)) throw std::system_error(errno, std::generic_category(), "fsync " + tmp_);
        const int fd = fd_;
        fd_ = -1;
        bool stat_ok = false;
#ifdef _WIN32
        platform::FileStat pre_stat{};
        const bool have_pre = published_stat && platform::fstat(fd, pre_stat) == 0;
        if (::close(fd)) throw std::system_error(errno, std::generic_category(), "close " + tmp_);
        platform::replace_file(utf8Path(tmp_), utf8Path(path_), durable);
        if (published_ns)
            *published_ns = current_realtime_ns();
        tmp_.clear();
        if (published_stat) {
            const int rfd = platform::open_file(utf8Path(path_), O_RDONLY);
            if (rfd >= 0) {
                platform::FileStat post{};
                if (platform::fstat(rfd, post) == 0 &&
                    (!have_pre || pre_stat.inode == 0 ||
                     (post.device == pre_stat.device && post.inode == pre_stat.inode))) {
                    *published_stat = post;
                    stat_ok = true;
                }
                ::close(rfd);
            }
        }
#else
        try {
            platform::replace_file(utf8Path(tmp_), utf8Path(path_), durable);
        } catch (...) {
            ::close(fd);
            throw;
        }
        if (published_ns)
            *published_ns = current_realtime_ns();
        tmp_.clear();
        if (published_stat)
            stat_ok = platform::fstat(fd, *published_stat) == 0;
        if (::close(fd)) throw std::system_error(errno, std::generic_category(), "close " + path_);
#endif
        if (durable) {
            const auto parent = utf8Path(path_).parent_path();
            platform::sync_directory(parent.empty() ? std::filesystem::path(".") : parent, path_);
        }
        return stat_ok;
    }
private:
    std::string path_, tmp_;
    int fd_ = -1;
};

inline void atomic_write(const std::string& path, const std::uint8_t* data, std::size_t n,
                         const std::function<void(const platform::FileStat&)>& after_publish = {})
{
    AtomicFile file(path);
    file.write(data, n);
    platform::FileStat st;
    if (file.publish(false, after_publish ? &st : nullptr) && after_publish)
        after_publish(st);
}

// An atomic write outside any cache publication log (pub_epoch_id 0).
inline void atomic_write_published(const std::string& path, const std::uint8_t* data, std::size_t n,
                                   const std::function<void(const PublishInfo&)>& after_publish = {})
{
    AtomicFile file(path);
    if (n > 0 && data)
        file.write(data, n);
    PublishInfo info{};
    if (file.publish(false, after_publish ? &info.stat : nullptr, &info.rename_ns) && after_publish)
        after_publish(info);
}

} // namespace vcr
