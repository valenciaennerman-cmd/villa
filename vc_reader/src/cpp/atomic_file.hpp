// Atomic file publication shared by catalog, image, and chunk writers.
#pragma once
#include "platform_io.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <system_error>
#include <thread>

namespace vcr {
// The temporary name a write of `path` is published from: <path>.tmp.<process>.<thread>, two
// decimal numbers, so an abandoned one is recognisable by name. The process part is a random
// tag rather than the pid: containers reuse pids while sharing a cache directory, and an
// interrupted run must not collide with a later writer's temporary.
inline std::string temporary_path(const std::string& path)
{
    static const std::uint64_t process = std::random_device{}() | (std::uint64_t(std::random_device{}()) << 32);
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
    // writes back in its own time (chunk and cache writes). When `before_rename` is given,
    // invokes it with the temporary file's pre-rename FileStat immediately before `replace_file`
    // (while the temporary's `(device, inode)` is still unique and unpublished). When
    // `published_stat` is given, fills it with the post-rename FileStat (including updated
    // ctime) and returns true on success.
    bool publish(bool durable = false, platform::FileStat* published_stat = nullptr,
                 const std::function<void(const platform::FileStat&)>& before_rename = {})
    {
        if (durable && platform::fsync(fd_)) throw std::system_error(errno, std::generic_category(), "fsync " + tmp_);
        const int fd = fd_;
        fd_ = -1;
        bool stat_ok = false;
#ifdef _WIN32
        platform::FileStat pre_stat{};
        const bool have_pre = (before_rename || published_stat) && platform::fstat(fd, pre_stat) == 0;
        if (before_rename && have_pre)
            before_rename(pre_stat);
        if (::close(fd)) throw std::system_error(errno, std::generic_category(), "close " + tmp_);
        platform::replace_file(utf8Path(tmp_), utf8Path(path_), durable);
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
        if (before_rename) {
            platform::FileStat pre_stat{};
            if (platform::fstat(fd, pre_stat) == 0)
                before_rename(pre_stat);
        }
        try {
            platform::replace_file(utf8Path(tmp_), utf8Path(path_), durable);
        } catch (...) {
            ::close(fd);
            throw;
        }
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
                         const std::function<void(const platform::FileStat&)>& after_publish = {},
                         const std::function<void(const platform::FileStat&)>& before_rename = {})
{
    AtomicFile file(path);
    file.write(data, n);
    platform::FileStat st;
    if (file.publish(false, after_publish ? &st : nullptr, before_rename) && after_publish)
        after_publish(st);
}

} // namespace vcr
