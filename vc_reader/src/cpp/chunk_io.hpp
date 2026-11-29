// Box geometry, copies, file reads (pread slabs, cached mmaps) and atomic writes.
#pragma once

#include "reader_types.hpp"
#include "atomic_file.hpp"
#include "lru.hpp"
#include "platform_io.hpp"
#include "coordination_trace.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vcr {

// Byte strides of a C-order array.
inline Index c_strides(const Index& shape, std::size_t itemsize)
{
    Index s(shape.size());
    std::int64_t acc = static_cast<std::int64_t>(itemsize);
    for (std::size_t d = shape.size(); d-- > 0;) {
        s[d] = acc;
        acc *= shape[d];
    }
    return s;
}

// Byte offset of element `lo` in an array with byte strides `strides`.
inline std::int64_t offset_of(const Index& lo, const Index& strides)
{
    std::int64_t off = 0;
    for (std::size_t i = 0; i < lo.size(); ++i)
        off += lo[i] * strides[i];
    return off;
}

// Copies a box of `extent` elements. `s` and `d` point at the box's first
// element in the source and destination, which have byte strides `ss` and `ds`.
// Each innermost row is one memcpy. Every extent must be positive.
inline void copy_box(const std::uint8_t* s, const Index& ss, std::uint8_t* d, const Index& ds, const Index& extent,
                     std::size_t itemsize)
{
    std::size_t nd = extent.size();
    std::size_t run = static_cast<std::size_t>(extent[nd - 1]) * itemsize;
    // Fold axes only when both arrays are contiguous across their rows.
    // Whole chunks then use one memcpy instead of thousands of short copies.
    while (nd > 1 && ss[nd - 2] == static_cast<std::int64_t>(run) &&
                     ds[nd - 2] == static_cast<std::int64_t>(run)) {
        --nd;
        run *= static_cast<std::size_t>(extent[nd - 1]);
    }
    if (nd == 1) {
        std::memcpy(d, s, run);
        return;
    }
    if (nd <= 3) {
        const std::int64_t planes = nd == 3 ? extent[0] : 1;
        const auto rows = [&]<std::size_t N>(std::integral_constant<std::size_t, N>) {
            for (std::int64_t z = 0; z < planes; ++z) {
                const auto* src = s + (nd == 3 ? z * ss[0] : 0);
                auto* dst = d + (nd == 3 ? z * ds[0] : 0);
                for (std::int64_t y = 0; y < extent[nd - 2]; ++y)
                    std::memcpy(dst + y * ds[nd - 2], src + y * ss[nd - 2], N ? N : run);
            }
        };
        // Short rows (sub-chunk blocks) are inlined fixed-size copies, not library calls.
        switch (run) {
        case 16: rows(std::integral_constant<std::size_t, 16>{}); break;
        case 32: rows(std::integral_constant<std::size_t, 32>{}); break;
        case 64: rows(std::integral_constant<std::size_t, 64>{}); break;
        case 128: rows(std::integral_constant<std::size_t, 128>{}); break;
        default: rows(std::integral_constant<std::size_t, 0>{});
        }
        return;
    }
    Index pos(nd - 1, 0);  // position over every axis but the last
    for (;;) {
        std::memcpy(d, s, run);
        std::size_t ax = nd - 1;
        for (;;) {
            if (ax-- == 0)
                return;
            if (++pos[ax] < extent[ax]) {
                s += ss[ax];
                d += ds[ax];
                break;
            }
            s -= (extent[ax] - 1) * ss[ax];
            d -= (extent[ax] - 1) * ds[ax];
            pos[ax] = 0;
        }
    }
}

// Writes `count` copies of the element `fill` from d on.
inline void fill_elements(std::uint8_t* d, std::size_t count, const std::vector<std::uint8_t>& fill)
{
    const std::size_t total = count * fill.size();
    if (total == 0)
        return;
    std::memcpy(d, fill.data(), fill.size());
    for (std::size_t done = fill.size(); done < total;) {  // double the filled prefix
        const std::size_t n = std::min(done, total - done);
        std::memcpy(d + done, d, n);
        done += n;
    }
}

// Fills a box of `extent` elements starting at `d` (strides `ds`) with the fill pattern.
inline void fill_box(std::uint8_t* d, const Index& ds, const Index& extent, const std::vector<std::uint8_t>& fill)
{
    const std::size_t nd = extent.size();
    const std::size_t itemsize = fill.size();
    std::vector<std::uint8_t> row(static_cast<std::size_t>(extent[nd - 1]) * itemsize);
    fill_elements(row.data(), static_cast<std::size_t>(extent[nd - 1]), fill);
    Index ss(nd, 0);  // every row of the "source" is the same row
    ss[nd - 1] = static_cast<std::int64_t>(itemsize);
    copy_box(row.data(), ss, d, ds, extent, itemsize);
}

class File {
public:
    File() = default;
    explicit File(int fd) : fd_(fd) {}
    File(File&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    File& operator=(File&& o) noexcept { std::swap(fd_, o.fd_); return *this; }
    ~File() { if (fd_ >= 0) { diagnostics::SourceElapsed elapsed(diagnostics::SchedulerMetric::FileClose); ::close(fd_); } }
    int fd() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }

    // Opens for reading; an empty File if it does not exist.
    static File open_read(const std::string& path)
    {
        diagnostics::SourceElapsed elapsed(diagnostics::SchedulerMetric::FileOpen);
        const int fd = platform::open_file(utf8Path(path), O_RDONLY);
        if (fd < 0 && errno != ENOENT && errno != ENOTDIR)
            throw std::system_error(errno, std::generic_category(), "open " + path);
        return File(fd);
    }

private:
    int fd_ = -1;
};

inline bool exists(const std::string& path)
{
    std::error_code error;
    return std::filesystem::exists(utf8Path(path), error);
}

// Reads exactly n bytes at offset; throws on a short read.
inline void pread_exact(int fd, std::uint8_t* dst, std::size_t n, std::int64_t offset, const std::string& what)
{
    diagnostics::SourceElapsed elapsed(diagnostics::SchedulerMetric::FileRead,n);
    std::size_t got = 0;
    while (got < n) {
        const auto k = platform::pread(fd, dst + got, n - got, offset + static_cast<std::int64_t>(got));
        if (k < 0) {
            if (errno == EINTR)
                continue;
            throw std::system_error(errno, std::generic_category(), "read " + what);
        }
        if (k == 0)
            throw std::runtime_error(what + ": file is shorter than a chunk");
        got += static_cast<std::size_t>(k);
    }
}

inline std::vector<std::uint8_t> read_whole(int fd, const std::string& what)
{
    platform::FileStat st;
    if (platform::fstat(fd, st) != 0)
        throw std::system_error(errno, std::generic_category(), "stat " + what);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(st.size));
    if (!data.empty())
        pread_exact(fd, data.data(), data.size(), 0, what);
    return data;
}

inline void hint_willneed(int fd, std::int64_t offset, std::int64_t length)
{
#if defined(POSIX_FADV_WILLNEED)
    ::posix_fadvise(fd, offset, length, POSIX_FADV_WILLNEED);
#else
    (void)fd; (void)offset; (void)length;
#endif
}

inline bool same_file_stat(const platform::FileStat& a, const platform::FileStat& b) noexcept
{
    return a.regular == b.regular &&
           a.device == b.device &&
           a.inode == b.inode &&
           a.size == b.size &&
           a.modified.seconds == b.modified.seconds &&
           a.modified.nanoseconds == b.modified.nanoseconds &&
           a.changed.seconds == b.changed.seconds &&
           a.changed.nanoseconds == b.changed.nanoseconds;
}

// LRU of read-only file mappings, so repeated reads of a chunk need no mmap/munmap.
class MapCache {
public:
    struct Mapping {
        const std::uint8_t* data = nullptr;
        std::size_t size = 0;
        std::uint64_t seq = 0;
        platform::FileStat stat{};
        ~Mapping() { if (data) platform::unmap(data, size); }
    };
    using MappingPtr = std::shared_ptr<const Mapping>;

    explicit MapCache(std::size_t capacity) : entries_(capacity) {}

    std::uint64_t current_seq() const noexcept { return put_seq_.load(std::memory_order_acquire); }

    void erase(const std::string& path)
    {
        std::lock_guard lock(mutex_);
        entries_.erase(path);
    }

    MappingPtr peek_preexisting(const std::string& path, std::uint64_t max_seq)
    {
        std::lock_guard lock(mutex_);
        if (const auto* value = entries_.get(path); value && *value && (*value)->seq <= max_seq)
            return *value;
        return nullptr;
    }

    // The mapping of `path` (nullptr if the file does not exist).
    MappingPtr get(const std::string& path, bool& fresh)
    {
        fresh = false;
        {
            std::lock_guard lock(mutex_);
            if (const auto* value = entries_.get(path)) return *value;
        }
        File f = File::open_read(path);
        if (!f)
            return nullptr;
        platform::FileStat st;
        if (platform::fstat(f.fd(), st) != 0)
            throw std::system_error(errno, std::generic_category(), "stat " + path);
        if (!st.regular)
            return nullptr;
        auto m = std::make_shared<Mapping>();
        m->size = static_cast<std::size_t>(st.size);
        m->stat = st;
        if (m->size) {
            m->data = platform::map_read(f.fd(), m->size);
            if (!m->data)
                throw std::system_error(errno, std::generic_category(), "mmap " + path);
        }
        std::lock_guard lock(mutex_);
        if (const auto* value = entries_.get(path)) return *value;
        m->seq = put_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
        entries_.put(path, m, 1);
        fresh = true;
        return m;
    }

    // Maps an already-opened, stat-verified descriptor without reopening `path`.
    MappingPtr get_from_fd(const std::string& path, int fd, const platform::FileStat& st, bool& fresh)
    {
        fresh = false;
        auto same_stat = [&](const Mapping& existing) {
            return st.inode != 0 && same_file_stat(existing.stat, st);
        };
        {
            std::lock_guard lock(mutex_);
            if (const auto* value = entries_.get(path); value && same_stat(**value))
                return *value;
        }
        auto m = std::make_shared<Mapping>();
        m->size = static_cast<std::size_t>(st.size);
        m->stat = st;
        if (m->size) {
            m->data = platform::map_read(fd, m->size);
            if (!m->data)
                throw std::system_error(errno, std::generic_category(), "mmap " + path);
        }
        std::lock_guard lock(mutex_);
        if (const auto* value = entries_.get(path); value && same_stat(**value))
            return *value;
        m->seq = put_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
        entries_.put(path, m, 1);
        fresh = true;
        return m;
    }

private:
    Lru<MappingPtr> entries_;
    std::mutex mutex_;
    std::atomic<std::uint64_t> put_seq_{0};
};

}  // namespace vcr
