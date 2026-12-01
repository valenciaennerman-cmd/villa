// Process-local policy shared by every live reader of one array identity,
// plus bounded in-process (L1) and cross-process (L2) disk-cache provenance stores.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif
#include "atomic_file.hpp"
#include "lru.hpp"
#include "platform_io.hpp"
#include "sigv4.hpp"
#include "single_flight.hpp"
#include "memory_cache.hpp"
#include "channel_decode.hpp"

namespace vcr {

inline bool disk_entry_published_after(const std::string& layer_root, const platform::FileStat& st,
                                       const std::string& shard_path, const std::string& chunk_key,
                                       bool is_missing, const DiskVisibilitySnapshot& snap);

struct DiskSourceInfo {
    bool valid = false;
    bool is_local_array = false;
    bool is_missing = false;
    std::string layer_root;
    std::string shard_path;
    std::string chunk_key;
    platform::FileStat stat{};

    bool preexisting_for(const DiskVisibilitySnapshot& snap) const
    {
        if (!valid)
            return false;
        if (is_local_array)
            return true;
        return !disk_entry_published_after(layer_root, stat, shard_path, chunk_key, is_missing, snap);
    }
};

struct ChannelProvenance {
    ProvenancePtr provenance;
    std::uint64_t cache_seq = 0;
    std::uint64_t wb_gen = 0;
    const void* wb_source = nullptr;
    bool from_unprovenanced_cache = false;
    DiskSourceInfo disk_source{};

    bool preexisting_for(std::uint64_t mem_start_seq, std::uint64_t wb_start_gen,
                         const DiskVisibilitySnapshot& disk_snap,
                         const MemoryCache* load_cache, const MemoryCache* caller_cache,
                         const void* caller_wb) const
    {
        if (cache_seq != 0 && caller_cache && load_cache == caller_cache)
            return cache_seq <= mem_start_seq;
        if (wb_gen != 0 && caller_wb && wb_source == caller_wb)
            return wb_gen <= wb_start_gen;
        if (disk_source.valid)
            return disk_source.preexisting_for(disk_snap);
        return false;
    }
};

struct ChunkLoad {
    bool available=true,complete=false;
    ChunkPtr whole;
    std::vector<DecodedChannel> channels;
    std::vector<ChannelProvenance> channel_provenance;
    std::shared_ptr<MemoryCache> cache;
    std::uint64_t cache_seq = 0;
    std::uint64_t wb_gen = 0;
    const void* wb_source = nullptr;
    DiskSourceInfo disk_source{};
    // Immutable remote-shard revision provenance for full-read consistency across SingleFlight joins.
    ProvenancePtr provenance;
    // True when this load was fulfilled from an unprovenanced cache entry (e.g. an external
    // disk file without matching provenance) rather than a remote shard or provenanced entry.
    bool from_unprovenanced_cache=false;

    bool preexisting_for(std::uint64_t mem_start_seq, std::uint64_t wb_start_gen,
                         const DiskVisibilitySnapshot& disk_snap,
                         const MemoryCache* caller_cache, const void* caller_wb) const
    {
        if (cache_seq != 0 && caller_cache && cache.get() == caller_cache)
            return cache_seq <= mem_start_seq;
        if (wb_gen != 0 && caller_wb && wb_source == caller_wb)
            return wb_gen <= wb_start_gen;
        if (disk_source.valid)
            return disk_source.preexisting_for(disk_snap);
        return false;
    }
};

using ContentDigest = std::array<std::uint64_t, 2>;
using ShardId = Sha256::Digest;

// Domain-separated SHA-256 identity of a shard location for on-disk provenance.
// Never persists raw query strings or URL credentials while keeping distinct
// query-selected resources strictly isolated across processes.
inline ShardId persisted_shard_id(std::string_view shard_path) noexcept
{
    Sha256 hash;
    static constexpr char kDomain[] = "vc_reader.disk_provenance.shard_id.v1\0";
    hash.update(kDomain, sizeof(kDomain) - 1);
    hash.update(shard_path.data(), shard_path.size());
    return hash.finish();
}

inline std::uint64_t fmix64(std::uint64_t k) noexcept
{
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

// Deterministic 128-bit content hash (MurmurHash3_x64_128) used to bind during-session
// disk-cache payload bytes to their published remote-shard revision provenance.
inline ContentDigest hash_bytes_128(const std::uint8_t* data, std::size_t len,
                                    std::uint64_t seed = 0x56435250524f5631ULL) noexcept
{
    constexpr std::uint64_t c1 = 0x87c37b91114253d5ULL;
    constexpr std::uint64_t c2 = 0x4cf5ad432745937fULL;
    std::uint64_t h1 = seed, h2 = seed ^ 0x9e3779b97f4a7c15ULL;
    const std::size_t blocks = len / 16;
    for (std::size_t i = 0; i < blocks; ++i) {
        std::uint64_t k1 = 0, k2 = 0;
        std::memcpy(&k1, data + i * 16, 8);
        std::memcpy(&k2, data + i * 16 + 8, 8);
        k1 *= c1; k1 = std::rotl(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = std::rotl(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729ULL;
        k2 *= c2; k2 = std::rotl(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = std::rotl(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5ULL;
    }
    const std::uint8_t* tail = data + blocks * 16;
    std::uint64_t k1 = 0, k2 = 0;
    switch (len & 15) {
    case 15: k2 ^= static_cast<std::uint64_t>(tail[14]) << 48; [[fallthrough]];
    case 14: k2 ^= static_cast<std::uint64_t>(tail[13]) << 40; [[fallthrough]];
    case 13: k2 ^= static_cast<std::uint64_t>(tail[12]) << 32; [[fallthrough]];
    case 12: k2 ^= static_cast<std::uint64_t>(tail[11]) << 24; [[fallthrough]];
    case 11: k2 ^= static_cast<std::uint64_t>(tail[10]) << 16; [[fallthrough]];
    case 10: k2 ^= static_cast<std::uint64_t>(tail[9])  << 8;  [[fallthrough]];
    case 9:  k2 ^= static_cast<std::uint64_t>(tail[8]);
             k2 *= c2; k2 = std::rotl(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
    case 8:  k1 ^= static_cast<std::uint64_t>(tail[7])  << 56; [[fallthrough]];
    case 7:  k1 ^= static_cast<std::uint64_t>(tail[6])  << 48; [[fallthrough]];
    case 6:  k1 ^= static_cast<std::uint64_t>(tail[5])  << 40; [[fallthrough]];
    case 5:  k1 ^= static_cast<std::uint64_t>(tail[4])  << 32; [[fallthrough]];
    case 4:  k1 ^= static_cast<std::uint64_t>(tail[3])  << 24; [[fallthrough]];
    case 3:  k1 ^= static_cast<std::uint64_t>(tail[2])  << 16; [[fallthrough]];
    case 2:  k1 ^= static_cast<std::uint64_t>(tail[1])  << 8;  [[fallthrough]];
    case 1:  k1 ^= static_cast<std::uint64_t>(tail[0]);
             k1 *= c1; k1 = std::rotl(k1, 31); k1 *= c2; h1 ^= k1; break;
    default: break;
    }
    h1 ^= static_cast<std::uint64_t>(len);
    h2 ^= static_cast<std::uint64_t>(len);
    h1 += h2; h2 += h1;
    h1 = fmix64(h1); h2 = fmix64(h2);
    h1 += h2; h2 += h1;
    return {h1, h2};
}

// The one ordering rule of provenance records (L1 and L2 alike): whether publication a came
// before publication b. Within one publication log (same epoch, both sequenced) the log's
// sequence decides; otherwise (no log, an index replaced in between) the wall clock right after
// each rename does, which is best effort. A record never replaces one of a later publication.
inline bool publication_precedes(std::uint64_t epoch_a, std::uint64_t seq_a, std::int64_t ns_a,
                                 std::uint64_t epoch_b, std::uint64_t seq_b, std::int64_t ns_b) noexcept
{
    if (epoch_a != 0 && epoch_a == epoch_b && seq_a != 0 && seq_b != 0)
        return seq_a < seq_b;
    return ns_a < ns_b;
}

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
#define VCR_PROCESS_SHARED __attribute__((visibility("default")))
#else
#define VCR_PROCESS_SHARED
#endif

// Bounded, fork-safe process-local L1 cache of disk-cache provenance: a file identity
// (device, inode, size, mtime, ctime, shard_path, chunk_key, is_missing, content hash) mapped
// to the remote-shard revision its bytes came from. Backed by DiskProvenanceStore (L2), which
// other processes share. It answers "which revision are these bytes from", never "was this file
// visible when a read began" (that is the cache publication log's job).
class VCR_PROCESS_SHARED DiskProvenanceRegistry {
    struct Entry {
        std::uint64_t device = 0;
        std::uint64_t inode = 0;
        std::int64_t size = 0;
        platform::FileTime modified{};
        platform::FileTime changed{};
        std::string shard_path;
        std::string chunk_key;
        bool is_missing = false;
        bool has_content_hash = false;
        ContentDigest content_hash{0, 0};
        ProvenancePtr provenance;
        std::uint64_t pub_epoch_id = 0, pub_seq = 0;  // the publication it describes
        std::int64_t published_ns = 0;
    };
    static constexpr std::size_t kMaxEntries = 8192;

    // With an inode the file identity is the key. Without one (inode 0), two files at the same
    // place can share every stat field, so their content hash keeps them apart: a delayed record
    // of other bytes never replaces the record of the bytes a reader actually hashes.
    static std::string make_key(std::uint64_t device, std::uint64_t inode,
                                const std::string& shard_path, const std::string& chunk_key,
                                bool is_missing, const ContentDigest* content_hash)
    {
        if (inode != 0) {
            std::string key(17, '\0');
            key[0] = 'I';
            std::memcpy(key.data() + 1, &device, 8);
            std::memcpy(key.data() + 9, &inode, 8);
            return key;
        }
        std::string key;
        key.reserve(shard_path.size() + chunk_key.size() + 19);
        key.push_back('P');
        key.append(shard_path);
        key.push_back('\0');
        key.append(chunk_key);
        key.push_back(is_missing ? '\1' : '\0');
        if (content_hash)
            key.append(reinterpret_cast<const char*>(content_hash->data()), sizeof(ContentDigest));
        return key;
    }

    long pid_ = platform::process_id();
    std::mutex mutex_;
    Lru<Entry> entries_{kMaxEntries};

public:
    VCR_PROCESS_SHARED static DiskProvenanceRegistry& instance()
    {
        static std::atomic<DiskProvenanceRegistry*> current{new DiskProvenanceRegistry};
        auto* reg = current.load(std::memory_order_acquire);
        if (reg->pid_ == platform::process_id())
            return *reg;
        auto* fresh = new DiskProvenanceRegistry;
        if (current.compare_exchange_strong(reg, fresh, std::memory_order_acq_rel))
            return *fresh;
        delete fresh;
        return *reg;
    }

    // Keeps the entry of a later publication (publication_precedes) at this key.
    void record(const platform::FileStat& st, std::string shard_path, std::string chunk_key,
                bool is_missing, ProvenancePtr provenance,
                bool has_content_hash = false, ContentDigest content_hash = {0, 0},
                std::uint64_t pub_epoch_id = 0, std::uint64_t pub_seq = 0, std::int64_t published_ns = 0)
    {
        if (!provenance || !provenance->valid)
            return;
        auto key = make_key(st.device, st.inode, shard_path, chunk_key, is_missing,
                            has_content_hash ? &content_hash : nullptr);
        std::lock_guard lock(mutex_);
        if (const auto* cur = entries_.get(key);
            cur && publication_precedes(pub_epoch_id, pub_seq, published_ns,
                                        cur->pub_epoch_id, cur->pub_seq, cur->published_ns))
            return;
        entries_.put(key, Entry{st.device, st.inode, st.size, st.modified, st.changed,
                                std::move(shard_path), std::move(chunk_key), is_missing,
                                has_content_hash, content_hash, std::move(provenance),
                                pub_epoch_id, pub_seq, published_ns}, 1);
    }

    ProvenancePtr lookup(const platform::FileStat& st, const std::string& shard_path,
                         const std::string& chunk_key, bool is_missing,
                         const ContentDigest* content_hash = nullptr,
                         std::uint64_t* pub_epoch_id = nullptr, std::uint64_t* pub_seq = nullptr)
    {
        if (st.inode == 0 && !is_missing && !content_hash)
            return {};
        auto key = make_key(st.device, st.inode, shard_path, chunk_key, is_missing, content_hash);
        std::lock_guard lock(mutex_);
        const auto* rec = entries_.get(key);
        if (!rec)
            return {};
        if (rec->device != st.device ||
            rec->inode != st.inode ||
            rec->size != st.size ||
            rec->modified.seconds != st.modified.seconds ||
            rec->modified.nanoseconds != st.modified.nanoseconds ||
            rec->changed.seconds != st.changed.seconds ||
            rec->changed.nanoseconds != st.changed.nanoseconds ||
            rec->is_missing != is_missing ||
            rec->chunk_key != chunk_key ||
            rec->shard_path != shard_path)
            return {};
        if (content_hash && (!rec->has_content_hash || rec->content_hash != *content_hash))
            return {};
        if (pub_epoch_id) *pub_epoch_id = rec->pub_epoch_id;
        if (pub_seq) *pub_seq = rec->pub_seq;
        return rec->provenance;
    }
};

// Bounded cross-process L2 provenance store under <layer_root>/.vc_reader_prov/.
// Stores up to kBuckets * kMaxBucketEntries entries in fixed-count hash bucket files
// published via AtomicFile under a fork-safe per-bucket lock; reads are lock-free and
// integrity-checked. Format V3 (with sub-version tag) stores only the SHA-256 `shard_id`
// (never raw URLs or query credentials) plus cross-process SQLite `(pub_epoch_id, pub_seq)`
// publication ordering; older V1/V2/legacy bucket files are invalidated on read and
// replaced on the next write to that bucket.
class VCR_PROCESS_SHARED DiskProvenanceStore {
    static constexpr std::size_t kBuckets = 256;
    static constexpr std::size_t kMaxBucketEntries = 128;
    static constexpr std::size_t kMaxStringBytes = 4096;
    static constexpr std::size_t kMaxBucketBytes = std::size_t(2) << 20;
    static constexpr std::size_t kHeaderBytes = 8 + 4 + 16;
    static constexpr char kMagicV3[8] = {'V', 'C', 'R', 'P', 'R', 'O', 'V', '3'};
    static constexpr std::uint32_t kFormatSubVersion = 0x56330002u;

    struct Record {
        std::uint64_t device = 0;
        std::uint64_t inode = 0;
        std::int64_t size = 0;
        platform::FileTime modified{};
        platform::FileTime changed{};
        std::uint64_t total = 0;
        std::uint64_t index_hash = 0;
        std::int64_t published_ns = 0;
        std::uint64_t pub_epoch_id = 0;
        std::uint64_t pub_seq = 0;
        ContentDigest content_hash{0, 0};
        ShardId shard_id{};
        bool is_missing = false;
        bool exists = true;
        bool has_content_hash = false;
        std::string chunk_key;
        std::string etag;
        std::string modified_hdr;
    };

    struct BucketLockTable {
        long pid = platform::process_id();
        std::array<std::mutex, kBuckets> bucket_locks;
#ifndef _WIN32
        // Guards ONLY open_file()/close() + active_lock_fds[bucket] registration,
        // NEVER flock() or bucket disk I/O, so fork() never deadlocks on a paused
        // holder and atfork_child() always closes every inherited bucket lock fd
        // without calling flock(LOCK_UN) (preserving the parent's lock).
        pthread_mutex_t fd_mutex = PTHREAD_MUTEX_INITIALIZER;
        std::array<int, kBuckets> active_lock_fds;
        BucketLockTable() { active_lock_fds.fill(-1); }
#endif
    };

    VCR_PROCESS_SHARED static std::atomic<BucketLockTable*>& table_slot()
    {
        static std::atomic<BucketLockTable*> table{new BucketLockTable};
        return table;
    }

#ifndef _WIN32
    VCR_PROCESS_SHARED static pthread_mutex_t& fork_guard()
    {
        static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
        return m;
    }

    VCR_PROCESS_SHARED static BucketLockTable*& atfork_locked_slot()
    {
        static BucketLockTable* locked = nullptr;
        return locked;
    }

    VCR_PROCESS_SHARED static pthread_once_t& atfork_once()
    {
        static pthread_once_t once = PTHREAD_ONCE_INIT;
        return once;
    }

    VCR_PROCESS_SHARED static void atfork_prepare() noexcept
    {
        ::pthread_mutex_lock(&fork_guard());
        auto* cur = table_slot().load(std::memory_order_acquire);
        ::pthread_mutex_lock(&cur->fd_mutex);
        atfork_locked_slot() = cur;
    }

    VCR_PROCESS_SHARED static void atfork_parent() noexcept
    {
        auto* cur = atfork_locked_slot();
        atfork_locked_slot() = nullptr;
        if (cur)
            ::pthread_mutex_unlock(&cur->fd_mutex);
        ::pthread_mutex_unlock(&fork_guard());
    }

    VCR_PROCESS_SHARED static void atfork_child() noexcept
    {
        auto* cur = atfork_locked_slot();
        atfork_locked_slot() = nullptr;
        if (cur) {
            for (int& fd : cur->active_lock_fds) {
                if (fd >= 0) {
                    ::close(fd);
                    fd = -1;
                }
            }
            ::pthread_mutex_unlock(&cur->fd_mutex);
        }
        ::pthread_mutex_unlock(&fork_guard());
    }

    VCR_PROCESS_SHARED static void register_atfork_once() noexcept
    {
        ::pthread_atfork(&atfork_prepare, &atfork_parent, &atfork_child);
    }

    VCR_PROCESS_SHARED static void ensure_atfork_registered()
    {
        ::pthread_once(&atfork_once(), &register_atfork_once);
    }
#endif

    static BucketLockTable& bucket_table()
    {
#ifndef _WIN32
        ensure_atfork_registered();
#endif
        auto& slot = table_slot();
        auto* cur = slot.load(std::memory_order_acquire);
        const long pid = platform::process_id();
        if (cur->pid == pid)
            return *cur;
#ifndef _WIN32
        ::pthread_mutex_lock(&fork_guard());
        cur = slot.load(std::memory_order_acquire);
        if (cur->pid != pid) {
            auto* fresh = new BucketLockTable;
            slot.store(fresh, std::memory_order_release);
            cur = fresh;
        }
        ::pthread_mutex_unlock(&fork_guard());
        return *cur;
#else
        auto* fresh = new BucketLockTable;
        if (slot.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel))
            return *fresh;
        delete fresh;
        return *cur;
#endif
    }

    static std::size_t bucket_of(const ShardId& shard_id, const std::string& chunk_key, bool is_missing)
    {
        std::vector<std::uint8_t> key;
        key.reserve(shard_id.size() + chunk_key.size() + 2);
        key.insert(key.end(), shard_id.begin(), shard_id.end());
        key.push_back(0);
        key.insert(key.end(), chunk_key.begin(), chunk_key.end());
        key.push_back(is_missing ? 1 : 0);
        const auto h = hash_bytes_128(key.data(), key.size());
        return static_cast<std::size_t>(h[0] & (kBuckets - 1));
    }

    static std::string bucket_name(std::size_t bucket, const char* ext)
    {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "b%02x.%s", static_cast<unsigned>(bucket & 0xFFu), ext);
        return std::string(buf);
    }

    template <class T>
    static void append_pod(std::vector<std::uint8_t>& out, const T& val)
    {
        const std::size_t at = out.size();
        out.resize(at + sizeof(T));
        std::memcpy(out.data() + at, &val, sizeof(T));
    }

    static void append_str(std::vector<std::uint8_t>& out, const std::string& s)
    {
        const std::uint32_t len = static_cast<std::uint32_t>(s.size());
        append_pod(out, len);
        if (len) {
            const std::size_t at = out.size();
            out.resize(at + len);
            std::memcpy(out.data() + at, s.data(), len);
        }
    }

    template <class T>
    static bool read_pod(const std::uint8_t*& cur, const std::uint8_t* end, T& val)
    {
        if (static_cast<std::size_t>(end - cur) < sizeof(T))
            return false;
        std::memcpy(&val, cur, sizeof(T));
        cur += sizeof(T);
        return true;
    }

    static bool read_str(const std::uint8_t*& cur, const std::uint8_t* end, std::string& s)
    {
        std::uint32_t len = 0;
        if (!read_pod(cur, end, len) || len > kMaxStringBytes ||
            static_cast<std::size_t>(end - cur) < len)
            return false;
        s.assign(reinterpret_cast<const char*>(cur), len);
        cur += len;
        return true;
    }

    static bool read_bucket_file(const std::filesystem::path& path, std::vector<Record>& records,
                                 std::int64_t& evicted_max_published_ns,
                                 std::uint64_t& evicted_max_pub_epoch,
                                 std::uint64_t& evicted_max_pub_seq)
    {
        records.clear();
        evicted_max_published_ns = 0;
        evicted_max_pub_epoch = 0;
        evicted_max_pub_seq = 0;
        const int fd = platform::open_file(path, O_RDONLY);
        if (fd < 0)
            return false;
        std::vector<std::uint8_t> raw;
        bool ok = false;
        platform::FileStat st{};
        constexpr std::size_t kWatermarksBytes = sizeof(std::uint32_t) + sizeof(std::int64_t) + 2 * sizeof(std::uint64_t);
        if (platform::fstat(fd, st) == 0 && st.regular &&
            st.size >= static_cast<std::int64_t>(kHeaderBytes + kWatermarksBytes) &&
            static_cast<std::size_t>(st.size) <= kMaxBucketBytes) {
            raw.resize(static_cast<std::size_t>(st.size));
            std::size_t got = 0;
            while (got < raw.size()) {
                const auto k = platform::pread(fd, raw.data() + got, raw.size() - got,
                                               static_cast<std::int64_t>(got));
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0) break;
                got += static_cast<std::size_t>(k);
            }
            ok = (got == raw.size());
        }
        ::close(fd);
        if (!ok || std::memcmp(raw.data(), kMagicV3, 8) != 0)
            return false;
        std::uint32_t count = 0;
        ContentDigest expected_hash{0, 0};
        std::memcpy(&count, raw.data() + 8, 4);
        std::memcpy(&expected_hash[0], raw.data() + 12, 8);
        std::memcpy(&expected_hash[1], raw.data() + 20, 8);
        if (count > kMaxBucketEntries)
            return false;
        const auto actual_hash = hash_bytes_128(raw.data() + kHeaderBytes, raw.size() - kHeaderBytes);
        if (actual_hash != expected_hash)
            return false;
        const std::uint8_t* cur = raw.data() + kHeaderBytes;
        const std::uint8_t* end = raw.data() + raw.size();
        std::uint32_t sub_ver = 0;
        if (!read_pod(cur, end, sub_ver) || sub_ver != kFormatSubVersion ||
            !read_pod(cur, end, evicted_max_published_ns) ||
            !read_pod(cur, end, evicted_max_pub_epoch) ||
            !read_pod(cur, end, evicted_max_pub_seq)) {
            evicted_max_published_ns = 0;
            evicted_max_pub_epoch = 0;
            evicted_max_pub_seq = 0;
            return false;
        }
        records.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            Record rec;
            std::uint8_t flags = 0;
            if (!read_pod(cur, end, rec.device) ||
                !read_pod(cur, end, rec.inode) ||
                !read_pod(cur, end, rec.size) ||
                !read_pod(cur, end, rec.modified.seconds) ||
                !read_pod(cur, end, rec.modified.nanoseconds) ||
                !read_pod(cur, end, rec.changed.seconds) ||
                !read_pod(cur, end, rec.changed.nanoseconds) ||
                !read_pod(cur, end, rec.total) ||
                !read_pod(cur, end, rec.index_hash) ||
                !read_pod(cur, end, rec.published_ns) ||
                !read_pod(cur, end, rec.pub_epoch_id) ||
                !read_pod(cur, end, rec.pub_seq) ||
                !read_pod(cur, end, rec.content_hash[0]) ||
                !read_pod(cur, end, rec.content_hash[1]) ||
                !read_pod(cur, end, flags) ||
                !read_pod(cur, end, rec.shard_id) ||
                !read_str(cur, end, rec.chunk_key) ||
                !read_str(cur, end, rec.etag) ||
                !read_str(cur, end, rec.modified_hdr)) {
                records.clear();
                evicted_max_published_ns = 0;
                evicted_max_pub_epoch = 0;
                evicted_max_pub_seq = 0;
                return false;
            }
            rec.is_missing = (flags & 1u) != 0;
            rec.exists = (flags & 2u) != 0;
            rec.has_content_hash = (flags & 4u) != 0;
            records.push_back(std::move(rec));
        }
        return cur == end;
    }

    static std::vector<std::uint8_t> serialize_bucket(const std::vector<Record>& records,
                                                      std::int64_t evicted_max_published_ns,
                                                      std::uint64_t evicted_max_pub_epoch,
                                                      std::uint64_t evicted_max_pub_seq)
    {
        std::vector<std::uint8_t> out;
        out.resize(kHeaderBytes);
        std::memcpy(out.data(), kMagicV3, 8);
        const std::uint32_t count = static_cast<std::uint32_t>(records.size());
        std::memcpy(out.data() + 8, &count, 4);
        append_pod(out, kFormatSubVersion);
        append_pod(out, evicted_max_published_ns);
        append_pod(out, evicted_max_pub_epoch);
        append_pod(out, evicted_max_pub_seq);
        for (const auto& rec : records) {
            const std::uint8_t flags = static_cast<std::uint8_t>(
                (rec.is_missing ? 1u : 0u) |
                (rec.exists ? 2u : 0u) |
                (rec.has_content_hash ? 4u : 0u));
            append_pod(out, rec.device);
            append_pod(out, rec.inode);
            append_pod(out, rec.size);
            append_pod(out, rec.modified.seconds);
            append_pod(out, rec.modified.nanoseconds);
            append_pod(out, rec.changed.seconds);
            append_pod(out, rec.changed.nanoseconds);
            append_pod(out, rec.total);
            append_pod(out, rec.index_hash);
            append_pod(out, rec.published_ns);
            append_pod(out, rec.pub_epoch_id);
            append_pod(out, rec.pub_seq);
            append_pod(out, rec.content_hash[0]);
            append_pod(out, rec.content_hash[1]);
            append_pod(out, flags);
            append_pod(out, rec.shard_id);
            append_str(out, rec.chunk_key);
            append_str(out, rec.etag);
            append_str(out, rec.modified_hdr);
        }
        const auto payload_hash = hash_bytes_128(out.data() + kHeaderBytes, out.size() - kHeaderBytes);
        std::memcpy(out.data() + 12, &payload_hash[0], 8);
        std::memcpy(out.data() + 20, &payload_hash[1], 8);
        return out;
    }

public:
    struct LookupResult {
        ProvenancePtr provenance;
        std::int64_t published_ns = 0;
        std::int64_t bucket_evicted_max_published_ns = 0;
        std::uint64_t pub_epoch_id = 0;
        std::uint64_t pub_seq = 0;
        std::uint64_t bucket_evicted_max_pub_epoch = 0;
        std::uint64_t bucket_evicted_max_pub_seq = 0;
    };

    static void record(const std::string& layer_root, const platform::FileStat& st,
                       const std::string& shard_path, const std::string& chunk_key,
                       bool is_missing, const ProvenancePtr& provenance,
                       bool has_content_hash, ContentDigest content_hash,
                       std::int64_t published_ns = 0,
                       const std::function<bool(std::size_t)>& free_space_ok = {},
                       const std::string& target_path = {},
                       std::uint64_t pub_epoch_id = 0, std::uint64_t pub_seq = 0)
    {
        if (layer_root.empty() || shard_path.empty() || !provenance || !provenance->valid)
            return;
        if (chunk_key.size() > kMaxStringBytes ||
            provenance->etag.size() > kMaxStringBytes || provenance->modified.size() > kMaxStringBytes)
            return;
        if (published_ns == 0)
            published_ns = current_realtime_ns();
        try {
            // Fast pre-check before touching `.vc_reader_prov/` or lock files:
            // if the published file has already been superseded or unlinked, skip immediately.
            if (!target_path.empty()) {
                platform::FileStat pre_live{};
                if (platform::stat_path(utf8Path(target_path), pre_live) != 0 ||
                    !pre_live.regular || !platform::same_file_stat(pre_live, st))
                    return;
            }
            // Honor the disk free-space floor BEFORE creating `.vc_reader_prov/` or lock files.
            const std::size_t min_bucket_bytes =
                kHeaderBytes + sizeof(std::uint32_t) + sizeof(std::int64_t) + 2 * sizeof(std::uint64_t) + 144 +
                chunk_key.size() + provenance->etag.size() + provenance->modified.size();
            if (free_space_ok && !free_space_ok(min_bucket_bytes))
                return;

            const ShardId shard_id = persisted_shard_id(shard_path);
            const std::size_t bucket = bucket_of(shard_id, chunk_key, is_missing);
            auto& table = bucket_table();
            std::lock_guard lock(table.bucket_locks[bucket]);

            if (free_space_ok && !free_space_ok(min_bucket_bytes))
                return;

            const auto dir = utf8Path(layer_root) / ".vc_reader_prov";
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
                return;

            const auto lock_path = dir / bucket_name(bucket, "lock");
            int lfd = -1;
#ifndef _WIN32
            ::pthread_mutex_lock(&table.fd_mutex);
            lfd = platform::open_file(lock_path, O_RDWR | O_CREAT, 0644);
            if (lfd >= 0)
                table.active_lock_fds[bucket] = lfd;
            ::pthread_mutex_unlock(&table.fd_mutex);
#else
            lfd = platform::open_file(lock_path, O_RDWR | O_CREAT, 0644);
#endif
            if (lfd < 0)
                return;
            struct FdGuard {
                BucketLockTable& tbl;
                std::size_t idx;
                int fd;
                ~FdGuard()
                {
                    if (fd < 0)
                        return;
#ifndef _WIN32
                    ::pthread_mutex_lock(&tbl.fd_mutex);
                    tbl.active_lock_fds[idx] = -1;
                    ::close(fd);
                    ::pthread_mutex_unlock(&tbl.fd_mutex);
#else
                    (void)tbl;
                    (void)idx;
                    ::close(fd);
#endif
                }
            } guard{table, bucket, lfd};

            while (platform::lock_exclusive(lfd, true) != 0) {
                if (errno == EINTR) continue;
                return;
            }
            // Authoritative surviving-file validation synchronized under the per-bucket lock:
            // a delayed callback must never erase or overwrite a newer surviving file's record.
            if (!target_path.empty()) {
                platform::FileStat live_st{};
                if (platform::stat_path(utf8Path(target_path), live_st) != 0 ||
                    !live_st.regular || !platform::same_file_stat(live_st, st))
                    return;
            }
            const auto bin_path = dir / bucket_name(bucket, "bin");
            std::vector<Record> records;
            std::int64_t evicted_max_published_ns = 0;
            std::uint64_t evicted_max_pub_epoch = 0;
            std::uint64_t evicted_max_pub_seq = 0;
            read_bucket_file(bin_path, records, evicted_max_published_ns,
                             evicted_max_pub_epoch, evicted_max_pub_seq);
            // The record this one replaces. Without a file identity (inode 0) the live-file
            // check above cannot tell two same-stat files apart, so records of different bytes
            // coexist (lookups match the hash of the bytes actually read) instead of a delayed
            // callback replacing the surviving file's record.
            const auto same_slot = [&](const Record& r) {
                return r.is_missing == is_missing && r.chunk_key == chunk_key && r.shard_id == shard_id &&
                       (st.inode != 0 || !has_content_hash ||
                        (r.has_content_hash && r.content_hash == content_hash));
            };
            // Never replace the record of a later publication (the rule L1 applies too).
            for (const auto& r : records)
                if (same_slot(r) && publication_precedes(pub_epoch_id, pub_seq, published_ns,
                                                         r.pub_epoch_id, r.pub_seq, r.published_ns))
                    return;
            std::erase_if(records, same_slot);
            Record next;
            next.device = st.device;
            next.inode = st.inode;
            next.size = st.size;
            next.modified = st.modified;
            next.changed = st.changed;
            next.total = provenance->total;
            next.index_hash = provenance->index_hash;
            next.published_ns = published_ns;
            next.pub_epoch_id = pub_epoch_id;
            next.pub_seq = pub_seq;
            next.content_hash = content_hash;
            next.shard_id = shard_id;
            next.is_missing = is_missing;
            next.exists = provenance->exists;
            next.has_content_hash = has_content_hash;
            next.chunk_key = chunk_key;
            next.etag = provenance->etag;
            next.modified_hdr = provenance->modified;
            records.push_back(std::move(next));
            if (records.size() > kMaxBucketEntries) {
                const std::size_t drop = records.size() - kMaxBucketEntries;
                for (std::size_t i = 0; i < drop; ++i) {
                    if (records[i].published_ns > evicted_max_published_ns)
                        evicted_max_published_ns = records[i].published_ns;
                    if (records[i].pub_epoch_id != 0 && records[i].pub_seq != 0) {
                        if (evicted_max_pub_epoch == 0 || evicted_max_pub_epoch == records[i].pub_epoch_id) {
                            evicted_max_pub_epoch = records[i].pub_epoch_id;
                            if (records[i].pub_seq > evicted_max_pub_seq)
                                evicted_max_pub_seq = records[i].pub_seq;
                        } else if (pub_epoch_id != 0 && records[i].pub_epoch_id == pub_epoch_id) {
                            evicted_max_pub_epoch = records[i].pub_epoch_id;
                            evicted_max_pub_seq = records[i].pub_seq;
                        }
                    }
                }
                records.erase(records.begin(), records.begin() + static_cast<std::ptrdiff_t>(drop));
            }
            const auto bytes = serialize_bucket(records, evicted_max_published_ns,
                                                evicted_max_pub_epoch, evicted_max_pub_seq);
            // Atomic replacement stages `bytes.size()` in a temporary file while the existing
            // bucket (if any) remains on disk, so verify the full temporary size before writing.
            if (free_space_ok && !free_space_ok(bytes.size()))
                return;
            AtomicFile out(utf8String(bin_path));
            out.write(bytes.data(), bytes.size());
            out.publish(false);
        } catch (...) {
            // Provenance sidecar writes are best-effort: read-only/low-space directories
            // must never fail chunk reads or disable cache writes.
        }
    }

    static LookupResult lookup_with_time(const std::string& layer_root, const platform::FileStat& st,
                                         const std::string& shard_path, const std::string& chunk_key,
                                         bool is_missing, const ContentDigest* content_hash)
    {
        if (layer_root.empty() || shard_path.empty())
            return {};
        if (st.inode == 0 && !is_missing && !content_hash)
            return {};
        try {
            const ShardId shard_id = persisted_shard_id(shard_path);
            const std::size_t bucket = bucket_of(shard_id, chunk_key, is_missing);
            const auto bin_path = utf8Path(layer_root) / ".vc_reader_prov" / bucket_name(bucket, "bin");
            std::vector<Record> records;
            std::int64_t evicted_max_published_ns = 0;
            std::uint64_t evicted_max_pub_epoch = 0;
            std::uint64_t evicted_max_pub_seq = 0;
            if (!read_bucket_file(bin_path, records, evicted_max_published_ns,
                                  evicted_max_pub_epoch, evicted_max_pub_seq))
                return {};
            for (auto it = records.rbegin(); it != records.rend(); ++it) {
                const auto& rec = *it;
                if (rec.is_missing != is_missing ||
                    rec.chunk_key != chunk_key ||
                    rec.shard_id != shard_id ||
                    rec.device != st.device ||
                    rec.inode != st.inode ||
                    rec.size != st.size ||
                    rec.modified.seconds != st.modified.seconds ||
                    rec.modified.nanoseconds != st.modified.nanoseconds ||
                    rec.changed.seconds != st.changed.seconds ||
                    rec.changed.nanoseconds != st.changed.nanoseconds)
                    continue;
                if (content_hash && (!rec.has_content_hash || rec.content_hash != *content_hash))
                    continue;
                auto p = std::make_shared<ChunkProvenance>();
                p->valid = true;
                p->exists = rec.exists;
                p->shard_path = shard_path;
                p->etag = rec.etag;
                p->modified = rec.modified_hdr;
                p->total = rec.total;
                p->index_hash = rec.index_hash;
                return {std::move(p), rec.published_ns, evicted_max_published_ns,
                        rec.pub_epoch_id, rec.pub_seq,
                        evicted_max_pub_epoch, evicted_max_pub_seq};
            }
            return {{}, 0, evicted_max_published_ns, 0, 0, evicted_max_pub_epoch, evicted_max_pub_seq};
        } catch (...) {
        }
        return {};
    }

    static ProvenancePtr lookup(const std::string& layer_root, const platform::FileStat& st,
                                const std::string& shard_path, const std::string& chunk_key,
                                bool is_missing, const ContentDigest* content_hash)
    {
        return lookup_with_time(layer_root, st, shard_path, chunk_key, is_missing, content_hash).provenance;
    }
};

// Records which remote revision a cache publication's bytes came from, in L1 and L2, both
// ordered by publication_precedes. A publication its log does not name (finalize failed, or a
// later publication reusing the inode took its row: pub_seq 0 under a log) is not recorded:
// its file is unprovenanced, which only costs a refetch when a read must verify it.
inline void record_disk_provenance(const std::string& layer_root, const std::string& target_path,
                                   const PublishInfo& info,
                                   const std::string& shard_path, const std::string& chunk_key,
                                   bool is_missing, const ProvenancePtr& provenance,
                                   bool has_content_hash, ContentDigest content_hash,
                                   const std::function<bool(std::size_t)>& free_space_ok = {})
{
    if (!provenance || !provenance->valid)
        return;
    if (info.pub_epoch_id != 0 && info.pub_seq == 0)
        return;
    const std::int64_t pub_ns = info.rename_ns != 0 ? info.rename_ns : current_realtime_ns();
    DiskProvenanceRegistry::instance().record(
        info.stat, shard_path, chunk_key, is_missing, provenance, has_content_hash, content_hash,
        info.pub_epoch_id, info.pub_seq, pub_ns);
    DiskProvenanceStore::record(
        layer_root, info.stat, shard_path, chunk_key, is_missing, provenance, has_content_hash, content_hash,
        pub_ns, free_space_ok, target_path, info.pub_epoch_id, info.pub_seq);
}

inline void record_disk_provenance(const std::string& layer_root, const platform::FileStat& st,
                                   const std::string& shard_path, const std::string& chunk_key,
                                   bool is_missing, const ProvenancePtr& provenance,
                                   bool has_content_hash, ContentDigest content_hash,
                                   const std::function<bool(std::size_t)>& free_space_ok = {})
{
    PublishInfo info{};
    info.stat = st;
    info.rename_ns = current_realtime_ns();
    record_disk_provenance(layer_root, std::string{}, info, shard_path, chunk_key, is_missing,
                           provenance, has_content_hash, content_hash, free_space_ok);
}

// is_publication(st, epoch, seq): whether the layer's publication log names `st` as that
// publication (SqlitePubReader::is_publication). A record whose publication it does not name
// describes an earlier or later file that shared `st`'s identity, and is not returned.
using PublicationCheck = std::function<bool(const platform::FileStat&, std::uint64_t, std::uint64_t)>;

inline ProvenancePtr lookup_disk_provenance(const std::string& layer_root, const platform::FileStat& st,
                                            const std::string& shard_path, const std::string& chunk_key,
                                            bool is_missing, const ContentDigest* content_hash,
                                            const PublicationCheck& is_publication = {})
{
    if (shard_path.empty())
        return {};
    std::uint64_t epoch = 0, seq = 0;
    if (auto prov = DiskProvenanceRegistry::instance().lookup(st, shard_path, chunk_key, is_missing, content_hash,
                                                              &epoch, &seq);
        prov && (!is_publication || is_publication(st, epoch, seq)))
        return prov;
    auto found = DiskProvenanceStore::lookup_with_time(layer_root, st, shard_path, chunk_key, is_missing, content_hash);
    auto& prov = found.provenance;
    if (!prov || !prov->valid ||
        (is_publication && !is_publication(st, found.pub_epoch_id, found.pub_seq)))
        return {};
    DiskProvenanceRegistry::instance().record(st, shard_path, chunk_key, is_missing, prov,
                                              content_hash != nullptr,
                                              content_hash ? *content_hash : ContentDigest{0, 0},
                                              found.pub_epoch_id, found.pub_seq, found.published_ns);
    return prov;
}

// Whether the cache file `st` (fstat of the descriptor the read uses) became visible after the
// read's snapshot, i.e. whether the read must verify its provenance instead of trusting it.
//  1. Visible at the snapshot although its publication was still pending: pre-existing, unless
//     a later publication has since reused its inode (evicted, then same size).
//  2. Pending at the snapshot and not visible then: renamed after it.
//  3. The layer's publication log decides any file a library writer published (exact; no clock):
//     a row describes a file while size, mtime and ctime are the ones its finalize recorded.
//  4. A file no log describes was written without the protocol (an older version, another
//     tool) or before the log existed: post-snapshot if it took the inode of a publication
//     after the snapshot, else pre-existing unless its ctime is after the snapshot's wall clock
//     (best effort; see docs/source-reading.md). Rows trimmed after the snapshot make every
//     undescribed file fail closed.
inline bool disk_entry_published_after(const std::string& layer_root, const platform::FileStat& st,
                                       const std::string& /*shard_path*/, const std::string& /*chunk_key*/,
                                       bool /*is_missing*/, const DiskVisibilitySnapshot& snap)
{
    if (const auto* cap = snap.find_preexisting_inflight(st)) {
        const auto* layer = snap.find_layer(layer_root);
        return layer && layer->same_publication && !layer->same_publication(st, cap->token);
    }
    if (snap.was_pending_unseen(st))
        return true;
    const std::int64_t changed_ns = st.changed.seconds * 1000000000LL + st.changed.nanoseconds;
    const bool ctime_after = changed_ns > snap.start_realtime_ns;
    if (const auto* layer = snap.find_layer(layer_root); layer && layer->check_sqlite) {
        bool evicted_after = false, unchanged = false;
        const std::uint64_t epoch = layer->has_sqlite ? layer->sqlite_epoch_id : 0;
        const std::uint64_t start_seq = layer->has_sqlite ? layer->sqlite_start_seq : 0;
        if (auto logged = layer->check_sqlite(st, epoch, start_seq, ctime_after, evicted_after, unchanged))
            return *logged;
        if (evicted_after)
            return true;
    }
    return ctime_after;
}

struct ChannelPolicy {
    std::atomic<bool> enabled{false};
    std::mutex mutex;
    std::set<std::int64_t> relevant;
    // Immutable registrations remain alive for this policy's lifetime. A child
    // can copy the published value without taking an inherited mutex.
    using Channels = std::vector<std::int64_t>;
    std::vector<std::unique_ptr<const Channels>> registrations;
    std::atomic<const Channels*> registration{nullptr};
    // Shared by whole/selected readers. Keys include the decoded-cache namespace
    // so different cache quality/encoding views cannot exchange wrong values.
    SingleFlight<std::shared_ptr<const ChunkLoad>> reads;
    static std::shared_ptr<ChannelPolicy> for_array(const std::string& identity)
    {
        struct Registry {
            long pid = platform::process_id();
            std::mutex mutex;
            std::unordered_map<std::string, std::weak_ptr<ChannelPolicy>> policies;
        };
        // A child must not touch locks inherited from vanished parent threads.
        // The inherited registry is deliberately abandoned, just like inherited
        // reader engines in the Python fork handling.
        static std::atomic<Registry*> registry{new Registry};
        auto* current = registry.load(std::memory_order_acquire);
        if (current->pid != platform::process_id()) {
            auto* fresh = new Registry;
            if (registry.compare_exchange_strong(current,fresh,std::memory_order_acq_rel)) current = fresh;
            else delete fresh;
        }
        std::lock_guard lock(current->mutex);
        auto& policies = current->policies;
        if (auto existing = policies[identity].lock()) return existing;
        if (policies.size() > 256) {
            for (auto it = policies.begin(); it != policies.end();) {
                if (it->second.expired()) it = policies.erase(it); else ++it;
            }
        }
        auto policy = std::make_shared<ChannelPolicy>();
        policies[identity] = policy;
        return policy;
    }
};
} // namespace vcr
