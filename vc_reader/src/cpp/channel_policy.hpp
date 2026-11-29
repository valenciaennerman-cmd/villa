// Process-local policy shared by every live reader of one array identity,
// plus bounded in-process (L1) and cross-process (L2) disk-cache provenance stores.
#pragma once
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "atomic_file.hpp"
#include "lru.hpp"
#include "platform_io.hpp"
#include "single_flight.hpp"
#include "memory_cache.hpp"
#include "channel_decode.hpp"

namespace vcr {

inline std::int64_t current_realtime_ns() noexcept
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

inline bool disk_entry_published_after(const std::string& layer_root, const platform::FileStat& st,
                                       const std::string& shard_path, const std::string& chunk_key,
                                       bool is_missing, std::uint64_t disk_start_seq,
                                       std::int64_t start_realtime_ns);

struct DiskSourceInfo {
    bool valid = false;
    bool is_local_array = false;
    bool is_missing = false;
    std::string layer_root;
    std::string shard_path;
    std::string chunk_key;
    platform::FileStat stat{};

    bool preexisting_for(std::uint64_t disk_start_seq, std::int64_t start_realtime_ns) const
    {
        if (!valid)
            return false;
        if (is_local_array)
            return true;
        return !disk_entry_published_after(
            layer_root, stat, shard_path, chunk_key, is_missing, disk_start_seq, start_realtime_ns);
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
                         std::uint64_t disk_start_seq, std::int64_t start_realtime_ns,
                         const MemoryCache* load_cache, const MemoryCache* caller_cache,
                         const void* caller_wb) const
    {
        if (cache_seq != 0 && caller_cache && load_cache == caller_cache)
            return cache_seq <= mem_start_seq;
        if (wb_gen != 0 && caller_wb && wb_source == caller_wb)
            return wb_gen <= wb_start_gen;
        if (disk_source.valid)
            return disk_source.preexisting_for(disk_start_seq, start_realtime_ns);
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
                         std::uint64_t disk_start_seq, std::int64_t start_realtime_ns,
                         const MemoryCache* caller_cache, const void* caller_wb) const
    {
        if (cache_seq != 0 && caller_cache && cache.get() == caller_cache)
            return cache_seq <= mem_start_seq;
        if (wb_gen != 0 && caller_wb && wb_source == caller_wb)
            return wb_gen <= wb_start_gen;
        if (disk_source.valid)
            return disk_source.preexisting_for(disk_start_seq, start_realtime_ns);
        return false;
    }
};

using ContentDigest = std::array<std::uint64_t, 2>;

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

// Bounded, fork-safe process-local L1 registry mapping post-rename disk-cache file
// identities (device, inode, size, mtime, ctime, content_hash, shard_path, chunk_key,
// is_missing) to their immutable remote-shard provenance. Backed by DiskProvenanceStore
// (L2) for cross-process publications and workloads exceeding L1 capacity.
class DiskProvenanceRegistry {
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
        std::uint64_t publish_seq = 0;
        std::int64_t published_ns = 0;
    };
    static constexpr std::size_t kMaxEntries = 8192;

    static std::string make_key(std::uint64_t device, std::uint64_t inode,
                                const std::string& shard_path, const std::string& chunk_key,
                                bool is_missing)
    {
        if (inode != 0) {
            std::string key(17, '\0');
            key[0] = 'I';
            std::memcpy(key.data() + 1, &device, 8);
            std::memcpy(key.data() + 9, &inode, 8);
            return key;
        }
        std::string key;
        key.reserve(shard_path.size() + chunk_key.size() + 3);
        key.push_back('P');
        key.append(shard_path);
        key.push_back('\0');
        key.append(chunk_key);
        key.push_back(is_missing ? '\1' : '\0');
        return key;
    }

    static std::string make_inflight_key(const std::string& layer_root, const std::string& chunk_key,
                                         bool is_missing)
    {
        std::string key;
        key.reserve(layer_root.size() + chunk_key.size() + 2);
        key.append(layer_root);
        key.push_back('\0');
        key.append(chunk_key);
        key.push_back(is_missing ? '\1' : '\0');
        return key;
    }

    long pid_ = platform::process_id();
    std::atomic<std::uint64_t> publish_seq_{0};
    std::mutex mutex_;
    Lru<Entry> entries_{kMaxEntries};
    std::unordered_map<std::string, std::vector<std::uint64_t>> inflight_;

public:
    static DiskProvenanceRegistry& instance()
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

    std::uint64_t next_publish_seq() noexcept
    {
        return publish_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    std::uint64_t current_publish_seq() const noexcept
    {
        return publish_seq_.load(std::memory_order_acquire);
    }

    class ScopedDiskPublish {
        DiskProvenanceRegistry* reg_ = nullptr;
        std::string key_;
        std::uint64_t seq_ = 0;

    public:
        ScopedDiskPublish(const std::string& layer_root, const std::string& chunk_key,
                          bool is_missing, std::uint64_t seq)
            : reg_(&instance()), key_(make_inflight_key(layer_root, chunk_key, is_missing)), seq_(seq)
        {
            if (seq_ == 0 || layer_root.empty()) {
                reg_ = nullptr;
                return;
            }
            std::lock_guard lock(reg_->mutex_);
            reg_->inflight_[key_].push_back(seq_);
        }
        ScopedDiskPublish(const ScopedDiskPublish&) = delete;
        ScopedDiskPublish& operator=(const ScopedDiskPublish&) = delete;
        ~ScopedDiskPublish()
        {
            if (!reg_)
                return;
            std::lock_guard lock(reg_->mutex_);
            auto it = reg_->inflight_.find(key_);
            if (it == reg_->inflight_.end())
                return;
            auto& vec = it->second;
            auto pos = std::find(vec.begin(), vec.end(), seq_);
            if (pos != vec.end())
                vec.erase(pos);
            if (vec.empty())
                reg_->inflight_.erase(it);
        }
    };

    void record(const platform::FileStat& st, std::string shard_path, std::string chunk_key,
                bool is_missing, ProvenancePtr provenance,
                bool has_content_hash = false, ContentDigest content_hash = {0, 0},
                std::uint64_t publish_seq = 0, std::int64_t published_ns = 0,
                bool from_l2_promotion = false)
    {
        if (!provenance || !provenance->valid)
            return;
        if (!from_l2_promotion) {
            if (publish_seq == 0)
                publish_seq = next_publish_seq();
            if (published_ns == 0)
                published_ns = current_realtime_ns();
        }
        auto key = make_key(st.device, st.inode, shard_path, chunk_key, is_missing);
        std::lock_guard lock(mutex_);
        entries_.put(key, Entry{st.device, st.inode, st.size, st.modified, st.changed,
                                std::move(shard_path), std::move(chunk_key), is_missing,
                                has_content_hash, content_hash, std::move(provenance),
                                publish_seq, published_ns}, 1);
    }

    ProvenancePtr lookup(const platform::FileStat& st, const std::string& shard_path,
                         const std::string& chunk_key, bool is_missing,
                         const ContentDigest* content_hash = nullptr)
    {
        if (st.inode == 0 && !is_missing && !content_hash)
            return {};
        auto key = make_key(st.device, st.inode, shard_path, chunk_key, is_missing);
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
        return rec->provenance;
    }

    std::optional<bool> published_after(const platform::FileStat& st, const std::string& layer_root,
                                        const std::string& shard_path, const std::string& chunk_key,
                                        bool is_missing, std::uint64_t disk_start_seq,
                                        std::int64_t start_realtime_ns)
    {
        const auto inf_key = make_inflight_key(layer_root, chunk_key, is_missing);
        const auto key = make_key(st.device, st.inode, shard_path, chunk_key, is_missing);
        std::lock_guard lock(mutex_);
        if (const auto it = inflight_.find(inf_key); it != inflight_.end()) {
            for (const auto s : it->second)
                if (s > disk_start_seq)
                    return true;
        }
        const auto* rec = entries_.get(key);
        if (!rec)
            return std::nullopt;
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
            return std::nullopt;
        if (rec->publish_seq != 0)
            return rec->publish_seq > disk_start_seq;
        if (rec->published_ns != 0)
            return rec->published_ns > start_realtime_ns;
        return false;
    }
};

// Bounded cross-process L2 provenance store under <layer_root>/.vc_reader_prov/.
// Stores up to kBuckets * kMaxBucketEntries entries in fixed-count hash bucket files
// published via AtomicFile under a per-bucket lock; reads are lock-free and integrity-checked.
class DiskProvenanceStore {
    static constexpr std::size_t kBuckets = 256;
    static constexpr std::size_t kMaxBucketEntries = 128;
    static constexpr std::size_t kMaxStringBytes = 4096;
    static constexpr std::size_t kMaxBucketBytes = std::size_t(2) << 20;
    static constexpr std::size_t kHeaderBytes = 8 + 4 + 16;
    static constexpr char kMagicV1[8] = {'V', 'C', 'R', 'P', 'R', 'O', 'V', '1'};
    static constexpr char kMagicV2[8] = {'V', 'C', 'R', 'P', 'R', 'O', 'V', '2'};

    struct Record {
        std::uint64_t device = 0;
        std::uint64_t inode = 0;
        std::int64_t size = 0;
        platform::FileTime modified{};
        platform::FileTime changed{};
        std::uint64_t total = 0;
        std::uint64_t index_hash = 0;
        std::int64_t published_ns = 0;
        ContentDigest content_hash{0, 0};
        bool is_missing = false;
        bool exists = true;
        bool has_content_hash = false;
        std::string shard_path;
        std::string chunk_key;
        std::string etag;
        std::string modified_hdr;
    };

    struct MutexTable {
        long pid = platform::process_id();
        std::array<std::mutex, kBuckets> locks;
    };

    static std::mutex& bucket_mutex(std::size_t bucket)
    {
        static std::atomic<MutexTable*> table{new MutexTable};
        auto* cur = table.load(std::memory_order_acquire);
        if (cur->pid != platform::process_id()) {
            auto* fresh = new MutexTable;
            if (table.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel)) cur = fresh;
            else delete fresh;
        }
        return cur->locks[bucket & (kBuckets - 1)];
    }

    static std::size_t bucket_of(const std::string& shard_path, const std::string& chunk_key, bool is_missing)
    {
        std::string key;
        key.reserve(shard_path.size() + chunk_key.size() + 2);
        key.append(shard_path);
        key.push_back('\0');
        key.append(chunk_key);
        key.push_back(is_missing ? '\1' : '\0');
        const auto h = hash_bytes_128(reinterpret_cast<const std::uint8_t*>(key.data()), key.size());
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

    static bool read_bucket_file(const std::filesystem::path& path, std::vector<Record>& records)
    {
        records.clear();
        const int fd = platform::open_file(path, O_RDONLY);
        if (fd < 0)
            return false;
        std::vector<std::uint8_t> raw;
        bool ok = false;
        platform::FileStat st{};
        if (platform::fstat(fd, st) == 0 && st.regular &&
            st.size >= static_cast<std::int64_t>(kHeaderBytes) &&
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
        const bool is_v2 = ok && std::memcmp(raw.data(), kMagicV2, 8) == 0;
        const bool is_v1 = ok && !is_v2 && std::memcmp(raw.data(), kMagicV1, 8) == 0;
        if (!is_v1 && !is_v2)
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
                (is_v2 && !read_pod(cur, end, rec.published_ns)) ||
                !read_pod(cur, end, rec.content_hash[0]) ||
                !read_pod(cur, end, rec.content_hash[1]) ||
                !read_pod(cur, end, flags) ||
                !read_str(cur, end, rec.shard_path) ||
                !read_str(cur, end, rec.chunk_key) ||
                !read_str(cur, end, rec.etag) ||
                !read_str(cur, end, rec.modified_hdr)) {
                records.clear();
                return false;
            }
            rec.is_missing = (flags & 1u) != 0;
            rec.exists = (flags & 2u) != 0;
            rec.has_content_hash = (flags & 4u) != 0;
            records.push_back(std::move(rec));
        }
        return cur == end;
    }

    static std::vector<std::uint8_t> serialize_bucket(const std::vector<Record>& records)
    {
        std::vector<std::uint8_t> out;
        out.resize(kHeaderBytes);
        std::memcpy(out.data(), kMagicV2, 8);
        const std::uint32_t count = static_cast<std::uint32_t>(records.size());
        std::memcpy(out.data() + 8, &count, 4);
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
            append_pod(out, rec.content_hash[0]);
            append_pod(out, rec.content_hash[1]);
            append_pod(out, flags);
            append_str(out, rec.shard_path);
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
    };

    static void record(const std::string& layer_root, const platform::FileStat& st,
                       const std::string& shard_path, const std::string& chunk_key,
                       bool is_missing, const ProvenancePtr& provenance,
                       bool has_content_hash, ContentDigest content_hash,
                       std::int64_t published_ns = 0)
    {
        if (layer_root.empty() || !provenance || !provenance->valid)
            return;
        if (shard_path.size() > kMaxStringBytes || chunk_key.size() > kMaxStringBytes ||
            provenance->etag.size() > kMaxStringBytes || provenance->modified.size() > kMaxStringBytes)
            return;
        if (published_ns == 0)
            published_ns = current_realtime_ns();
        try {
            const std::size_t bucket = bucket_of(shard_path, chunk_key, is_missing);
            std::lock_guard lock(bucket_mutex(bucket));
            const auto dir = utf8Path(layer_root) / ".vc_reader_prov";
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
                return;
            const auto lock_path = dir / bucket_name(bucket, "lock");
            const int lfd = platform::open_file(lock_path, O_RDWR | O_CREAT, 0644);
            if (lfd < 0)
                return;
            struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) ::close(fd); } } guard{lfd};
            while (platform::lock_exclusive(lfd, true) != 0) {
                if (errno == EINTR) continue;
                return;
            }
            const auto bin_path = dir / bucket_name(bucket, "bin");
            std::vector<Record> records;
            read_bucket_file(bin_path, records);
            std::erase_if(records, [&](const Record& r) {
                return r.is_missing == is_missing && r.chunk_key == chunk_key && r.shard_path == shard_path;
            });
            Record next;
            next.device = st.device;
            next.inode = st.inode;
            next.size = st.size;
            next.modified = st.modified;
            next.changed = st.changed;
            next.total = provenance->total;
            next.index_hash = provenance->index_hash;
            next.published_ns = published_ns;
            next.content_hash = content_hash;
            next.is_missing = is_missing;
            next.exists = provenance->exists;
            next.has_content_hash = has_content_hash;
            next.shard_path = shard_path;
            next.chunk_key = chunk_key;
            next.etag = provenance->etag;
            next.modified_hdr = provenance->modified;
            records.push_back(std::move(next));
            if (records.size() > kMaxBucketEntries)
                records.erase(records.begin(), records.begin() + static_cast<std::ptrdiff_t>(records.size() - kMaxBucketEntries));
            const auto bytes = serialize_bucket(records);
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
                                         bool is_missing, const ContentDigest* content_hash,
                                         bool stat_only_time_check = false)
    {
        if (layer_root.empty() || shard_path.empty())
            return {};
        if (st.inode == 0 && !is_missing && !content_hash && !stat_only_time_check)
            return {};
        try {
            const std::size_t bucket = bucket_of(shard_path, chunk_key, is_missing);
            const auto bin_path = utf8Path(layer_root) / ".vc_reader_prov" / bucket_name(bucket, "bin");
            std::vector<Record> records;
            if (!read_bucket_file(bin_path, records))
                return {};
            for (auto it = records.rbegin(); it != records.rend(); ++it) {
                const auto& rec = *it;
                if (rec.is_missing != is_missing ||
                    rec.chunk_key != chunk_key ||
                    rec.shard_path != shard_path ||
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
                p->shard_path = rec.shard_path;
                p->etag = rec.etag;
                p->modified = rec.modified_hdr;
                p->total = rec.total;
                p->index_hash = rec.index_hash;
                return {std::move(p), rec.published_ns};
            }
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

inline void record_disk_provenance(const std::string& layer_root, const platform::FileStat& st,
                                   const std::string& shard_path, const std::string& chunk_key,
                                   bool is_missing, const ProvenancePtr& provenance,
                                   bool has_content_hash, ContentDigest content_hash,
                                   std::uint64_t publish_seq = 0)
{
    if (!provenance || !provenance->valid)
        return;
    const std::int64_t now_ns = current_realtime_ns();
    DiskProvenanceRegistry::instance().record(
        st, shard_path, chunk_key, is_missing, provenance, has_content_hash, content_hash,
        publish_seq, now_ns, /*from_l2_promotion=*/false);
    DiskProvenanceStore::record(
        layer_root, st, shard_path, chunk_key, is_missing, provenance, has_content_hash, content_hash, now_ns);
}

inline ProvenancePtr lookup_disk_provenance(const std::string& layer_root, const platform::FileStat& st,
                                            const std::string& shard_path, const std::string& chunk_key,
                                            bool is_missing, const ContentDigest* content_hash)
{
    if (shard_path.empty())
        return {};
    if (auto prov = DiskProvenanceRegistry::instance().lookup(st, shard_path, chunk_key, is_missing, content_hash))
        return prov;
    auto hit = DiskProvenanceStore::lookup_with_time(layer_root, st, shard_path, chunk_key, is_missing, content_hash);
    if (hit.provenance && hit.provenance->valid) {
        DiskProvenanceRegistry::instance().record(
            st, shard_path, chunk_key, is_missing, hit.provenance, content_hash != nullptr,
            content_hash ? *content_hash : ContentDigest{0, 0},
            /*publish_seq=*/0, hit.published_ns, /*from_l2_promotion=*/true);
    }
    return hit.provenance;
}

inline bool disk_entry_published_after(const std::string& layer_root, const platform::FileStat& st,
                                       const std::string& shard_path, const std::string& chunk_key,
                                       bool is_missing, std::uint64_t disk_start_seq,
                                       std::int64_t start_realtime_ns)
{
    auto& reg = DiskProvenanceRegistry::instance();
    if (auto in_mem = reg.published_after(st, layer_root, shard_path, chunk_key, is_missing,
                                          disk_start_seq, start_realtime_ns))
        return *in_mem;
    const std::int64_t changed_ns = st.changed.seconds * 1000000000LL + st.changed.nanoseconds;
    if (changed_ns > start_realtime_ns)
        return true;
    constexpr std::int64_t kCoarseClockWindowNs = 100000000LL; // 100 ms coarse-jiffy disambiguation window
    if (!shard_path.empty() && changed_ns + kCoarseClockWindowNs >= start_realtime_ns) {
        const auto hit = DiskProvenanceStore::lookup_with_time(
            layer_root, st, shard_path, chunk_key, is_missing, nullptr, /*stat_only_time_check=*/true);
        if (hit.provenance && hit.provenance->valid && hit.published_ns != 0)
            return hit.published_ns > start_realtime_ns;
    }
    return false;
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
        if (policies.size() > 256)
            for (auto it = policies.begin(); it != policies.end();)
                if (it->second.expired()) it = policies.erase(it); else ++it;
        auto policy = std::make_shared<ChannelPolicy>();
        policies[identity] = policy;
        return policy;
    }
};
} // namespace vcr
