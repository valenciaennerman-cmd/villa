// Process-local policy shared by every live reader of one array identity.
#pragma once
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "lru.hpp"
#include "platform_io.hpp"
#include "single_flight.hpp"
#include "memory_cache.hpp"
#include "channel_decode.hpp"

namespace vcr {
struct ChunkLoad {
    bool available=true,complete=false;
    ChunkPtr whole;
    std::vector<DecodedChannel> channels;
    std::shared_ptr<MemoryCache> cache;
    // Immutable remote-shard revision provenance for full-read consistency across SingleFlight joins.
    ProvenancePtr provenance;
    // True when this load was fulfilled from an unprovenanced cache entry (e.g. a disk file
    // published by a separate process) rather than a remote shard or provenanced cache entry.
    bool from_unprovenanced_cache=false;
};

// Bounded, fork-safe process-local registry mapping published disk-cache file identities
// (device, inode, size, mtime, shard_path, chunk_key, is_missing) to their immutable
// remote-shard provenance. Entries are recorded from the temporary file descriptor before
// atomic rename so readers opening the published file can verify provenance against the
// exact same open descriptor without TOCTOU races or persistent cache-format changes.
class DiskProvenanceRegistry {
    struct Entry {
        std::int64_t size = 0;
        platform::FileTime modified{};
        std::string shard_path;
        std::string chunk_key;
        bool is_missing = false;
        ProvenancePtr provenance;
    };
    static constexpr std::size_t kMaxEntries = 8192;

    static std::string make_key(std::uint64_t device, std::uint64_t inode)
    {
        std::string key(16, '\0');
        std::memcpy(key.data(), &device, 8);
        std::memcpy(key.data() + 8, &inode, 8);
        return key;
    }

    long pid_ = platform::process_id();
    std::mutex mutex_;
    Lru<Entry> entries_{kMaxEntries};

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

    void record(const platform::FileStat& st, std::string shard_path, std::string chunk_key,
                bool is_missing, ProvenancePtr provenance)
    {
        if (st.inode == 0 || !provenance || !provenance->valid)
            return;
        auto key = make_key(st.device, st.inode);
        std::lock_guard lock(mutex_);
        entries_.put(key, Entry{st.size, st.modified, std::move(shard_path), std::move(chunk_key),
                                is_missing, std::move(provenance)}, 1);
    }

    ProvenancePtr lookup(const platform::FileStat& st, const std::string& shard_path,
                         const std::string& chunk_key, bool is_missing)
    {
        if (st.inode == 0)
            return {};
        auto key = make_key(st.device, st.inode);
        std::lock_guard lock(mutex_);
        const auto* rec = entries_.get(key);
        if (!rec)
            return {};
        if (rec->size != st.size ||
            rec->modified.seconds != st.modified.seconds ||
            rec->modified.nanoseconds != st.modified.nanoseconds ||
            rec->is_missing != is_missing ||
            rec->chunk_key != chunk_key ||
            rec->shard_path != shard_path)
            return {};
        return rec->provenance;
    }
};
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
