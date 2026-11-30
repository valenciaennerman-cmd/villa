// C++ read path for one Zarr array: plan, then resolve every chunk through
// the memory cache, the disk layers (in their own formats) and the remote, and
// copy into the caller's output buffers.
#pragma once

#include "chunk_io.hpp"
#include "output.hpp"
#include "sampling_math.hpp"
#include "dense_affine.hpp"
#include "codecs.hpp"
#include "disk_cache.hpp"
#include "http.hpp"
#include "memory_cache.hpp"
#include "channel_policy.hpp"
#include "channel_decode.hpp"
#include "thread_pool.hpp"
#include "write_behind.hpp"
#include "zarr_storage.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vcr {

// Coordinate providers let point arrays and procedural grids share the sampler.
template <class T>
struct PointCoordinates {
    using value_type = T;
    const T* data;
    std::size_t ndim;
    std::int64_t base(std::size_t) const { return 0; }
    const T* operator()(std::size_t p, T*) const { return data + p * ndim; }
    void prefetch(std::size_t p) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(data + p * ndim);
#endif
    }
};

// A regular 3-D output grid in source-array coordinates. No voxel-sized
// coordinate buffer: each point is reconstructed in the chosen scalar type.
template<class Real>
struct BasicAffineCoordinates {
    using value_type = Real;
    std::int64_t base(std::size_t) const { return 0; }
    std::array<std::size_t, 3> shape;
    std::array<Real, 3> origin;
    std::array<Real, 9> axes;  // row major: columns are output-axis steps

    const Real* operator()(std::size_t p, Real* c) const {
        const auto x = p % shape[2];
        p /= shape[2];
        const auto y = p % shape[1], z = p / shape[1];
        for (std::size_t i = 0; i < 3; ++i) {
            if constexpr (std::is_same_v<Real,float>) c[i]=sampling::affine(origin[i],axes.data()+3*i,float(z),float(y),float(x));
            else c[i] = origin[i] + axes[3*i] * z + axes[3*i+1] * y + axes[3*i+2] * x;
        }
        return c;
    }
    void prefetch(std::size_t) const {}
};

using AffineCoordinates = BasicAffineCoordinates<double>;

// Float32 CT paths: global location is integer, arithmetic local.
template<class Coordinates>
struct RebasedCoordinates : Coordinates {
    std::array<std::int64_t, 3> offset{};
    std::int64_t base(std::size_t axis) const { return offset[axis]; }
};
using FloatAffine = RebasedCoordinates<BasicAffineCoordinates<float>>;

// A scalar view of CZYX coordinates. The integer channel never participates in
// interpolation; spatial coordinates retain their original precision/origin.
template<class Coordinates>
struct ChannelCoordinates {
    using value_type = typename Coordinates::value_type;
    static constexpr std::size_t kDimensions = 4;
    const Coordinates& spatial;
    std::int64_t channel;
    std::int64_t base(std::size_t axis) const {
        return axis ? spatial.base(axis - 1) : channel;
    }
    const value_type* operator()(std::size_t p, value_type* out) const {
        value_type scratch[3];
        const auto* xyz = spatial(p, scratch);
        out[0] = std::is_integral_v<value_type> ? value_type(channel) : value_type(0);
        std::copy_n(xyz, 3, out + 1);
        return out;
    }
    void prefetch(std::size_t p) const { spatial.prefetch(p); }
};

// An integer origin for (n, 3) points to be sampled in local float32 coordinates: the
// floor of their low corner. nullopt when they span too far for that to keep local
// rounding below 1/4096 voxel, independent of point order. Non-finite points do not count.
template <class T>
std::optional<std::array<std::int64_t, 3>> pointOrigin(const T* points, std::size_t n)
{
    T low[3] = {INFINITY, INFINITY, INFINITY}, high[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < n; ++i, points += 3) {
        if (!std::isfinite(points[0]) || !std::isfinite(points[1]) || !std::isfinite(points[2]))
            continue;
        for (int a = 0; a < 3; ++a) {
            low[a] = std::min(low[a], points[a]);
            high[a] = std::max(high[a], points[a]);
        }
    }
    std::array<std::int64_t, 3> base{0, 0, 0};
    if (std::isfinite(low[0]))
        for (int a = 0; a < 3; ++a) {
            base[a] = static_cast<std::int64_t>(std::clamp(std::floor(double(low[a])), 0., double(1LL << 30)));
            if (double(low[a]) - base[a] < -4096 || double(high[a]) - base[a] > 4096)
                return std::nullopt;
        }
    return base;
}

// Points as float32 relative to an integer origin, the form the float32 CT paths take.
// `dispersed`: they span too far to share one (see pointOrigin), and `local` is empty:
// sample their own coordinates in float64. A given origin is used as it is.
struct LocalPoints {
    std::vector<float> local;
    std::array<std::int64_t, 3> base{0, 0, 0};
    bool dispersed = false;
};
inline std::array<std::int64_t, 3> checkedCoordinateOrigin(const Index& origin)
{
    if (origin.size() != 3)
        throw std::invalid_argument("coordinate_origin must have three integers in [0, 2**30]");
    for (const auto v : origin)
        if (v < 0 || v > (1LL << 30))
            throw std::invalid_argument("coordinate_origin must have three integers in [0, 2**30]");
    return {origin[0], origin[1], origin[2]};
}
template <class T>
LocalPoints localPoints(const T* points, std::size_t n, const std::optional<Index>& origin = std::nullopt)
{
    LocalPoints out;
    if (origin) {
        out.base = checkedCoordinateOrigin(*origin);
        out.local.resize(3 * n);
        for (std::size_t i = 0; i < 3 * n; ++i)
            out.local[i] = static_cast<float>(points[i]);
        return out;
    }
    const auto base = pointOrigin(points, n);
    if (!base) {
        out.dispersed = true;
        return out;
    }
    out.base = *base;
    out.local.resize(3 * n);
    for (std::size_t i = 0; i < 3 * n; ++i)
        out.local[i] = static_cast<float>(points[i] - static_cast<T>(out.base[i % 3]));
    return out;
}

// A crop shape the float32 CT paths accept.
inline std::array<std::int64_t, 3> checkedCropShape(const Index& shape)
{
    std::int64_t count = 1;
    bool ok = shape.size() == 3;
    if (ok)
        for (const auto n : shape) {
            ok &= n >= 0 && n <= (1LL << 24);
            if (ok && n && count > std::numeric_limits<std::int64_t>::max() / 4 / n)
                ok = false;
            else if (ok)
                count *= n;
        }
    if (!ok)
        throw std::invalid_argument("shape must have three nonnegative dimensions <= 2**24");
    return {shape[0], shape[1], shape[2]};
}

// An oriented crop's first sample as float32 relative to an integer origin: the floor of
// the sample (clamped to the volume's range), or the given origin.
struct LocalOrigin {
    std::array<std::int64_t, 3> base{0, 0, 0};
    std::array<float, 3> origin{0, 0, 0};
};
template <class T>
LocalOrigin localOrigin(const T* origin, const std::optional<Index>& coordinateOrigin = std::nullopt)
{
    LocalOrigin out;
    for (int a = 0; a < 3; ++a)
        if (!std::isfinite(origin[a]))
            throw std::invalid_argument("origin and axes must be finite with shapes (3,) and (3, 3)");
    if (coordinateOrigin) {
        out.base = checkedCoordinateOrigin(*coordinateOrigin);
        for (int a = 0; a < 3; ++a)
            out.origin[a] = static_cast<float>(origin[a]);
    } else {
        for (int a = 0; a < 3; ++a) {
            out.base[a] = static_cast<std::int64_t>(std::clamp(std::floor(double(origin[a])), 0., double(1LL << 30)));
            out.origin[a] = static_cast<float>(origin[a] - static_cast<T>(out.base[a]));
        }
    }
    for (const float v : out.origin)
        if (!std::isfinite(v))
            throw std::invalid_argument("origin overflows float32");
    return out;
}

// Linear chunk index -> dense id, for grouping point reads by chunk (open addressing).
class ChunkIds {
public:
    // The id of `key` (>= 0); if absent, inserts it with id `fresh` and returns that.
    std::uint32_t find_or_insert(std::int64_t key, std::uint32_t fresh)
    {
        if (2 * (size_ + 1) > keys_.size())
            grow();
        const std::size_t mask = keys_.size() - 1;
        for (std::size_t i = slot(key);; i = (i + 1) & mask) {
            if (keys_[i] == key)
                return ids_[i];
            if (keys_[i] == kEmpty) {
                keys_[i] = key;
                ids_[i] = fresh;
                ++size_;
                return fresh;
            }
        }
    }

private:
    static constexpr std::int64_t kEmpty = -1;

    std::size_t slot(std::int64_t key) const
    {
        return static_cast<std::size_t>((static_cast<std::uint64_t>(key) * 0x9E3779B97F4A7C15ull) >> shift_);
    }

    void grow()
    {
        std::vector<std::int64_t> keys = std::move(keys_);
        std::vector<std::uint32_t> ids = std::move(ids_);
        const std::size_t capacity = std::max<std::size_t>(64, 2 * keys.size());
        keys_.assign(capacity, kEmpty);
        ids_.assign(capacity, 0);
        shift_ = 64 - std::countr_zero(capacity);
        const std::size_t mask = capacity - 1;
        for (std::size_t j = 0; j < keys.size(); ++j) {
            if (keys[j] == kEmpty)
                continue;
            std::size_t i = slot(keys[j]);
            while (keys_[i] != kEmpty)
                i = (i + 1) & mask;
            keys_[i] = keys[j];
            ids_[i] = ids[j];
        }
    }

    std::vector<std::int64_t> keys_;
    std::vector<std::uint32_t> ids_;
    std::size_t size_ = 0;
    int shift_ = 64;
};

// One directory holding chunk files of the array, in one format.
struct LayerSpec {
    // "array": the array itself (a local store; an absent chunk is not stored).
    // "decoded": vc_reader / vesuvius decoded cache (<key>.missing markers).
    // "vc3d-mirror": VC3D source mirror (<key>.empty markers).
    // "vc3d-delta3d": VC3D Delta3D cache (<empty_root>/<key>.empty markers).
    std::string kind;
    std::string root;
    std::string codec;       // how this layer stores chunks: "" (raw), "blosc", "vc-delta3d"
    std::string empty_root;  // vc3d-delta3d only
    bool allow_lossy = false;
};

// Fills `out` (one decoded chunk, C order, padding included at the array edge)
// with the chunk at a chunk-grid index; returns false when the whole chunk is the
// fill value. Called concurrently for distinct chunks, at most once per chunk at a time.
using ChunkCompute = std::function<bool(const Index& chunk, std::uint8_t* out)>;

struct ArraySpec {
    Index shape, chunks;
    std::size_t itemsize = 1;
    std::vector<std::uint8_t> fill;  // one element's bytes
    std::string separator = ".";
    std::string identity;            // memory-cache namespace
    std::string channel_identity;    // source identity, independent of cache encoding/quality
    std::vector<LayerSpec> layers;
    int write_layer = -1;            // index into layers, or -1
    std::string remote_url;          // "" for a purely local array
    std::string remote_codec;
    std::string source_root, source_prefix;  // v3 physical objects; cache keys stay logical
    Index shard_chunks;
    bool shard_index_end = true, shard_index_crc = false;
    bool offline = false;            // never fetch: a chunk in no layer raises CacheMiss
    // Offline: a chunk in no layer reads as fill instead, is remembered as absent in the
    // memory cache, and is recorded (Array::offline_misses), so a caller can complete a
    // read and learn every chunk the caches lacked.
    bool offline_fill = false;
    std::string read_mode = "slab";  // raw local chunks: "slab" (pread rows) or "mmap"
    bool hint = false;               // queue readahead for every piece before reading
    std::size_t threads = 16;
    std::size_t writer_threads = 4;                    // background disk-cache writes
    std::size_t max_pending_write_bytes = 1ull << 30;  // beyond this much unwritten data, writes are dropped
    std::shared_ptr<DiskCache> disk_cache;
    HttpOptions http;
    ChunkCompute compute;            // the chunk source of a computed array (no remote or store)
    // Every read runs on its calling thread alone (threads must be 0) and fetches or
    // computes a missing chunk itself, never waiting for another read of the same
    // chunk: for sources bound to the reader's thread.
    bool caller_thread_only = false;
};

struct Stats {
    std::atomic<std::uint64_t> channel_read_bytes{0}, channel_decoded_bytes{0};
    std::atomic<std::uint64_t> memory_hits{0}, pending_hits{0}, disk_hits{0}, remote_fetches{0},
        remote_missing{0}, remote_bytes{0}, write_errors{0}, computed{0},
        corrupt{0},          // chunks that did not decode (skipped; see Array::last_corrupt_chunk)
        offline_misses{0},   // distinct chunks an offline_fill array read as fill (in no layer)
        dropped_writes{0};   // cache writes skipped because the write queue was over budget
};

class Array {
public:
    Array(ArraySpec spec, std::shared_ptr<MemoryCache> cache)
        : spec_(std::move(spec)), cache_(std::move(cache)), pool_(sharedPool(spec_.threads)), maps_(8192),
          channel_policy_(ChannelPolicy::for_array(spec_.channel_identity.empty() ? spec_.identity : spec_.channel_identity))
    {
        const std::size_t nd = spec_.shape.size();
        if (nd == 0 || spec_.chunks.size() != nd)
            throw std::invalid_argument("shape and chunks must have the same, nonzero rank");
        if (spec_.fill.size() != spec_.itemsize)
            throw std::invalid_argument("fill must be one element");
        chunk_strides_ = c_strides(spec_.chunks, spec_.itemsize);
        chunk_bytes_ = static_cast<std::size_t>(chunk_strides_[0] * spec_.chunks[0]);
        grid_.resize(nd);
        chunk_shift_.resize(nd, -1);
        for (std::size_t i = 0; i < nd; ++i) {
            grid_[i] = (spec_.shape[i] + spec_.chunks[i] - 1) / spec_.chunks[i];
            const auto c = static_cast<std::uint64_t>(spec_.chunks[i]);
            if (std::has_single_bit(c))
                chunk_shift_[i] = std::countr_zero(c);
        }
        for (auto& l : spec_.layers)
            codecs_.push_back(parse_chunk_codec(l.codec));
        layer_pub_readers_.resize(spec_.layers.size());
        for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
            if (auto dbp = find_layer_sqlite_db(spec_.layers[li]))
                layer_pub_readers_[li] = std::make_shared<SqlitePubReader>(std::move(*dbp));
        }
        remote_codec_ = parse_chunk_codec(spec_.remote_codec);
        if (!spec_.remote_url.empty() && !spec_.offline)
            http_ = std::make_unique<HttpClient>(spec_.http);
        if (!spec_.source_root.empty() && !spec_.offline)
            source_ = std::make_unique<ZarrStorage>(spec_.source_root, spec_.source_prefix, spec_.separator,
                spec_.shard_chunks, spec_.shard_index_end, spec_.shard_index_crc, chunk_bytes_, http_.get(),
                stats_.remote_fetches, stats_.remote_bytes);
        if (spec_.compute && (!spec_.remote_url.empty() || !spec_.source_root.empty()))
            throw std::invalid_argument("a computed array has no remote or stored source");
        if (spec_.caller_thread_only && spec_.threads != 0)
            throw std::invalid_argument("a caller-thread-only array has no workers");
        if (spec_.write_layer >= 0 && codecs_.at(spec_.write_layer) == Codec::Delta3d && nd != 3)
            throw std::invalid_argument("Delta3D caches hold 3-D chunks only");
        if (spec_.write_layer >= 0)
            writes_ = std::make_unique<WriteBehind>(spec_.writer_threads, spec_.max_pending_write_bytes);
    }

    // Waits for every queued disk-cache write.
    std::size_t threads() const { return spec_.threads; }

    void flush()
    {
        if (writes_)
            writes_->flush();
    }

    void close_pub_readers()
    {
        std::lock_guard lock(pub_readers_mutex_);
        for (auto& r : layer_pub_readers_)
            r.reset();
    }

    std::size_t pending_writes() { return writes_ ? writes_->outstanding() : 0; }

    // While one is alive, a full write queue makes reads wait instead of dropping
    // the cache write: for callers (prefill) whose point is the chunks on disk.
    class KeepWrites {
    public:
        explicit KeepWrites(Array& array) : array_(array) { ++array_.keep_writes_; }
        ~KeepWrites() { --array_.keep_writes_; }
        KeepWrites(const KeepWrites&) = delete;
        KeepWrites& operator=(const KeepWrites&) = delete;

    private:
        Array& array_;
    };
    std::size_t ndim() const noexcept { return spec_.shape.size(); }
    const ArraySpec& spec() const noexcept { return spec_; }
    const std::shared_ptr<MemoryCache>& memory_cache() const noexcept { return cache_; }
    // Leading axis contains channels; requests accumulate across all live readers
    // with this array identity. Ordinary readers keep whole-chunk behavior until
    // one caller opts in. No encoded cache or second decoded budget is created.
    void request_channel_cache(const Index& channels)
    {
        if (ndim() < 2) throw std::invalid_argument("channel caching requires a leading channel axis");
        std::lock_guard lock(channel_policy_->mutex);
        for (auto c : channels)
            if (c < 0 || c >= spec_.shape[0]) throw std::out_of_range("cache channel outside array");
        const auto previous_count=channel_policy_->relevant.size();
        channel_policy_->relevant.insert(channels.begin(), channels.end());
        if (previous_count==channel_policy_->relevant.size() &&
            channel_policy_->enabled.load(std::memory_order_relaxed)) return;
        auto registration=std::make_unique<const ChannelPolicy::Channels>(
            channel_policy_->relevant.begin(),channel_policy_->relevant.end());
        const auto* published=registration.get();
        channel_policy_->registrations.push_back(std::move(registration));
        channel_policy_->registration.store(published,std::memory_order_release);
        channel_policy_->enabled.store(true, std::memory_order_release);
    }
    bool channel_cache_enabled() const noexcept { return channel_policy_->enabled.load(std::memory_order_acquire); }
    Index cache_channels() const
    {
        const auto* registration=channel_policy_->registration.load(std::memory_order_acquire);
        return registration ? *registration : Index{};
    }
    void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) { pool_->parallel_for(n,fn); }
    std::size_t itemsize() const noexcept { return spec_.itemsize; }

    // Credentials for later fetches (e.g. refreshed temporary keys).
    void set_auth(Auth auth)
    {
        if (http_)
            http_->set_auth(std::move(auth));
    }

    enum class Bounds { Fill, Strict };

    // Reads every region [start, start+size) into its C-order output buffer.
    // Parts outside the array, and chunks that are not stored, read as fill. A null
    // output only brings the region's chunks into the caches (nothing is copied).
    // `stream`: raw local chunks missing from the memory cache are copied straight
    // into the outputs without being read whole and inserted (callers with their
    // own cache, e.g. the CUDA reader). Memory-cache hits are still used.
    // `cancel`: once set, no further chunk is started and the read throws Cancelled
    // (chunks already started finish; outputs are then partly written). `complete`,
    // when given, is set per region before returning or throwing: 1 when the region's
    // output was written in full (always 1 for regions with a null output).
    void read_many(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                   const std::vector<std::uint8_t*>& outs, const BoxOutput* output = nullptr,
                   bool stream = false, const std::atomic<bool>* cancel = nullptr,
                   std::vector<std::uint8_t>* complete = nullptr)
    {
        read_many(starts, sizes, outs, Bounds::Fill, output, stream, cancel, complete);
    }

    // Strict reads reject nonempty regions outside the array before touching
    // any output. Missing chunks still read as fill. Empty regions are no-ops.
    void read_many(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                   const std::vector<std::uint8_t*>& outs, Bounds bounds,
                   const BoxOutput* output = nullptr, bool stream = false,
                   const std::atomic<bool>* cancel = nullptr, std::vector<std::uint8_t>* complete = nullptr)
    {
        const std::size_t nd = spec_.shape.size();
        if (starts.size() != sizes.size() || starts.size() != outs.size())
            throw std::invalid_argument("region starts, sizes and outputs must have equal counts");
        if (bounds == Bounds::Strict) {
            for (std::size_t r = 0; r < starts.size(); ++r) {
                const auto& start = starts[r];
                const auto& size = sizes[r];
                if (std::find(size.begin(), size.end(), 0) != size.end())
                    continue;
                if (start.size() != nd || size.size() != nd)
                    throw std::invalid_argument("region rank does not match the array");
                for (std::size_t i = 0; i < nd; ++i)
                    if (start[i] < 0 || size[i] < 0 || start[i] > spec_.shape[i] ||
                        size[i] > spec_.shape[i] - start[i])
                        throw std::out_of_range("region outside the array: " + spec_.identity);
            }
        }
        std::vector<Index> out_strides(starts.size());
        std::map<std::int64_t, std::size_t> slot;  // linear chunk index -> work item (ordered: locality)
        std::vector<Work> work;
        for (std::size_t r = 0; r < starts.size(); ++r) {
            const Index& start = starts[r];
            const Index& size = sizes[r];
            if (bounds == Bounds::Strict && std::find(size.begin(), size.end(), 0) != size.end())
                continue;
            if (start.size() != nd || size.size() != nd)
                throw std::invalid_argument("region rank does not match the array");
            out_strides[r] = c_strides(size, output ? output->itemsize : spec_.itemsize);
            if (std::any_of(size.begin(), size.end(), [](std::int64_t n) { return n <= 0; }))
                continue;  // nothing to read or fill
            Index lo(nd), hi(nd);
            bool empty = false, clipped = false;
            for (std::size_t i = 0; i < nd; ++i) {
                lo[i] = std::max<std::int64_t>(start[i], 0);
                hi[i] = std::min<std::int64_t>(start[i] + size[i], spec_.shape[i]);
                empty |= hi[i] <= lo[i];
                clipped |= lo[i] != start[i] || hi[i] != start[i] + size[i];
            }
            if ((empty || clipped) && outs[r])  // outside the array reads as fill; the inside is overwritten below
                fill_box(outs[r], out_strides[r], size, output ? output->fill : spec_.fill);
            if (empty)
                continue;
            Index c0(nd), c1(nd);
            for (std::size_t i = 0; i < nd; ++i) {
                c0[i] = lo[i] / spec_.chunks[i];
                c1[i] = (hi[i] - 1) / spec_.chunks[i];
            }
            Index idx = c0;
            do {
                std::int64_t linear = 0;
                Piece p;
                p.region = r;
                p.src_lo.resize(nd);
                p.extent.resize(nd);
                Index dst_lo(nd);
                for (std::size_t i = 0; i < nd; ++i) {
                    linear = linear * grid_[i] + idx[i];
                    const std::int64_t base = idx[i] * spec_.chunks[i];
                    const std::int64_t a = std::max(lo[i], base), b = std::min(hi[i], base + spec_.chunks[i]);
                    p.src_lo[i] = a - base;
                    p.extent[i] = b - a;
                    dst_lo[i] = a - start[i];
                }
                auto [it, fresh] = slot.emplace(linear, work.size());
                if (fresh)
                    work.push_back(Work{idx, {}, {}});
                if (outs[r]) {
                    p.dst = outs[r] + offset_of(dst_lo, out_strides[r]);
                    work[it->second].pieces.push_back(std::move(p));
                }
            } while (next_index(idx, c0, c1));
        }
        std::vector<Work> ordered;  // chunk order: locality
        ordered.reserve(work.size());
        for (auto& [linear, i] : slot)
            ordered.push_back(std::move(work[i]));
        if (complete)
            complete->assign(starts.size(), 1);
        std::vector<std::uint8_t> resolved;
        try {
            run(ordered, out_strides, nullptr, output, stream, cancel, complete ? &resolved : nullptr);
        } catch (const Cancelled&) {
            for (std::size_t w = 0; complete && w < ordered.size(); ++w)
                if (!resolved[w])
                    for (const auto& piece : ordered[w].pieces)
                        (*complete)[piece.region] = 0;
            throw;
        }
    }

    void read_many_float(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                         const std::vector<std::uint8_t*>& outs, const ElementType& type, bool out64)
    {
        auto output = out64 ? BoxOutput::make<double>(type, spec_.fill) : BoxOutput::make<float>(type, spec_.fill);
        read_many(starts, sizes, outs, &output);
    }

    // Reads the elements at `n` points into `out` (one element each, in order).
    // `coords` holds each point's indices, C order. Points outside the array read as fill.
    void read_points(const std::int64_t* coords, std::size_t n, std::uint8_t* out)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out);
    }

    // Element nearest to each real-valued point (voxel i at coordinate i, ties up),
    // written as stored. Points outside the array, and non-finite ones, read as fill.
    void sample_nearest(const double* coords, std::size_t n, std::uint8_t* out)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out);
    }

    // N-linear interpolation at real-valued points (voxel i at coordinate i): the weighted
    // sum of the 2^k neighbouring elements, k being the axes on which the point is not
    // on the grid. Neighbours outside the array read as fill. Non-finite points give NaN.
    // Computed in double; `out` holds float (out64 false) or double values.
    void sample_linear(const double* coords, std::size_t n, const ElementType& type, bool out64, void* out)
    {
        sample_linear_coordinates(PointCoordinates{coords, ndim()}, n, type, out64, out);
    }

    // sample_nearest and sample_linear from the caches alone: the memory cache, queued
    // cache writes and the disk caches (decoded, VC3D mirror and Delta3D layers), never
    // the array's source (a remote fetch, a read of its own local store, a computation),
    // so they never wait on the network or on the store's filesystem. A point that needs
    // a chunk only the source can supply gets missing[p] = 1 and its output is left as it
    // was; every other point is sampled as by the blocking call, with missing[p] = 0
    // (points outside the array read as fill without any chunk).
    void sample_nearest_cached(const double* coords, std::size_t n, std::uint8_t* out, std::uint8_t* missing)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out, missing);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out, missing);
    }

    void sample_linear_cached(const double* coords, std::size_t n, const ElementType& type, bool out64, void* out,
                              std::uint8_t* missing)
    {
        sample_linear_coordinates(PointCoordinates{coords, ndim()}, n, type, out64, out, missing);
    }

    // sample_nearest for any coordinate provider (see PointCoordinates); with `missing`,
    // from the caches alone like sample_nearest_cached.
    template <class Coordinates>
    void sample_nearest_coordinates(const Coordinates& coords, std::size_t n, std::uint8_t* out,
                                    std::uint8_t* missing = nullptr)
    {
        if constexpr (requires { Coordinates::kDimensions; }) {
            if (ndim() != Coordinates::kDimensions)
                throw std::invalid_argument("coordinate provider rank does not match array");
            read_points_as<Coordinates::kDimensions>(coords, n, out, missing);
        } else if (ndim() == 3)
            read_points_as<3>(coords, n, out, missing);
        else
            read_points_as<0>(coords, n, out, missing);
    }

    void read_affine(const AffineCoordinates& grid, std::size_t n, int order,
                     const ElementType& type, bool out64, std::uint8_t* out,
                     bool float_output = false)
    {
        if (ndim() != 3)
            throw std::invalid_argument("affine reads require a 3-D source array");
        const bool same_float = type.kind == 'f' && !type.swap && type.itemsize == (out64 ? 8 : 4);
        if (order == 0 && float_output && !same_float) {
            if (n > std::numeric_limits<std::size_t>::max() / spec_.itemsize)
                throw std::invalid_argument("nearest crop is too large");
            std::vector<std::uint8_t> raw(n * spec_.itemsize);
            read_points_as<3>(grid, n, raw.data());
            auto convert = out64 ? BoxOutput::make<double>(type, spec_.fill) : BoxOutput::make<float>(type, spec_.fill);
            if (n) convert.copy(raw.data(), {static_cast<std::int64_t>(spec_.itemsize)}, out,
                                {static_cast<std::int64_t>(convert.itemsize)}, {static_cast<std::int64_t>(n)});
        } else if (order == 0) {
            read_points_as<3>(grid, n, out);
        } else {
            sample_linear_coordinates(grid, n, type, out64, out);
        }
    }

    template <class Coordinates>
    void sample_linear_coordinates(const Coordinates& coords, std::size_t n, const ElementType& type,
                                   bool out64, void* out, std::uint8_t* missing = nullptr)
    {
        if (spec_.shape.size() > kMaxSampleDims)
            throw std::invalid_argument("sample() supports at most 16 dimensions");
        // The element loads, chosen once: native-order numbers inline, the rest through `type`.
        const auto dispatch = [&](auto load) {
            if constexpr (requires { Coordinates::kDimensions; }) {
                if (ndim() != Coordinates::kDimensions)
                    throw std::invalid_argument("coordinate provider rank does not match array");
                sample_linear_as<Coordinates::kDimensions>(coords, n, type, out64, out, load, missing);
            } else if (ndim() == 3)
                sample_linear_as<3>(coords, n, type, out64, out, load, missing);
            else
                sample_linear_as<0>(coords, n, type, out64, out, load, missing);
        };
        type.visit_load([&](auto load) {
            dispatch([load](const std::uint8_t* p) { return static_cast<double>(load(p)); });
        });
    }

    // A policy supplies its scalar arithmetic type, component offsets, cell
    // axes, interpolation and final store. It runs in the same chunk traversal
    // as sample_linear: direct from resident chunks, scratch only for splits.
    template <class Coordinates, class Policy>
    void sample_interpolated_coordinates(const Coordinates& coords, std::size_t n,
        const ElementType& type, const Policy& policy, std::uint8_t* missing = nullptr)
    {
        diagnostics::Scope planning(diagnostics::Planning);
        static_assert(Policy::custom && Policy::components>0);
        if (ndim()>kMaxSampleDims) throw std::invalid_argument("sample() supports at most 16 dimensions");
        for(std::size_t c=0;c<Policy::components;++c)
            for(std::size_t a=0;a<ndim();++a)
                if(policy.offset(c,a)<0 || policy.offset(c,a)>=spec_.shape[a])
                    throw std::invalid_argument("interpolation component offset outside array");
        type.visit_load([&](auto load) {
            const auto scalar=[load](const std::uint8_t* p){return static_cast<typename Policy::real_type>(load(p));};
            if constexpr(requires {Coordinates::kDimensions;}) {
                if(ndim()!=Coordinates::kDimensions)throw std::invalid_argument("coordinate provider rank does not match array");
                sample_linear_as<Coordinates::kDimensions>(coords,n,type,false,nullptr,scalar,missing,policy);
            } else sample_linear_as<0>(coords,n,type,false,nullptr,scalar,missing,policy);
        });
    }

    // Float32 uint8 CT entry: select a dense workspace only when its volume is
    // bounded relative to the requested samples; otherwise plan direct chunks.
    template<class Coordinates>
    void sample_u8_float32(const Coordinates& coords, std::size_t n, int order, void* out,
                          std::optional<std::int64_t> channel = std::nullopt) {
        if (ndim() != (channel ? 4 : 3) || spec_.itemsize != 1 ||
            (channel && (*channel < 0 || *channel >= spec_.shape[0])))
            throw std::invalid_argument("float32 sampling requires uint8 ZYX or a valid CZYX channel");
        if (channel) {
            const ChannelCoordinates selected{coords, *channel};
            if (order == 0) read_points_as<4>(selected,n,static_cast<std::uint8_t*>(out));
            else if (order == 1)
                sample_linear_as<4>(selected,n,ElementType{'u',1,false},false,out,
                                   [](const std::uint8_t* at) { return float(*at); });
            else throw std::invalid_argument("order must be 0 or 1");
            return;
        }
        if (order == 0) read_points_as<3>(coords,n,static_cast<std::uint8_t*>(out));
        else if (order == 1) {
            if constexpr (std::is_same_v<Coordinates,FloatAffine>) {
                sampling::DenseAffineBlock block;
                if (block.plan(coords,n)) {
                    std::vector<std::uint8_t> raw(block.count);
                    bool resident=true;
                    try {
                        read_many({Index(block.start.begin(),block.start.end())},
                                  {Index(block.size.begin(),block.size.end())},{raw.data()});
                    } catch (const CacheMiss&) {
                        // An offline cache may contain the sampled chunks but
                        // not every chunk in the enclosing box.
                        resident=false;
                    }
                    if (resident) {
                        block.sample(coords,raw.data(),static_cast<float*>(out),
                            [&](std::size_t count,const auto& fn) {
                                if (pool_->size()==1) for (std::size_t z=0;z<count;++z) fn(z);
                                else pool_->parallel_for(count,fn);
                            });
                        return;
                    }
                }
            }
            sample_linear_as<3>(coords,n,ElementType{'u',1,false},false,out,
                               [](const std::uint8_t* at) { return float(*at); });
        }
        else throw std::invalid_argument("order must be 0 or 1");
    }

    // The chunk at a chunk-grid index, decoded: nullptr when it is not stored (it
    // reads as fill). Consults the memory cache, queued cache writes, the disk layers
    // and the remote like region reads, and caches what it fetches. Offline arrays
    // raise CacheMiss for a chunk in no layer.
    ChunkPtr chunk(const Index& idx)
    {
        check_chunk_index(idx);
        if(channel_policy_->enabled.load(std::memory_order_acquire)) {
            if (source_ && source_->is_remote_sharded()) {
                ZarrStorage::ReadSession local_session;
                init_read_session(local_session);
                if (auto [found, data] = selected_span(idx, all_channels(), true, nullptr, {}, &local_session, false); found)
                    return data;
                return selected_span(idx, all_channels(), false, nullptr, {}, &local_session, true).second;
            }
            return selected_span(idx,all_channels(),false).second;
        }
        return full_span(idx,false).second;
    }

    // Copy a full decoded chunk, including stored padding at the array edge, or
    // materialize fill when absent. The destination must hold exactly one chunk.
    // Returns whether the chunk was stored. Like chunk(), uses configured caches.
    bool read_chunk(const Index& idx, std::uint8_t* out, std::size_t size)
    {
        if (size != chunk_bytes_)
            throw std::invalid_argument("destination size does not match the chunk");
        const auto data = chunk(idx);
        if (data)
            std::memcpy(out, data->data(), size);
        else
            fill_elements(out, size / spec_.itemsize, spec_.fill);
        return bool(data);
    }

    // The chunk at a chunk-grid index from the caches alone: the memory cache, queued
    // cache writes and the disk caches, never the array's source (its remote, its own
    // local store, a computation), so it never waits on the network or the store's
    // filesystem. (true, chunk or nullptr when it is not stored) when a cache holds it,
    // (false, nullptr) when only the source can supply it. A chunk read from a disk
    // cache enters the memory cache.
    std::pair<bool, ChunkPtr> cached_chunk(const Index& idx)
    {
        check_chunk_index(idx);
        if(channel_policy_->enabled.load(std::memory_order_acquire))
            return selected_span(idx,all_channels(),true);
        return full_span(idx,true);
    }

    // Whether fetching chunks may touch the network (a remote source that is not offline).
    bool remote() const noexcept { return http_ != nullptr; }
    const Index& chunk_grid() const noexcept { return grid_; }
    std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }

    const Stats& stats() const noexcept { return stats_; }
    std::size_t shard_index_bytes() const noexcept { return source_ ? source_->live_index_bytes() : 0; }
    std::size_t peak_shard_index_bytes() const noexcept { return source_ ? source_->peak_index_bytes() : 0; }
    // offline_fill: the chunk-grid indices read as fill because no layer held them,
    // sorted, each once.
    std::vector<Index> offline_misses() const
    {
        std::lock_guard lock(miss_mutex_);
        return {misses_.begin(), misses_.end()};
    }
    std::string last_write_error()
    {
        std::lock_guard lock(error_mutex_);
        return last_write_error_;
    }
    // A corrupt chunk (wrong size, undecodable) is skipped: a disk cache's copy is
    // ignored and the next layer or the source is read; the source's own reads as not
    // stored (fill). Each is counted in Stats::corrupt; this is the latest one's error.
    std::string last_corrupt_chunk()
    {
        std::lock_guard lock(error_mutex_);
        return last_corrupt_;
    }

private:
    // Advances idx through the box [c0, c1] in C order; false after the last index.
    static bool next_index(Index& idx, const Index& c0, const Index& c1)
    {
        for (std::size_t ax = idx.size(); ax-- > 0;) {
            if (++idx[ax] <= c1[ax])
                return true;
            idx[ax] = c0[ax];
        }
        return false;
    }

    static constexpr std::size_t kPointBatch = std::size_t{1} << 20;  // points per plan: bounds its memory
    static constexpr std::size_t kPlanGrain = std::size_t{1} << 14;   // points per planning segment, at least
    static constexpr std::size_t kMaxSampleDims = 16;
    // Tags of sample_linear's neighbour reads for points whose neighbours span chunks:
    // the flag, the planning segment, and the neighbour's slot within that segment.
    static constexpr std::uint64_t kSplit = std::uint64_t{1} << 63;
    static constexpr int kSegmentShift = 40;
    static constexpr std::uint64_t kSlotMask = (std::uint64_t{1} << kSegmentShift) - 1;

    struct Piece {
        std::size_t region = 0;
        Index src_lo, extent;
        std::uint8_t* dst = nullptr;
    };
    // Built in place, field by field: a temporary copied into a vector costs store-forwarding
    // stalls, and resizing a vector of these leaves them uninitialized.
    struct Point {
        std::int64_t src;   // byte offset in the chunk
        std::uint64_t tag;  // which output the element is for: the PointOp's business
        Point() {}
    };
    // Consecutive points [first, first + count) that one chunk answers alone (see plan_points).
    struct Run {
        std::uint64_t first, count;
        std::int64_t lo, hi;  // the lowest and highest byte offset in the chunk the points read from
    };
    // Points per run: shorter runs are planned as single points (recomputing a point costs
    // more than reading its planned offset); longer ones are cut, so runs can be shared out.
    static constexpr std::uint64_t kRunMin = 8, kRunMax = std::uint64_t{1} << 12;

    // Everything one chunk supplies: boxes (read_many) or single elements (point reads).
    struct Work {
        Index idx;
        std::vector<Piece> pieces;
        std::span<const Point> points;
        std::span<const Run> runs;

        bool has_points() const noexcept { return !points.empty() || !runs.empty(); }
    };
    // What a point read does with a chunk's points and runs once the chunk is resolved.
    struct PointOp {
        std::int64_t reach = 0;  // bytes each point reads from its offset on
        // `data` holds the chunk's bytes from byte offset `origin` on.
        std::function<void(const std::uint8_t* data, std::int64_t origin, const Work&)> read;
        // Multi-component policies can address separately cached channel planes
        // without assembling/copying them into a contiguous temporary chunk.
        std::function<void(const std::vector<ChunkPtr>&,const Work&)> read_channels;
        std::function<void(const Work&)> fill;  // the chunk is not stored
        // Set for reads from the caches alone: only the source could supply the chunk.
        std::function<void(const Work&)> miss;
        std::function<void(const Work&, std::set<std::size_t>&)> channels;
    };

    // Resolves every chunk in parallel, in the order given. Once `cancel` is set, no
    // further chunk is started and Cancelled is thrown; `resolved` (when given) then
    // marks the chunks resolved before it.
    void run(std::vector<Work>& work, const std::vector<Index>& out_strides, const PointOp* op,
             const BoxOutput* output = nullptr, bool stream = false, const std::atomic<bool>* cancel = nullptr,
             std::vector<std::uint8_t>* resolved = nullptr)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Resolve);
        diagnostics::Scope chunkBatch(diagnostics::ChunkBatch);
        const auto cancelled = [cancel] { return cancel && cancel->load(std::memory_order_acquire); };
        if (spec_.hint && (!cache_ || stream))
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                if (!cancelled())
                    hint(work[i]);
            });
        const bool cached_only = op && bool(op->miss);
        const bool channel_enabled = channel_policy_->enabled.load(std::memory_order_acquire);
        std::optional<ZarrStorage::ReadSession> session_storage;
        ZarrStorage::ReadSession* session = nullptr;
        if (!cached_only && (work.size() > 1 || (work.size() == 1 && channel_enabled)) &&
            source_ && source_->is_remote_sharded()) {
            session_storage.emplace();
            session = &*session_storage;
            init_read_session(*session);
        }

        // Resolve pre-existing cache entries in two phases before pinning any remote shard revision:
        // Phase 1 pins pre-existing memory/write-behind/mmap handles and disk FileStats against the
        // session's sequence/generation/timestamp snapshot; Phase 2 materializes only those pinned
        // pre-existing hits so concurrent publications during prepass cannot bypass verification.
        std::vector<std::uint8_t> pre_done;
        std::vector<std::size_t> remaining_idx;
        const bool run_prepass = session && (cache_ || writes_ || !spec_.layers.empty());
        if (run_prepass) {
            pre_done.assign(work.size(), 0);
            std::vector<PreexistingHit> pre_hits(work.size());
            const bool keep_fds = work.size() <= 64;
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                if (cancelled())
                    return;
                pre_hits[i] = snapshot_preexisting(work[i], op, *session, stream, keep_fds);
            });
            if (cancelled()) {
                if (resolved) *resolved = std::move(pre_done);
                throw Cancelled("read cancelled");
            }
            std::vector<std::size_t> pre_candidates;
            pre_candidates.reserve(work.size());
            for (std::size_t i = 0; i < work.size(); ++i)
                if (pre_hits[i].has_any())
                    pre_candidates.push_back(i);
            if (!pre_candidates.empty()) {
                pool_->parallel_for(pre_candidates.size(), [&](std::size_t p) {
                    if (cancelled())
                        return;
                    const std::size_t i = pre_candidates[p];
                    if (materialize_preexisting(work[i], pre_hits[i], *session, out_strides, op, output, stream))
                        pre_done[i] = 1;
                });
            }
            pre_hits.clear();
            if (cancelled() && std::find(pre_done.begin(), pre_done.end(), 0) != pre_done.end()) {
                if (resolved) *resolved = std::move(pre_done);
                throw Cancelled("read cancelled");
            }
            remaining_idx.reserve(work.size());
            for (std::size_t i = 0; i < work.size(); ++i)
                if (!pre_done[i])
                    remaining_idx.push_back(i);
            if (remaining_idx.empty()) {
                if (resolved) resolved->assign(work.size(), 1);
                return;
            }
        }

        const std::size_t active_count = run_prepass ? remaining_idx.size() : work.size();
        if (!cancel && !stream && !cached_only && active_count > 1 &&
            source_ && source_->can_batch() && chunk_bytes_ <= ZarrStorage::max_merged_bytes &&
            !spec_.caller_thread_only && !channel_policy_->enabled.load(std::memory_order_acquire)) {
            std::vector<const Work*> todo_ptrs;
            todo_ptrs.reserve(active_count);
            if (run_prepass) {
                for (std::size_t idx : remaining_idx)
                    todo_ptrs.push_back(&work[idx]);
            } else {
                for (const auto& item : work)
                    todo_ptrs.push_back(&item);
            }
            if (session && todo_ptrs.size() > ZarrStorage::max_batch_chunks) {
                std::unordered_map<std::string, std::vector<std::size_t>> grouped;
                for (const Work* item : todo_ptrs) {
                    auto [path, inner] = source_->locate_chunk(item->idx);
                    grouped[std::move(path)].push_back(inner);
                }
                for (auto& [path, positions] : grouped) {
                    if (positions.size() > 1)
                        session->planned_positions.emplace(path, std::move(positions));
                }
            }
            for (std::size_t pos = 0; pos < todo_ptrs.size();) {
                const auto n = std::min(todo_ptrs.size() - pos, ZarrStorage::max_batch_chunks);
                run_sharded(std::span<const Work* const>(todo_ptrs.data() + pos, n),
                            out_strides, op, output, session);
                pos += n;
            }
            return;
        }
        const bool during_session = session != nullptr;
        if (!cancel) {
            if (run_prepass) {
                pool_->parallel_for(remaining_idx.size(), [&](std::size_t j) {
                    resolve(work[remaining_idx[j]], out_strides, op, output, stream, session, during_session);
                });
            } else {
                pool_->parallel_for(work.size(), [&](std::size_t i) {
                    resolve(work[i], out_strides, op, output, stream, session, during_session);
                });
            }
            return;
        }
        std::vector<std::uint8_t> local;
        auto& done = resolved ? *resolved : local;
        if (run_prepass)
            done = std::move(pre_done);
        else
            done.assign(work.size(), 0);
        if (run_prepass) {
            pool_->parallel_for(remaining_idx.size(), [&](std::size_t j) {
                if (cancelled())
                    return;
                const std::size_t i = remaining_idx[j];
                resolve(work[i], out_strides, op, output, stream, session, during_session);
                done[i] = 1;
            });
        } else {
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                if (cancelled())
                    return;
                resolve(work[i], out_strides, op, output, stream, session, during_session);
                done[i] = 1;
            });
        }
        if (std::find(done.begin(), done.end(), 0) != done.end())
            throw Cancelled("read cancelled");
    }

    std::size_t plan_segments(std::size_t n) const
    {
        return std::clamp<std::size_t>(n / kPlanGrain, 1, 4 * (pool_->size() + 1));
    }

    // Point planning only divides nonnegative voxel indices. Common power-of-two
    // chunk sizes need a shift; arbitrary chunk shapes keep exact integer division.
    std::int64_t chunk_index(std::int64_t voxel, std::size_t axis) const
    {
        return chunk_shift_[axis] >= 0 ? voxel >> chunk_shift_[axis] : voxel / spec_.chunks[axis];
    }

    // Groups point reads by chunk. The n points are split into plan_segments(n) contiguous
    // ranges, each planned in order on one thread: locate(segment, p, scratch, emitter) reports
    // what point p reads (scratch: room for nd indices; index: nd indices inside the array):
    //  - emitter.point(index, tag): the point is answered from the chunk holding `index` alone,
    //    and the PointOp can recompute everything it needs from the point's number, `tag`;
    //  - emitter(index, tag): one element the point needs.
    // Consecutive points answered from one chunk become a Run, which stores no per-point data;
    // the other elements become Points (byte offset and tag). Returns one Work per chunk, in
    // chunk order, whose points and runs (in emission order) are stored in `points` and `runs`.
    template <std::size_t N = 0, class Locate>
    std::vector<Work> plan_points(std::size_t n, std::vector<Point>& points, std::vector<Run>& runs, Locate&& locate)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Planning);
        const std::size_t nd = N ? N : spec_.shape.size();
        const std::size_t segs = plan_segments(n);
        struct Entry {
            std::int64_t src;
            std::uint64_t tag;
            std::uint32_t id;
            Entry(std::int64_t src, std::uint64_t tag, std::uint32_t id) : src(src), tag(tag), id(id) {}
        };
        struct RunEntry {
            Run run;
            std::uint32_t id;
            RunEntry(const Run& run, std::uint32_t id) : run(run), id(id) {}
        };
        struct Segment {
            ChunkIds ids;
            std::vector<std::int64_t> linear;  // local id -> linear chunk index
            std::vector<std::size_t> next;     // local id -> element count; later its next slot in `points`
            std::vector<std::size_t> next_run; // local id -> run count; later its next slot in `runs`
            std::vector<Entry> entries;
            std::vector<RunEntry> run_entries;
        };
        struct Emit {
            const Array& a;
            Segment& g;
            std::int64_t last = -1;  // the last chunk looked up, and its local id
            std::uint32_t id = 0;
            Run run{0, 0, 0, 0};  // the open run, of chunk run_id with first element run_base
            std::uint32_t run_id = 0;
            Index run_base;
            std::int64_t run_src[kRunMin];  // the offsets of its first points

            // The local id of the chunk holding `c`; returns c's byte offset in it. base: the
            // chunk's first element, or null.
            std::int64_t find(const std::int64_t* c, std::uint32_t& cid, std::int64_t* base)
            {
                std::int64_t linear = 0, offset = 0;
                for (std::size_t i = 0; i < (N ? N : a.grid_.size()); ++i) {
                    const std::int64_t q = a.chunk_index(c[i], i);
                    const std::int64_t r = c[i] - q * a.spec_.chunks[i];
                    linear = linear * a.grid_[i] + q;
                    offset += r * a.chunk_strides_[i];
                    if (base)
                        base[i] = c[i] - r;
                }
                if (linear != last) {  // runs of points in one chunk skip the lookup
                    last = linear;
                    id = g.ids.find_or_insert(linear, static_cast<std::uint32_t>(g.linear.size()));
                    if (id == g.linear.size()) {
                        g.linear.push_back(linear);
                        g.next.push_back(0);
                        g.next_run.push_back(0);
                    }
                }
                cid = id;
                return offset;
            }
            void element(std::int64_t src, std::uint64_t tag, std::uint32_t cid)
            {
                ++g.next[cid];
                g.entries.emplace_back(src, tag, cid);
            }
            void operator()(const std::int64_t* c, std::uint64_t tag)
            {
                std::uint32_t cid;
                const std::int64_t src = find(c, cid, nullptr);
                element(src, tag, cid);
            }
            void point(const std::int64_t* c, std::uint64_t tag)
            {
                if (run.count && tag == run.first + run.count && run.count < kRunMax) {
                    bool inside = true;  // in the run's chunk: no division or lookup
                    std::int64_t src = 0;
                    for (std::size_t i = 0; i < (N ? N : run_base.size()); ++i) {
                        const std::int64_t d = c[i] - run_base[i];
                        inside &= d >= 0 && d < a.spec_.chunks[i];
                        src += d * a.chunk_strides_[i];
                    }
                    if (inside) {
                        if (run.count < kRunMin)
                            run_src[run.count] = src;
                        ++run.count;
                        run.lo = std::min(run.lo, src);
                        run.hi = std::max(run.hi, src);
                        return;
                    }
                }
                close();
                const std::int64_t src = find(c, run_id, run_base.data());
                run = Run{tag, 1, src, src};
                run_src[0] = src;
            }
            void close()
            {
                if (run.count < kRunMin) {
                    for (std::uint64_t j = 0; j < run.count; ++j)
                        element(run_src[j], run.first + j, run_id);
                } else {
                    ++g.next_run[run_id];
                    g.run_entries.emplace_back(run, run_id);
                }
                run.count = 0;
            }
        };
        std::vector<Segment> seg(segs);
        pool_->parallel_for(segs, [&](std::size_t s) {
            Segment& g = seg[s];
            const std::size_t p0 = n * s / segs, p1 = n * (s + 1) / segs;
            g.entries.reserve(p1 - p0);
            Index scratch(nd);
            Emit emitter{*this, g};
            emitter.run_base.resize(nd);
            for (std::size_t p = p0; p < p1; ++p)
                locate(s, p, scratch.data(), emitter);
            emitter.close();
        });
        // Chunks in order; within a chunk, each segment's elements after the earlier segments'.
        // Every segment's chunks get a dense id (in order of appearance), then their rank.
        ChunkIds all;
        std::vector<std::int64_t> seen;  // dense id -> linear chunk index
        std::vector<std::vector<std::uint32_t>> global(segs);
        for (std::size_t s = 0; s < segs; ++s) {
            const Segment& g = seg[s];
            global[s].resize(g.linear.size());
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                const auto fresh = static_cast<std::uint32_t>(seen.size());
                global[s][id] = all.find_or_insert(g.linear[id], fresh);
                if (global[s][id] == fresh)
                    seen.push_back(g.linear[id]);
            }
        }
        std::vector<std::uint32_t> order(seen.size()), rank(seen.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return seen[a] < seen[b]; });
        std::vector<std::int64_t> chunks(seen.size());
        for (std::size_t c = 0; c < order.size(); ++c) {
            chunks[c] = seen[order[c]];
            rank[order[c]] = static_cast<std::uint32_t>(c);
        }
        // Counting sort of the elements and of the runs by chunk.
        std::vector<std::size_t> start(chunks.size() + 1, 0), run_start(chunks.size() + 1, 0);
        for (std::size_t s = 0; s < segs; ++s) {
            const Segment& g = seg[s];
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                global[s][id] = rank[global[s][id]];
                start[global[s][id] + 1] += g.next[id];
                run_start[global[s][id] + 1] += g.next_run[id];
            }
        }
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            start[c + 1] += start[c];
            run_start[c + 1] += run_start[c];
        }
        std::vector<std::size_t> cursor(start.begin(), start.end() - 1);
        std::vector<std::size_t> run_cursor(run_start.begin(), run_start.end() - 1);
        for (std::size_t s = 0; s < segs; ++s) {
            Segment& g = seg[s];
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                const std::size_t count = g.next[id], run_count = g.next_run[id];
                g.next[id] = cursor[global[s][id]];
                cursor[global[s][id]] += count;
                g.next_run[id] = run_cursor[global[s][id]];
                run_cursor[global[s][id]] += run_count;
            }
        }
        points.resize(start.back());
        runs.resize(run_start.back());
        pool_->parallel_for(segs, [&](std::size_t s) {
            Segment& g = seg[s];
            for (const Entry& e : g.entries) {
                Point& pt = points[g.next[e.id]++];
                pt.src = e.src;
                pt.tag = e.tag;
            }
            for (const RunEntry& e : g.run_entries)
                runs[g.next_run[e.id]++] = e.run;
        });
        std::vector<Work> work(chunks.size());
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            Work& w = work[c];
            w.idx.resize(nd);
            std::int64_t linear = chunks[c];
            for (std::size_t i = nd; i-- > 0;) {
                w.idx[i] = linear % grid_[i];
                linear /= grid_[i];
            }
            w.points = std::span<const Point>(points.data() + start[c], start[c + 1] - start[c]);
            w.runs = std::span<const Run>(runs.data() + run_start[c], run_start[c + 1] - run_start[c]);
        }
        return work;
    }

    // Runs fn over `pts` in parts, in parallel when there are many (one chunk holding most
    // of a batch's points would otherwise leave the other threads idle).
    template <class Fn>
    void for_points(std::span<const Point> pts, Fn&& fn)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Interpolation);
        const std::size_t parts = pts.size() / kPlanGrain;
        if (parts < 2) {
            fn(pts);
            return;
        }
        pool_->parallel_for(parts, [&](std::size_t i) {
            const std::size_t a = pts.size() * i / parts, b = pts.size() * (i + 1) / parts;
            fn(pts.subspan(a, b - a));
        });
    }

    // for_points for runs: parts of about equal point counts, cut between runs.
    template <class Fn>
    void for_runs(std::span<const Run> runs, Fn&& fn)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Interpolation);
        std::uint64_t total = 0;
        for (const Run& r : runs)
            total += r.count;
        const std::uint64_t parts = total / kPlanGrain;
        if (parts < 2) {
            fn(runs);
            return;
        }
        std::vector<std::size_t> cut{0};
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i + 1 < runs.size(); ++i) {
            sum += runs[i].count;
            if (sum * parts >= total * cut.size())
                cut.push_back(i + 1);
        }
        cut.push_back(runs.size());
        pool_->parallel_for(cut.size() - 1, [&](std::size_t i) { fn(runs.subspan(cut[i], cut[i + 1] - cut[i])); });
    }

    // Byte offset of the element at `idx` in the chunk whose first element is `base`.
    template <std::size_t N = 0>
    std::int64_t offset_in(const std::int64_t* idx, const std::int64_t* base) const
    {
        std::int64_t src = 0;
        for (std::size_t i = 0; i < (N ? N : chunk_strides_.size()); ++i)
            src += (idx[i] - base[i]) * chunk_strides_[i];
        return src;
    }

    Index chunk_base(const Work& w) const
    {
        Index base(w.idx.size());
        for (std::size_t i = 0; i < base.size(); ++i)
            base[i] = w.idx[i] * spec_.chunks[i];
        return base;
    }

    template <std::size_t K>
    static void copy_points(const std::uint8_t* data, std::int64_t origin, std::span<const Point> pts,
                            std::uint8_t* out)
    {
        for (const Point& pt : pts)
            std::memcpy(out + pt.tag * K, data + (pt.src - origin), K);
    }

    // Reads one element per located point into out[tag] (see plan_points for `locate`, which
    // only emits elements here: planning a point costs less than recomputing it).
    template <std::size_t N, class Locate>
    void gather_points(std::size_t n, std::uint8_t* out, std::uint8_t* missing, Locate&& locate)
    {
        std::vector<Point> points;
        std::vector<Run> runs;
        auto work = plan_points<N>(n, points, runs, locate);
        const std::size_t isz = spec_.itemsize;
        PointOp op;
        op.reach = static_cast<std::int64_t>(isz);
        op.read = [&](const std::uint8_t* data, std::int64_t origin, const Work& w) {
            for_points(w.points, [&](std::span<const Point> part) {
                switch (isz) {
                case 1: return copy_points<1>(data, origin, part, out);
                case 2: return copy_points<2>(data, origin, part, out);
                case 4: return copy_points<4>(data, origin, part, out);
                case 8: return copy_points<8>(data, origin, part, out);
                default:
                    for (const Point& pt : part)
                        std::memcpy(out + pt.tag * isz, data + (pt.src - origin), isz);
                }
            });
        };
        op.fill = [&](const Work& w) {
            for (const Point& pt : w.points)
                std::memcpy(out + pt.tag * isz, spec_.fill.data(), isz);
        };
        if (missing)
            op.miss = [&](const Work& w) {
                for (const Point& pt : w.points)
                    missing[pt.tag] = 1;
                for (const Run& r : w.runs)
                    std::fill_n(missing + r.first, r.count, std::uint8_t{1});
            };
        run(work, {}, &op);
    }

    // Keep the common 3-D loop bounds visible to the compiler, sharing the same
    // planner and bounds/rounding rules with the arbitrary-rank path.
    template <std::size_t N, class Coordinates>
    void read_points_as(const Coordinates& coords, std::size_t n, std::uint8_t* out, std::uint8_t* missing = nullptr)
    {
        using Coord = typename Coordinates::value_type;
        const std::size_t nd = N ? N : ndim();
        if (missing)
            std::fill_n(missing, n, std::uint8_t{0});
        for (std::size_t b0 = 0; b0 < n; b0 += kPointBatch) {
            const std::size_t m = std::min(kPointBatch, n - b0);
            gather_points<N>(m, out, missing, [&](std::size_t, std::size_t p, std::int64_t* idx, auto& emitter) {
                Coord scratch[N ? N : kMaxSampleDims];
                const Coord* c = coords(b0 + p, scratch);
                const std::int64_t* at;
                if constexpr (std::is_floating_point_v<Coord>) {
                    for (std::size_t i = 0; i < nd; ++i) {
                        const auto base = coords.base(i);
                        if (!(c[i] > Coord(-1-base) && c[i] < Coord(spec_.shape[i]-base)+Coord(1))) {
                            idx[i] = -1;
                        } else if constexpr (std::is_same_v<Coord,float>) {
                            const float low = std::floor(c[i]), f = c[i]-low;
                            const auto integer = base+static_cast<std::int64_t>(low);
                            idx[i] = integer+nearest_rounds_up(f);
                        } else idx[i] = base+nearest_index(c[i]);
                    }
                    at = idx;
                } else {
                    at = c;
                }
                bool inside = true;
                for (std::size_t i = 0; i < nd; ++i)
                    inside &= at[i] >= 0 && at[i] < spec_.shape[i];
                if (inside)
                    emitter(at, b0 + p);
                else
                    std::memcpy(out + (b0 + p) * spec_.itemsize, spec_.fill.data(), spec_.itemsize);
            });
        }
    }

    // A point's grid cell: the corner below it, its fractional offsets, and the axes on
    // which it is off the grid.
    template <std::size_t N, class Real = double>
    using Cell = sampling::Cell<N ? N : kMaxSampleDims, Real>;

    template <std::size_t N, class Real, class Coordinates, class Coord>
    static void cell_of(const Coord* c, std::size_t nd, Cell<N,Real>& cell, const Coordinates& coords)
    {
        sampling::cellOf(c, N ? N : nd, cell, [&](std::size_t a) { return coords.base(a); });
    }

    // sample_linear with element loads `load`. A point whose neighbours all lie in one chunk
    // is interpolated from that chunk while it is resolved. The other ("split") points read
    // their neighbours into `raw` (neighbour j of a split point at slot first + j of its
    // planning segment) and are interpolated after.
    template <std::size_t N, class Load, class Coordinates, class Policy = sampling::LinearInterpolation>
    void sample_linear_as(const Coordinates& coords, std::size_t n, const ElementType& type, bool out64, void* out,
                          Load load, std::uint8_t* missing = nullptr, const Policy& policy = {})
    {
        using Coord = typename Coordinates::value_type;
        using Real = decltype(load(static_cast<const std::uint8_t*>(nullptr)));
        const std::size_t nd = N ? N : spec_.shape.size();
        const std::size_t isz = spec_.itemsize;
        const Real fill = static_cast<Real>(type.load(spec_.fill.data()));
        const auto store = [&](std::size_t p, auto v) {
            if constexpr(Policy::custom) policy.store(p,v);
            else if (out64)
                static_cast<double*>(out)[p] = v;
            else
                static_cast<float*>(out)[p] = static_cast<float>(v);
        };
        constexpr auto components=Policy::components;
        const auto offset=[&](std::size_t c,std::size_t a)->std::int64_t {
            if constexpr(Policy::custom)return policy.offset(c,a);
            else return 0;
        };
        std::array<std::int64_t,components> componentBytes{};
        for(std::size_t c=0;c<components;++c)
            for(std::size_t a=0;a<nd;++a)componentBytes[c]+=offset(c,a)*chunk_strides_[a];
        const auto cellAt=[&](const Coord* c,Cell<N,Real>& cell) {
            cell_of<N>(c,nd,cell,coords);
            if constexpr(Policy::custom)policy.prepare_cell(cell);
        };
        const auto interpolate=[&](const auto& cell,auto&& read,std::size_t p) {
            if constexpr(Policy::custom) {
                if constexpr(requires { policy.evaluate(cell,read,p); })return policy.evaluate(cell,read,p);
                else return policy.evaluate(cell,read);
            }
            else return sampling::interpolate(cell,[&](std::size_t corner){return read(corner,0);});
        };
        struct Split {
            std::size_t p;
            std::uint64_t first;
        };
        struct Splits {
            std::vector<Split> points;
            std::uint64_t slotCount = 0;
        };
        std::int64_t reach = static_cast<std::int64_t>(isz);  // the far corner of a cell, from its near one
        for (std::size_t i = 0; i < nd; ++i)
            reach += chunk_strides_[i];
        reach+=*std::max_element(componentBytes.begin(),componentBytes.end());
        std::vector<Splits> split;
        std::vector<std::uint64_t> base;  // segment -> its first slot in raw
        std::vector<std::uint8_t> raw;
        std::vector<std::uint8_t> raw_missing;  // cache-only reads: split neighbours only the source has
        std::vector<Point> points;
        std::vector<Run> runs;
        if (missing)
            std::fill_n(missing, n, std::uint8_t{0});
        // A point whose neighbours all lie in the chunk at `at`'s; `at` is the near corner.
        const auto value = [&](const Cell<N,Real>& cell, std::int64_t src,auto&& element,std::size_t p) {
            if constexpr(Policy::custom) {
                return interpolate(cell,[&](std::size_t corner,std::size_t c){
                    auto displacement=componentBytes[c];
                    for(std::size_t a=0;a<cell.k;++a)
                        if(corner>>a&1)displacement+=chunk_strides_[cell.axes[a]];
                    return load(element(src+displacement));
                },p);
            } else {
            const auto* at=element(src);
            if (nd == 3 && cell.k == 3)
                return sampling::trilinear(cell.frac, at, chunk_strides_.data(), load);
            return sampling::interpolate(cell, [&](std::size_t corner) {
                std::int64_t offset = 0;
                for (std::size_t a = 0; a < cell.k; ++a)
                    if (corner >> a & 1)
                        offset += chunk_strides_[cell.axes[a]];
                return load(at + offset);
            });
            }
        };
        for (std::size_t b0 = 0; b0 < n; b0 += kPointBatch) {
            const std::size_t m = std::min(kPointBatch, n - b0);
            split.assign(plan_segments(m), Splits{});
            auto work = plan_points<N>(m, points, runs, [&](std::size_t s, std::size_t p, std::int64_t* idx, auto& emitter) {
                Coord scratch[N ? N : kMaxSampleDims];
                const Coord* c = coords(b0 + p, scratch);
                bool finite = true, outside = false;
                for (std::size_t i = 0; i < nd; ++i) {
                    finite &= std::isfinite(c[i]);
                    outside |= !(c[i] > Coord(-1-coords.base(i)) && c[i] < Coord(spec_.shape[i]-coords.base(i)));
                    if constexpr(Policy::custom && Policy::clamp_boundary)
                        outside |= !(c[i]>=Coord(-coords.base(i)) && c[i]<=Coord(spec_.shape[i]-1-coords.base(i)));
                }
                if (!finite || outside) {  // no neighbour inside the array
                    if constexpr(Policy::custom)policy.outside(b0+p);
                    else store(b0 + p, finite ? fill : std::numeric_limits<Real>::quiet_NaN());
                    return;
                }
                Cell<N,Real> cell;
                cellAt(c,cell);
                bool whole = true;  // every neighbour inside the array and in the near corner's chunk
                for (std::size_t i = 0; i < nd; ++i)
                    whole &= cell.lo[i] >= 0;
                for (std::size_t a = 0; a < cell.k; ++a) {
                    const std::size_t i = cell.axes[a];
                    const auto rem = chunk_shift_[i] >= 0
                                         ? cell.lo[i] & (spec_.chunks[i] - 1)
                                         : cell.lo[i] % spec_.chunks[i];
                    whole &= cell.lo[i] + 1 < spec_.shape[i] && rem + 1 < spec_.chunks[i];
                }
                if constexpr(Policy::custom)for(std::size_t c=0;c<components;++c)for(std::size_t a=0;a<nd;++a) {
                    const auto index=cell.lo[a]+offset(c,a);
                    bool interpolated=false;
                    for(std::size_t k=0;k<cell.k;++k)interpolated|=cell.axes[k]==a;
                    const auto last=index+std::int64_t(interpolated);
                    whole &= index>=0 && last<spec_.shape[a] &&
                        chunk_index(index,a)==chunk_index(cell.lo[a],a) && chunk_index(last,a)==chunk_index(cell.lo[a],a);
                }
                if (whole) {
                    emitter.point(cell.lo, b0 + p);
                    return;
                }
                Splits& sp = split[s];
                const std::uint64_t first = sp.slotCount;
                const std::size_t count = std::size_t{1} << cell.k;
                sp.points.push_back(Split{b0 + p, first});
                sp.slotCount += count*components;
                for (std::size_t corner = 0; corner < count; ++corner) {
                  for(std::size_t c=0;c<components;++c) {
                    bool inside = true;
                    for (std::size_t i = 0; i < nd; ++i)
                        idx[i] = cell.lo[i];
                    for (std::size_t a = 0; a < cell.k; ++a)
                        idx[cell.axes[a]] += corner >> a & 1;
                    for(std::size_t a=0;a<nd;++a) {
                        idx[a]+=offset(c,a);
                        if constexpr(Policy::custom && Policy::clamp_boundary)
                            idx[a]=std::clamp(idx[a],std::int64_t(0),spec_.shape[a]-1);
                    }
                    for (std::size_t i = 0; i < nd; ++i)
                        inside &= idx[i] >= 0 && idx[i] < spec_.shape[i];
                    if (inside)  // outside neighbours keep raw's fill
                        emitter(idx, kSplit | std::uint64_t{s} << kSegmentShift | (first + corner*components+c));
                  }
                }
            });
            base.assign(split.size(), 0);
            std::uint64_t slotCount = 0;
            for (std::size_t s = 0; s < split.size(); ++s) {
                base[s] = slotCount;
                slotCount += split[s].slotCount;
            }
            raw.resize(slotCount * isz);
            fill_elements(raw.data(), slotCount, spec_.fill);
            PointOp op;
            op.reach = reach;
            if (channel_policy_->enabled.load(std::memory_order_acquire))
                op.channels = [&](const Work& w, std::set<std::size_t>& selected) {
                const auto add = [&](std::uint64_t p) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    cellAt(coords(p,coordinate),cell);
                    const auto c = std::size_t(cell.lo[0] % spec_.chunks[0]);
                    for(std::size_t component=0;component<components;++component)
                        selected.insert(c+std::size_t(offset(component,0)));
                    for (std::size_t a=0; a<cell.k; ++a)
                        if (cell.axes[a] == 0)
                            for(std::size_t component=0;component<components;++component)
                                selected.insert(c+std::size_t(offset(component,0))+1);
                };
                for (const auto& p : w.points)
                    if (p.tag & kSplit) selected.insert(std::size_t(p.src)/std::size_t(chunk_strides_[0]));
                    else add(p.tag);
                for (const auto& r : w.runs)
                    for (auto p=r.first; p<r.first+r.count; ++p) add(p);
            };
            const auto readWork = [&](const Work& w,auto&& element) {
                for_points(w.points, [&](std::span<const Point> part) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    for (std::size_t j = 0; j < part.size(); ++j) {
#if defined(__GNUC__) || defined(__clang__)
                        // Chunk grouping makes the voxel reads local, but random
                        // points still gather coordinates and four voxel rows.
                        if constexpr (N == 3 && !Policy::custom) {
                            if (j + 8 < part.size()) {
                                const Point& next = part[j + 8];
                                if (!(next.tag & kSplit)) {
                                    coords.prefetch(next.tag);
                                    const auto* at = element(next.src);
                                    __builtin_prefetch(at);
                                    if (next.src + reach <= static_cast<std::int64_t>(chunk_bytes_)) {
                                        __builtin_prefetch(at + chunk_strides_[0]);
                                        __builtin_prefetch(at + chunk_strides_[1]);
                                        __builtin_prefetch(at + chunk_strides_[0] + chunk_strides_[1]);
                                    }
                                }
                            }
                        }
#endif
                        const Point& pt = part[j];
                        if (pt.tag & kSplit) {
                            const std::uint64_t slot = base[(pt.tag & ~kSplit) >> kSegmentShift] + (pt.tag & kSlotMask);
                            std::memcpy(raw.data() + slot * isz, element(pt.src), isz);
                            continue;
                        }
                        cellAt(coords(pt.tag, coordinate),cell);
                        store(pt.tag, value(cell,pt.src,element,pt.tag));
                    }
                });
                if (w.runs.empty())
                    return;
                const Index chunk = chunk_base(w);
                for_runs(w.runs, [&](std::span<const Run> part) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    for (const Run& r : part)
                        for (std::uint64_t p = r.first; p < r.first + r.count; ++p) {
                            cellAt(coords(p, coordinate),cell);
                            store(p, value(cell,offset_in<N>(cell.lo, chunk.data()),element,p));
                        }
                });
            };
            op.read=[&](const std::uint8_t* data,std::int64_t origin,const Work& w) {
                readWork(w,[&](std::int64_t src){return data+(src-origin);});
            };
            if constexpr(Policy::custom)op.read_channels=[&](const auto& planes,const Work& w) {
                const auto plane=std::size_t(chunk_strides_[0]);
                readWork(w,[&](std::int64_t src)->const std::uint8_t* {
                    const auto channel=std::size_t(src)/plane;
                    return planes[channel]?planes[channel]->data()+std::size_t(src)%plane:spec_.fill.data();
                });
            };
            op.fill = [&](const Work& w) {
                Cell<N,Real> cell;
                Coord coordinate[N ? N : kMaxSampleDims];
                for (const Point& pt : w.points) {
                    if (pt.tag & kSplit)
                        continue;  // its raw slot holds fill already
                    cellAt(coords(pt.tag, coordinate),cell);
                    store(pt.tag, interpolate(cell, [&](std::size_t,std::size_t) { return fill; },pt.tag));
                }
                for (const Run& r : w.runs)
                    for (std::uint64_t p = r.first; p < r.first + r.count; ++p) {
                        cellAt(coords(p, coordinate),cell);
                        store(p, interpolate(cell, [&](std::size_t,std::size_t) { return fill; },p));
                    }
            };
            if (missing) {
                raw_missing.assign(slotCount, 0);
                op.miss = [&](const Work& w) {
                    for (const Point& pt : w.points) {
                        if (pt.tag & kSplit)
                            raw_missing[base[(pt.tag & ~kSplit) >> kSegmentShift] + (pt.tag & kSlotMask)] = 1;
                        else
                            missing[pt.tag] = 1;
                    }
                    for (const Run& r : w.runs)
                        std::fill_n(missing + r.first, r.count, std::uint8_t{1});
                };
            }
            run(work, {}, &op);
            diagnostics::SchedulerStageScope splitStage(diagnostics::SchedulerStage::Interpolation);
            pool_->parallel_for(split.size(), [&](std::size_t s) {
                Cell<N,Real> cell;
                Coord coordinate[N ? N : kMaxSampleDims];
                for (const Split& sp : split[s].points) {
                    if (missing) {
                        cellAt(coords(sp.p, coordinate),cell);
                        const auto* flags = raw_missing.data() + base[s] + sp.first;
                        if (std::any_of(flags, flags + (std::size_t{1} << cell.k)*components, [](std::uint8_t f) { return f; })) {
                            missing[sp.p] = 1;
                            continue;
                        }
                    }
                    const std::uint8_t* at = raw.data() + (base[s] + sp.first) * isz;
                    cellAt(coords(sp.p, coordinate),cell);
                    store(sp.p, interpolate(cell, [&](std::size_t corner,std::size_t c) { return load(at + (corner*components+c) * isz); },sp.p));
                }
            });
        }
    }

    enum class Found { Copied, Missing, NotCached };

    std::vector<std::size_t> all_channels() const
    {
        std::vector<std::size_t> out(std::size_t(spec_.chunks[0]));
        std::iota(out.begin(), out.end(), 0);
        return out;
    }

    enum class CacheVerdict { Use, Bypass };

    struct CacheHit {
        bool found = false;
        bool preexisting = false;
        bool from_memory = false;
        bool from_pending = false;
        ChunkPtr chunk;
        ProvenancePtr provenance;
        std::uint64_t cache_seq = 0;
        std::uint64_t wb_gen = 0;
        DiskSourceInfo disk_source{};
    };

    std::optional<std::filesystem::path> find_layer_sqlite_db(const LayerSpec& l) const
    {
        if (l.kind == "array" || l.root.empty())
            return std::nullopt;
        if (spec_.disk_cache && spec_.disk_cache->contains_path(l.root))
            return spec_.disk_cache->db_path();
        std::error_code ec;
        std::filesystem::path cur = std::filesystem::weakly_canonical(utf8Path(l.root), ec);
        if (ec)
            cur = utf8Path(l.root);
        for (int depth = 0; depth < 12 && !cur.empty(); ++depth) {
            const auto candidate = cur / ".vc_reader_cache.sqlite3";
            if (std::filesystem::is_regular_file(candidate, ec) && !ec)
                return candidate;
            const auto parent = cur.parent_path();
            if (parent == cur)
                break;
            cur = parent;
        }
        return std::nullopt;
    }

    void init_read_session(ZarrStorage::ReadSession& session) const
    {
        auto reg_snap = DiskProvenanceRegistry::instance().snapshot_for_read();
        session.disk_start_seq = reg_snap.disk_start_seq;
        session.disk_visibility.disk_start_seq = reg_snap.disk_start_seq;
        session.disk_visibility.preexisting_inflight.clear();
        for (const auto& [target_path, id] : reg_snap.active_inflight) {
            platform::FileStat cur{};
            if (platform::stat_path(utf8Path(target_path), cur) == 0 &&
                cur.regular && cur.device == id.device && cur.inode == id.inode) {
                session.disk_visibility.preexisting_inflight.push_back(cur);
            }
        }
        session.disk_visibility.layers.clear();
        if (!spec_.layers.empty()) {
            session.disk_visibility.layers.reserve(spec_.layers.size());
            for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
                const auto& l = spec_.layers[li];
                if (l.kind == "array" || l.root.empty())
                    continue;
                std::shared_ptr<SqlitePubReader> reader;
                {
                    std::lock_guard lock(pub_readers_mutex_);
                    if (li < layer_pub_readers_.size()) {
                        if (!layer_pub_readers_[li]) {
                            if (auto dbp = find_layer_sqlite_db(l))
                                layer_pub_readers_[li] = std::make_shared<SqlitePubReader>(std::move(*dbp));
                        }
                        reader = layer_pub_readers_[li];
                    }
                }
                if (reader) {
                    const auto st = reader->read_state();
                    if (st.valid && st.epoch_id != 0) {
                        DiskLayerSnapshot ls;
                        ls.layer_root = l.root;
                        ls.has_sqlite = true;
                        ls.sqlite_epoch_id = st.epoch_id;
                        ls.sqlite_start_seq = st.seq;
                        ls.check_sqlite = [reader](const platform::FileStat& fst,
                                                   std::uint64_t epoch, std::uint64_t start_seq,
                                                   bool force_lookup,
                                                   bool& out_evicted, bool& out_unchanged) {
                            return reader->check_published_after(
                                fst, epoch, start_seq, force_lookup, out_evicted, out_unchanged);
                        };
                        session.disk_visibility.layers.push_back(std::move(ls));
                    }
                }
            }
        }
        session.start_realtime_ns = current_realtime_ns();
        session.disk_visibility.start_realtime_ns = session.start_realtime_ns;
        session.map_start_seq = maps_.current_seq();
        session.wb_start_gen = writes_ ? writes_->current_generation() : 0;
        session.mem_start_seq = cache_ ? cache_->current_seq() : 0;
    }

    static ProvenancePtr make_provenance(const ZarrStorage::ShardRevision* rev)
    {
        if (!rev || !rev->valid)
            return {};
        auto p = std::make_shared<ChunkProvenance>();
        p->valid = true;
        p->exists = rev->exists;
        p->shard_path = rev->path;
        p->etag = rev->etag;
        p->modified = rev->modified;
        p->total = rev->total;
        p->index_hash = rev->index_hash;
        return p;
    }

    std::string shard_path_for(const Index& idx) const
    {
        return source_ && source_->is_remote_sharded() ? source_->locate_chunk(idx).first : std::string{};
    }

    static CacheVerdict verify_during_session_provenance(const ProvenancePtr& prov,
                                                         ZarrStorage::ReadSession* session)
    {
        if (!session)
            return CacheVerdict::Use;
        if (!prov || !prov->valid)
            return CacheVerdict::Bypass;
        session->verify_or_bind_committed(
            prov->shard_path, prov->exists, prov->etag, prov->modified, prov->total, prov->index_hash);
        return CacheVerdict::Use;
    }

    static void verify_session_load(const ChunkLoad& loaded, ZarrStorage::ReadSession* session)
    {
        if (session && loaded.provenance && loaded.provenance->valid)
            session->verify_or_bind_committed(
                loaded.provenance->shard_path, loaded.provenance->exists,
                loaded.provenance->etag, loaded.provenance->modified,
                loaded.provenance->total, loaded.provenance->index_hash);
    }

    std::shared_ptr<const ChunkLoad> chunk_result(bool available, ChunkPtr whole = nullptr,
                                                  ProvenancePtr prov = {},
                                                  bool from_unprovenanced = false,
                                                  std::uint64_t cache_seq = 0,
                                                  std::uint64_t wb_gen = 0,
                                                  const void* wb_source = nullptr,
                                                  DiskSourceInfo disk_source = {})
    {
        auto result = std::make_shared<ChunkLoad>();
        result->available = available;
        result->complete = true;
        result->whole = std::move(whole);
        result->cache = cache_;
        result->cache_seq = cache_seq;
        result->wb_gen = wb_gen;
        result->wb_source = wb_source;
        result->disk_source = std::move(disk_source);
        result->provenance = std::move(prov);
        result->from_unprovenanced_cache = from_unprovenanced;
        return result;
    }

    // Called only by the producer for this exact physical/cache-quality key.
    std::shared_ptr<const ChunkLoad> selected_now(const Index& idx,const std::string& k,
        const std::string& ck,std::size_t plane,const std::vector<std::size_t>& missing,bool cached_only,
        ZarrStorage::ReadSession* session = nullptr, bool during_session = false,
        bool skip_unprovenanced = false)
    {
        const bool preexisting_only = cached_only && session != nullptr && !during_session;
        std::vector<std::size_t> relevant;
        {
            std::lock_guard lock(channel_policy_->mutex);
            const auto base = idx[0]*spec_.chunks[0];
            for (auto c : channel_policy_->relevant)
                if (c >= base && c < base+spec_.chunks[0]) relevant.push_back(std::size_t(c-base));
        }
        std::optional<ChannelDecodeResult> decoded;
        ProvenancePtr prov;
        bool from_unprovenanced = false;
        std::uint64_t src_cache_seq = 0;
        std::uint64_t src_wb_gen = 0;
        const void* src_wb = nullptr;
        DiskSourceInfo src_disk{};
        const std::string shard_path = shard_path_for(idx);
        const auto split = [&](const ChunkPtr& whole) {
            ChannelDecodeResult out;
            auto keep = missing;
            keep.insert(keep.end(), relevant.begin(), relevant.end());
            std::sort(keep.begin(), keep.end());
            keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
            for (auto c : keep) out.channels.push_back({c, whole ?
                std::make_shared<const Chunk>(whole->begin()+c*plane, whole->begin()+(c+1)*plane) : nullptr});
            return out;
        };
        // A caller may enable channel caching after a full chunk was cached.
        if (cache_) {
            auto whole = cache_->get_entry(ck);
            if (whole.found) {
                const bool pre = session && whole.seq <= session->mem_start_seq;
                if (!preexisting_only || pre) {
                    const bool has_prov = whole.provenance && whole.provenance->valid;
                    const bool usable = (!session || pre) || has_prov;
                    if ((!skip_unprovenanced || has_prov) && (!during_session || usable)) {
                        decoded = split(whole.chunk);
                        prov = whole.provenance;
                        src_cache_seq = whole.seq;
                        from_unprovenanced = !has_prov && !shard_path.empty();
                        if (shard_path.empty() || has_prov)
                            cache_->erase(ck);
                        ++stats_.memory_hits;
                    }
                }
            }
        }
        if (!decoded && writes_) {
            auto pending = writes_->pending_entry(k);
            if (pending.found) {
                const bool pre = session && pending.generation <= session->wb_start_gen;
                if (preexisting_only && !pre)
                    return chunk_result(false);
                const bool has_prov = pending.provenance && pending.provenance->valid;
                const bool usable = (!session || pre) || has_prov;
                if ((!skip_unprovenanced || has_prov) && (!during_session || usable)) {
                    decoded = split(pending.chunk);
                    prov = pending.provenance;
                    src_wb_gen = pending.generation;
                    src_wb = writes_.get();
                    from_unprovenanced = !has_prov && !shard_path.empty();
                    ++stats_.pending_hits;
                }
            }
        }
        bool skipped_store = false;
        for (std::size_t li = 0; !decoded && li < spec_.layers.size(); ++li) {
            const auto& layer = spec_.layers[li];
            if (cached_only && layer.kind == "array") { skipped_store = true; continue; }
            const auto path = layer.root+"/"+k;
            File file = [&]{diagnostics::Scope io(diagnostics::Io);return File::open_read(path);}();
            if (!file) {
                if (layer.kind == "array") {
                    src_disk = DiskSourceInfo{true, true, true, layer.root, shard_path, k, {}};
                    decoded = split(nullptr);
                    continue;
                }
                const auto mp = marker_path(layer, k);
                if (!mp.empty()) {
                    File mf = File::open_read(mp);
                    if (mf) {
                        platform::FileStat mst;
                        if (platform::fstat(mf.fd(), mst) != 0)
                            throw std::system_error(errno, std::generic_category(), "stat " + mp);
                        if (!mst.regular)
                            continue;
                        if (preexisting_only &&
                            disk_entry_published_after(layer.root, mst, shard_path, k, true,
                                                       session->disk_visibility))
                            return chunk_result(false);
                        auto disk_prov = !shard_path.empty()
                            ? lookup_disk_provenance(layer.root, mst, shard_path, k, true, nullptr)
                            : ProvenancePtr{};
                        if (during_session && session && (!disk_prov || !disk_prov->valid))
                            continue;
                        if (skip_unprovenanced && (!disk_prov || !disk_prov->valid))
                            continue;
                        prov = std::move(disk_prov);
                        from_unprovenanced = (!prov || !prov->valid) && !shard_path.empty();
                        src_disk = DiskSourceInfo{true, false, true, layer.root, shard_path, k, mst};
                        decoded = split(nullptr);
                    }
                }
                continue;
            }
            try {
                platform::FileStat st;
                const auto statResult=[&]{diagnostics::SourceElapsed elapsed(diagnostics::SchedulerMetric::FileStat);
                    return platform::fstat(file.fd(),st);}();
                if (statResult)
                    throw std::system_error(errno,std::generic_category(),"stat "+path);
                if (!st.regular)
                    continue;
                if (preexisting_only && layer.kind != "array" &&
                    disk_entry_published_after(layer.root, st, shard_path, k, false,
                                               session->disk_visibility))
                    return chunk_result(false);
                const bool require_verified_disk = !shard_path.empty() && ((during_session && session) || skip_unprovenanced);
                ProvenancePtr disk_prov;
                if (require_verified_disk) {
                    auto raw = read_whole(file.fd(), path);
                    const auto digest = hash_bytes_128(raw.data(), raw.size());
                    disk_prov = lookup_disk_provenance(layer.root, st, shard_path, k, false, &digest);
                    if (!disk_prov || !disk_prov->valid)
                        continue;
                    if (codecs_[li] == Codec::Delta3d && !layer.allow_lossy) {
                        auto whole = decode_layer_bytes(li, std::move(raw), path);
                        if (whole) decoded = split(*whole);
                    } else {
                        decoded = decode_channels(codecs_[li], chunk_bytes_, plane, missing, relevant,
                            raw.size(), [&](auto off, auto size, auto* dst) {
                                if (off > raw.size() || size > raw.size() - off)
                                    throw std::runtime_error(path + ": truncated chunk");
                                std::memcpy(dst, raw.data() + off, size);
                            });
                    }
                } else {
                    if (codecs_[li] == Codec::Delta3d && !layer.allow_lossy) {
                        // Preserve the existing lossless-cache eligibility check on the same open fd.
                        auto whole = decode_layer_fd(li, file.fd(), path);
                        if (whole) decoded = split(*whole);
                    } else decoded = decode_channels(codecs_[li],chunk_bytes_,plane,missing,relevant,
                        std::size_t(st.size),[&](auto off, auto size, auto* dst) {
                            pread_exact(file.fd(),dst,size,std::int64_t(off),path);
                        });
                }
                if (decoded) {
                    prov = std::move(disk_prov);
                    from_unprovenanced = (!prov || !prov->valid) && !shard_path.empty() && layer.kind != "array";
                    src_disk = DiskSourceInfo{true, layer.kind == "array", false, layer.root, shard_path, k, st};
                    ++stats_.disk_hits;
                }
            } catch (const std::system_error&) {
                throw;
            } catch (const std::exception& error) {
                corrupt(path,error);
                if (layer.kind == "array") {
                    src_disk = DiskSourceInfo{true, true, true, layer.root, shard_path, k, {}};
                    decoded = split(nullptr);
                }
            }
        }
        if (!decoded && cached_only && (skipped_store || http_ || source_ || spec_.compute || spec_.offline))
            return chunk_result(false);
        if (!decoded && spec_.offline) {
            if (!spec_.offline_fill) throw CacheMiss("chunk "+k+" of "+spec_.identity+" is not cached (offline)");
            offline_miss(idx);
            decoded = split(nullptr);
        }
        ZarrStorage::ShardRevision rev;
        if (!decoded) {
            if (spec_.compute) decoded = split(compute_now(idx,k));
            else if (source_ || http_) {
                // Whole-source requests retain the ordinary persistent cache
                // behavior. Partial requests must never publish an incomplete
                // compressed chunk under a full-chunk disk-cache key.
                const bool random_access = remote_codec_ == Codec::Raw || remote_codec_ == Codec::Blosc;
                if (!random_access || missing.size() == std::size_t(spec_.chunks[0])) {
                    decoded = split(fetch_now(k, &rev, session));
                    prov = make_provenance(&rev);
                    from_unprovenanced = false;
                } else try {
                    if (source_) decoded = source_->read_channels(k,remote_codec_,chunk_bytes_,plane,missing,relevant,session,&rev);
                    else {
                        ZarrStorage remote(spec_.remote_url,"",spec_.separator,{},true,false,chunk_bytes_,
                                           http_.get(),stats_.remote_fetches,stats_.remote_bytes);
                        decoded = remote.read_channels(k,remote_codec_,chunk_bytes_,plane,missing,relevant,session,&rev);
                    }
                    prov = make_provenance(&rev);
                    from_unprovenanced = false;
                    if (!decoded) {
                        ++stats_.remote_missing;
                        queue_write(k,nullptr,64,[this,k,prov] { store_missing(k, prov); }, prov);
                    }
                    else if (!http_) ++stats_.disk_hits;
                } catch (const ChannelDecodeError& error) {
                    corrupt((source_ ? spec_.source_root : spec_.remote_url)+"/"+k,error);
                    decoded = split(nullptr);
                    prov = make_provenance(&rev);
                    from_unprovenanced = false;
                }
            }
            if (!decoded) decoded = split(nullptr);
        }
        for (auto& c : decoded->channels) {
            if (cache_ && (c.bytes || !spec_.offline)) cache_->put(ck+"|channel="+std::to_string(c.index),c.bytes,prov);
        }
        stats_.channel_read_bytes += decoded->bytesRead;
        stats_.channel_decoded_bytes += decoded->bytesDecoded;

        auto result=std::make_shared<ChunkLoad>();result->cache=cache_;
        result->cache_seq=src_cache_seq;
        result->wb_gen=src_wb_gen;
        result->wb_source=src_wb;
        result->disk_source=std::move(src_disk);
        result->channels=std::move(decoded->channels);
        result->provenance=std::move(prov);
        result->from_unprovenanced_cache=from_unprovenanced;
        return result;
    }
    // The result spans first..last requested channel. Gaps are not read/decoded
    // and are never addressed by the work that requested this span. A single
    // channel returns its cache buffer directly, with no assembly/copy.
    std::pair<bool, ChunkPtr> selected_span(const Index& idx,
        const std::vector<std::size_t>& requested, bool cached_only,
        std::vector<ChunkPtr>* planes = nullptr,const std::shared_ptr<const ChunkLoad>& seed = {},
        ZarrStorage::ReadSession* session = nullptr, bool during_session = false)
    {
        const auto plane=std::size_t(chunk_strides_[0]);
        const auto k=key(idx),ck=spec_.identity+"|"+k;
        const auto shard_path = shard_path_for(idx);
        const auto channel_key=[&](auto c){return ck+"|channel="+std::to_string(c);};
        const bool preexisting_only = cached_only && session != nullptr && !during_session;
        std::vector<ChunkPtr> channels(std::size_t(spec_.chunks[0]));
        std::vector<bool> resolved_ch(channels.size(), false);
        std::vector<std::size_t> missing;
        missing.reserve(requested.size());
        for(auto c:requested) {
            if(resolved_ch[c])continue;
            if (cache_) {
                auto entry = cache_->get_entry(channel_key(c));
                if (entry.found) {
                    if (preexisting_only && entry.seq > session->mem_start_seq) {
                        missing.push_back(c);
                        continue;
                    }
                    if (during_session && session && entry.seq > session->mem_start_seq) {
                        if (verify_during_session_provenance(entry.provenance, session) == CacheVerdict::Bypass) {
                            missing.push_back(c);
                            continue;
                        }
                    }
                    channels[c] = std::move(entry.chunk);
                    resolved_ch[c] = true;
                    continue;
                }
            }
            missing.push_back(c);
        }
        if(missing.empty())++stats_.memory_hits;

        const auto consume_loaded = [&](const ChunkLoad& load, std::vector<std::size_t>& unverified_refetch) {
            if (load.complete) {
                const bool pre = session && load.preexisting_for(
                    session->mem_start_seq, session->wb_start_gen,
                    session->disk_visibility,
                    cache_.get(), writes_.get());
                if (preexisting_only && !pre) {
                    unverified_refetch = missing;
                    return;
                }
                if (during_session && session && !pre) {
                    if (load.from_unprovenanced_cache || !load.provenance || !load.provenance->valid) {
                        unverified_refetch = missing;
                        return;
                    }
                    verify_during_session_provenance(load.provenance, session);
                }
                for (auto c : missing) {
                    channels[c] = load.whole ? std::make_shared<const Chunk>(
                        load.whole->begin() + c * plane, load.whole->begin() + (c + 1) * plane) : nullptr;
                    resolved_ch[c] = true;
                    if (cache_ && (channels[c] || !spec_.offline))
                        cache_->put(channel_key(c), channels[c], load.provenance);
                }
                if (cache_ && (shard_path.empty() || (load.provenance && load.provenance->valid)))
                    cache_->erase(ck);
                missing.clear();
                return;
            }
            const auto meta_of = [&](std::size_t j) -> ChannelProvenance {
                if (j < load.channel_provenance.size())
                    return load.channel_provenance[j];
                return {load.provenance, load.cache_seq, load.wb_gen, load.wb_source,
                        load.from_unprovenanced_cache, load.disk_source};
            };
            std::vector<std::size_t> accepted;
            accepted.reserve(load.channels.size());
            for (std::size_t j = 0; j < load.channels.size(); ++j) {
                const auto& c = load.channels[j];
                if (c.index >= resolved_ch.size() || resolved_ch[c.index])
                    continue;
                if (std::find(missing.begin(), missing.end(), c.index) == missing.end())
                    continue;
                const auto meta = meta_of(j);
                const bool pre = session && meta.preexisting_for(
                    session->mem_start_seq, session->wb_start_gen,
                    session->disk_visibility,
                    load.cache.get(), cache_.get(), writes_.get());
                if (preexisting_only && !pre) {
                    unverified_refetch.push_back(c.index);
                    continue;
                }
                if (during_session && session && !pre) {
                    if (meta.from_unprovenanced_cache || !meta.provenance || !meta.provenance->valid) {
                        unverified_refetch.push_back(c.index);
                        continue;
                    }
                    verify_during_session_provenance(meta.provenance, session);
                }
                accepted.push_back(j);
            }
            if (preexisting_only && !unverified_refetch.empty())
                return;
            for (std::size_t j : accepted) {
                const auto& c = load.channels[j];
                const auto meta = meta_of(j);
                channels[c.index] = c.bytes;
                resolved_ch[c.index] = true;
                if (cache_ && cache_.get() != load.cache.get() && (c.bytes || !spec_.offline))
                    cache_->put(channel_key(c.index), c.bytes, meta.provenance);
            }
            if (cache_ && cache_.get() != load.cache.get() && load.channel_provenance.empty() &&
                (!during_session || !session || !accepted.empty())) {
                for (std::size_t j = 0; j < load.channels.size(); ++j) {
                    const auto& c = load.channels[j];
                    if (c.index < resolved_ch.size() && !resolved_ch[c.index] && (c.bytes || !spec_.offline))
                        cache_->put(channel_key(c.index), c.bytes, load.provenance);
                }
            }
            std::erase_if(missing, [&](auto c) { return resolved_ch[c]; });
        };

        if (!missing.empty() && seed && seed->available) {
            std::vector<std::size_t> refetch;
            consume_loaded(*seed, refetch);
            if (!refetch.empty()) {
                if (cached_only) return {false, nullptr};
                auto verified = selected_now(idx, k, ck, plane, refetch, false, session, true, /*skip_unprovenanced=*/true);
                std::vector<std::size_t> unused;
                consume_loaded(*verified, unused);
            }
        }

        while(!missing.empty()) {
            const auto produce=[&]()->std::shared_ptr<const ChunkLoad> {
                std::vector<DecodedChannel> cached_channels;
                std::vector<ChannelProvenance> cached_meta;
                std::vector<std::size_t> still_missing;
                if(cache_) {
                    still_missing.reserve(missing.size());
                    for(auto c:missing) {
                        auto entry=cache_->get_entry(channel_key(c));
                        if(!entry.found) {
                            still_missing.push_back(c);
                            continue;
                        }
                        const bool pre_for_owner = session && entry.seq <= session->mem_start_seq;
                        if (preexisting_only && !pre_for_owner) {
                            still_missing.push_back(c);
                            continue;
                        }
                        const bool has_prov = entry.provenance && entry.provenance->valid;
                        if (during_session && session && !pre_for_owner && !has_prov) {
                            still_missing.push_back(c);
                            continue;
                        }
                        cached_channels.push_back({c, std::move(entry.chunk)});
                        cached_meta.push_back({
                            std::move(entry.provenance),
                            entry.seq,
                            0,
                            nullptr,
                            !has_prov && !shard_path.empty(),
                            {},
                        });
                    }
                    if(still_missing.empty()) {
                        ++stats_.memory_hits;
                        auto result=std::make_shared<ChunkLoad>();
                        result->cache=cache_;
                        result->channels=std::move(cached_channels);
                        result->channel_provenance=std::move(cached_meta);
                        return result;
                    }
                } else {
                    still_missing = missing;
                }
                auto tail = selected_now(idx,k,ck,plane,still_missing,cached_only,session,during_session);
                if (!tail->available || cached_channels.empty())
                    return tail;
                auto merged = std::make_shared<ChunkLoad>();
                merged->available = true;
                merged->complete = false;
                merged->cache = cache_;
                merged->channels.reserve(cached_channels.size() + tail->channels.size());
                merged->channel_provenance.reserve(cached_channels.size() + tail->channels.size());
                for (std::size_t i = 0; i < cached_channels.size(); ++i) {
                    merged->channels.push_back(std::move(cached_channels[i]));
                    merged->channel_provenance.push_back(std::move(cached_meta[i]));
                }
                for (std::size_t j = 0; j < tail->channels.size(); ++j) {
                    const auto ch_idx = tail->channels[j].index;
                    const bool already = std::any_of(merged->channels.begin(), merged->channels.end(),
                        [&](const DecodedChannel& dc) { return dc.index == ch_idx; });
                    if (already) continue;
                    ChannelProvenance tm = j < tail->channel_provenance.size()
                        ? tail->channel_provenance[j]
                        : ChannelProvenance{tail->provenance, tail->cache_seq, tail->wb_gen, tail->wb_source,
                                            tail->from_unprovenanced_cache, tail->disk_source};
                    merged->channels.push_back(tail->channels[j]);
                    merged->channel_provenance.push_back(std::move(tm));
                }
                return merged;
            };
            std::shared_ptr<const ChunkLoad> loaded;
            if(spec_.caller_thread_only)loaded=produce();
            else {
                auto claim=channel_policy_->reads.acquire(flight_key(ck));
                if(cached_only&&!claim.owner())return {false,nullptr};
                loaded=claim.resolve(produce);
            }
            if(!loaded->available) {
                if(cached_only)return {false,nullptr};
                continue; // A cache-only producer could not consult the source.
            }
            std::vector<std::size_t> unverified_refetch;
            consume_loaded(*loaded, unverified_refetch);
            if (!unverified_refetch.empty()) {
                if (cached_only) return {false, nullptr};
                auto verified = selected_now(idx, k, ck, plane, unverified_refetch, false, session, true, /*skip_unprovenanced=*/true);
                std::vector<std::size_t> unused;
                consume_loaded(*verified, unused);
            }
        }
        if (planes) {
            ChunkPtr present;
            for (auto c : requested) if (channels[c]) { present = channels[c]; break; }
            *planes = std::move(channels);
            return {true,std::move(present)};
        }
        if (std::all_of(requested.begin(),requested.end(),[&](auto c) { return !channels[c]; }))
            return {true,nullptr};
        if (requested.size() == 1) return {true,channels[requested.front()]};
        auto span = std::make_shared<Chunk>((requested.back()-requested.front()+1)*plane);
        for (auto c : requested) {
            auto* dst = span->data()+(c-requested.front())*plane;
            if (channels[c]) std::memcpy(dst,channels[c]->data(),plane);
            else fill_elements(dst,plane/spec_.itemsize,spec_.fill);
        }
        return {true,std::move(span)};
    }

    void check_chunk_index(const Index& idx) const
    {
        if (idx.size() != grid_.size())
            throw std::invalid_argument("chunk index rank does not match the array");
        for (std::size_t i = 0; i < idx.size(); ++i)
            if (idx[i] < 0 || idx[i] >= grid_[i])
                throw std::out_of_range("chunk index outside the array");
    }

    std::string key(const Index& idx) const { return chunkKey(idx, spec_.separator); }

    std::string marker_path(const LayerSpec& l, const std::string& k) const
    {
        if (l.kind == "decoded")
            return l.root + "/" + k + ".missing";
        if (l.kind == "vc3d-mirror")
            return l.root + "/" + k + ".empty";
        if (l.kind == "vc3d-delta3d")
            return l.empty_root + "/" + k + ".empty";
        return {};
    }

    // Byte range of a piece inside the chunk file: first..last element touched.
    std::pair<std::int64_t, std::int64_t> span_of(const Piece& p) const
    {
        Index last(p.extent.size());
        for (std::size_t i = 0; i < last.size(); ++i)
            last[i] = p.src_lo[i] + p.extent[i] - 1;
        const std::int64_t first = offset_of(p.src_lo, chunk_strides_);
        return {first, offset_of(last, chunk_strides_) + static_cast<std::int64_t>(spec_.itemsize) - first};
    }

    std::pair<std::int64_t, std::int64_t> point_span(const Work& w, const PointOp& op) const
    {
        std::int64_t lo = INT64_MAX, hi = 0;
        for (const auto& pt : w.points) {
            lo = std::min(lo, pt.src);
            hi = std::max(hi, pt.src);
        }
        for (const auto& r : w.runs) {
            lo = std::min(lo, r.lo);
            hi = std::max(hi, r.hi);
        }
        hi = std::min(hi + op.reach, static_cast<std::int64_t>(chunk_bytes_));
        return {lo, hi - lo};
    }

    void hint(const Work& w)
    {
        if (spec_.layers.empty() || codecs_[0] != Codec::Raw || spec_.read_mode != "slab" || w.pieces.empty())
            return;
        File f = File::open_read(spec_.layers[0].root + "/" + key(w.idx));
        if (!f)
            return;
        std::int64_t lo = INT64_MAX, hi = 0;
        for (const auto& p : w.pieces) {
            auto [first, len] = span_of(p);
            lo = std::min(lo, first);
            hi = std::max(hi, first + len);
        }
        hint_willneed(f.fd(), lo, hi - lo);
    }

    void copy_piece(const std::uint8_t* src, const Piece& p, const std::vector<Index>& strides,
                    const BoxOutput* output)
    {
        if (output) {
            output->copy(src, chunk_strides_, p.dst, strides[p.region], p.extent);
        } else {
            copy_box(src, chunk_strides_, p.dst, strides[p.region], p.extent, spec_.itemsize);
        }
    }

    void apply(const ChunkPtr& chunk, const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output)
    {
        if (!chunk) {
            fill_pieces(w, out_strides, op, output);
            return;
        }
        for (const auto& p : w.pieces)
            copy_piece(chunk->data() + offset_of(p.src_lo, chunk_strides_), p, out_strides, output);
        if (w.has_points())
            op->read(chunk->data(), 0, w);
    }

    void fill_pieces(const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output)
    {
        for (const auto& p : w.pieces)
            fill_box(p.dst, out_strides[p.region], p.extent, output ? output->fill : spec_.fill);
        if (w.has_points())
            op->fill(w);
    }

    Found apply_raw_mapping(const MapCache::MappingPtr& m, bool fresh, const std::string& path,
                            const Work& w, const std::vector<Index>& out_strides,
                            const PointOp* op, const BoxOutput* output)
    {
        if (!m)
            return Found::NotCached;
        if (m->size != chunk_bytes_)
            throw std::runtime_error(path + ": chunk file has the wrong size");
        const auto advise = [&](std::int64_t first, std::int64_t len) {
            platform::advise_willneed(m->data, first, len);
        };
        // Many pieces of one chunk (sub-chunk blocks) share one hint over their
        // span unless it would advise much more than the pieces themselves.
        std::int64_t lo = INT64_MAX, hi = 0, total = 0;
        for (const auto& p : w.pieces) {
            auto [first, len] = span_of(p);
            lo = std::min(lo, first);
            hi = std::max(hi, first + len);
            total += len;
        }
        if (!w.pieces.empty() && hi - lo <= 2 * total)
            advise(lo, hi - lo);
        else
            for (const auto& p : w.pieces) {
                auto [first, len] = span_of(p);
                advise(first, len);
            }
        if (fresh && w.has_points()) {
            auto [first, len] = point_span(w, *op);
            advise(first, len);
        }
        for (const auto& p : w.pieces)
            copy_piece(m->data + offset_of(p.src_lo, chunk_strides_), p, out_strides, output);
        if (w.has_points())
            op->read(m->data, 0, w);
        return Found::Copied;
    }

    Found read_raw_fd(int fd, const std::string& path, const Work& w, const std::vector<Index>& out_strides,
                      const PointOp* op, const BoxOutput* output)
    {
        thread_local std::vector<std::uint8_t> scratch;
        if (scratch.size() < chunk_bytes_)
            scratch.resize(chunk_bytes_);
        std::int64_t lo = INT64_MAX, hi = 0, total = 0;
        for (const auto& p : w.pieces) {
            auto [first, len] = span_of(p);
            lo = std::min(lo, first);
            hi = std::max(hi, first + len);
            total += len;
        }
        if (w.pieces.size() > 1 && hi - lo <= total) {  // overlapping spans (sub-chunk blocks): one read
            pread_exact(fd, scratch.data(), static_cast<std::size_t>(hi - lo), lo, path);
            for (const auto& p : w.pieces)
                copy_piece(scratch.data() + (span_of(p).first - lo), p, out_strides, output);
        } else
            for (const auto& p : w.pieces) {
                auto [first, len] = span_of(p);
                pread_exact(fd, scratch.data(), static_cast<std::size_t>(len), first, path);
                copy_piece(scratch.data(), p, out_strides, output);
            }
        if (w.has_points()) {  // one read of the span the points touch
            auto [plo, len] = point_span(w, *op);
            pread_exact(fd, scratch.data(), static_cast<std::size_t>(len), plo, path);
            op->read(scratch.data(), plo, w);
        }
        return Found::Copied;
    }

    // Reads the pieces of a raw (uncompressed) chunk file straight into the outputs.
    Found read_raw_pieces(const std::string& path, const Work& w, const std::vector<Index>& out_strides,
                          const PointOp* op, const BoxOutput* output)
    {
        if (spec_.read_mode == "mmap") {
            bool fresh;
            auto m = maps_.get(path, fresh);
            return apply_raw_mapping(m, fresh, path, w, out_strides, op, output);
        }
        File f = File::open_read(path);
        if (!f)
            return Found::NotCached;
        return read_raw_fd(f.fd(), path, w, out_strides, op, output);
    }

    std::optional<ChunkPtr> decode_layer_bytes(std::size_t li, std::vector<std::uint8_t> data, const std::string& path)
    {
        const LayerSpec& l = spec_.layers[li];
        try {
            if (codecs_[li] == Codec::Delta3d && !l.allow_lossy && !delta3d_lossless(data.data(), data.size()))
                return std::nullopt;  // quantized: not the source's values
            if (codecs_[li] == Codec::Raw) {
                check_raw_size(data.size(), chunk_bytes_);
                return std::make_shared<const Chunk>(std::move(data));
            }
            auto chunk = std::make_shared<Chunk>(Chunk::Overwrite{},chunk_bytes_);
            decode(codecs_[li], data.data(), data.size(), chunk->data(), chunk_bytes_);
            return ChunkPtr(std::move(chunk));
        } catch (const std::exception& error) {
            corrupt(path, error);
            return skip_corrupt(l);
        }
    }

    std::optional<ChunkPtr> decode_layer_fd(std::size_t li, int fd, const std::string& path)
    {
        return decode_layer_bytes(li, read_whole(fd, path), path);
    }

    // A layer's whole chunk, decoded, along with any L1/L2 disk provenance verified
    // against the exact open file descriptor and payload digest before decoding.
    CacheHit read_layer_chunk_meta(std::size_t li, const std::string& k, const std::string& shard_path,
                                   ZarrStorage::ReadSession* session, bool check_session,
                                   bool require_provenance = false)
    {
        const LayerSpec& l = spec_.layers[li];
        const std::string path = l.root + "/" + k;
        File f = File::open_read(path);
        if (f) {
            platform::FileStat st;
            if (platform::fstat(f.fd(), st) != 0)
                throw std::system_error(errno, std::generic_category(), "stat " + path);
            if (!st.regular)
                f = File{};
            else {
                auto data = read_whole(f.fd(), path);
                ProvenancePtr prov;
                if (!shard_path.empty()) {
                    const auto digest = hash_bytes_128(data.data(), data.size());
                    prov = lookup_disk_provenance(l.root, st, shard_path, k, false, &digest);
                }
                if (require_provenance && (!prov || !prov->valid))
                    return {};
                if (check_session && session &&
                    verify_during_session_provenance(prov, session) == CacheVerdict::Bypass)
                    return {};
                auto decoded = decode_layer_bytes(li, std::move(data), path);
                if (!decoded)
                    return {};
                return CacheHit{true, false, false, false, std::move(*decoded), std::move(prov),
                                0, 0, DiskSourceInfo{true, l.kind == "array", false, l.root, shard_path, k, st}};
            }
        }
        if (l.kind == "array")
            return CacheHit{true, true, false, false, ChunkPtr{}, {},
                            0, 0, DiskSourceInfo{true, true, true, l.root, shard_path, k, {}}};
        const auto mp = marker_path(l, k);
        if (!mp.empty()) {
            File mf = File::open_read(mp);
            if (mf) {
                platform::FileStat mst;
                if (platform::fstat(mf.fd(), mst) != 0)
                    throw std::system_error(errno, std::generic_category(), "stat " + mp);
                if (!mst.regular)
                    return {};
                auto prov = !shard_path.empty()
                    ? lookup_disk_provenance(l.root, mst, shard_path, k, true, nullptr)
                    : ProvenancePtr{};
                if (require_provenance && (!prov || !prov->valid))
                    return {};
                if (check_session && session &&
                    verify_during_session_provenance(prov, session) == CacheVerdict::Bypass)
                    return {};
                return CacheHit{true, false, false, false, ChunkPtr{}, std::move(prov),
                                0, 0, DiskSourceInfo{true, false, true, l.root, shard_path, k, mst}};
            }
        }
        return {};
    }

    // A layer's whole chunk, decoded. nullopt: not in this layer.
    std::optional<ChunkPtr> read_layer_chunk(std::size_t li, const std::string& k)
    {
        auto hit = read_layer_chunk_meta(li, k, {}, nullptr, false);
        if (!hit.found) return std::nullopt;
        return std::move(hit.chunk);
    }

    // A corrupt chunk of a layer: the store's own reads as not stored; a cache's is ignored.
    static std::optional<ChunkPtr> skip_corrupt(const LayerSpec& l)
    {
        return l.kind == "array" ? std::optional<ChunkPtr>(ChunkPtr{}) : std::nullopt;
    }

    void corrupt(const std::string& where, const std::exception& error)
    {
        ++stats_.corrupt;
        std::lock_guard lock(error_mutex_);
        last_corrupt_ = where + ": " + error.what();
    }

    std::set<std::size_t> needed_channels(const Work& w, const PointOp* op) const
    {
        std::set<std::size_t> needed;
        const auto plane = std::size_t(chunk_strides_[0]);
        const auto add = [&](std::int64_t lo, std::int64_t end) {
            end = std::min(end, static_cast<std::int64_t>(chunk_bytes_));
            for (auto c = std::size_t(lo)/plane; c < (std::size_t(end)+plane-1)/plane; ++c)
                needed.insert(c);
        };
        for (const auto& p : w.pieces)
            for (auto c = p.src_lo[0]; c < p.src_lo[0]+p.extent[0]; ++c) needed.insert(c);
        if (op && op->channels) op->channels(w, needed);
        else if (op) {
            for (const auto& p : w.points) add(p.src, p.src+op->reach);
            for (const auto& r : w.runs) add(r.lo, r.hi+op->reach);
        }
        return needed;
    }

    void apply_selected_channels(const Work& w, const std::vector<std::size_t>& channels,
                                 const ChunkPtr& data, const std::vector<ChunkPtr>& planes,
                                 bool direct, bool sparse, const std::vector<Index>& out_strides,
                                 const PointOp* op, const BoxOutput* output)
    {
        const auto plane = std::size_t(chunk_strides_[0]);
        if (!data) { fill_pieces(w, out_strides, op, output); return; }
        if (sparse) { op->read_channels(planes, w); return; }
        if (direct) {
            for (const auto& p : w.pieces)
                for (auto c = p.src_lo[0]; c < p.src_lo[0]+p.extent[0]; ++c) {
                    auto part = p;
                    part.src_lo[0] = 0;
                    part.extent[0] = 1;
                    part.dst += (c-p.src_lo[0])*out_strides[p.region][0];
                    if (planes[c]) copy_piece(planes[c]->data()+offset_of(part.src_lo, chunk_strides_),
                                              part, out_strides, output);
                    else fill_box(part.dst, out_strides[p.region], part.extent, output ? output->fill : spec_.fill);
                }
            if (w.has_points()) {
                std::vector<Point> group;
                group.reserve(w.points.size());
                for (auto c : channels) {
                    group.clear();
                    for (const auto& p : w.points) if (std::size_t(p.src)/plane == c) group.push_back(p);
                    Work part{w.idx, {}, group, {}};
                    if (planes[c]) op->read(planes[c]->data(), std::int64_t(c*plane), part);
                    else op->fill(part);
                }
            }
            return;
        }
        const auto origin = std::int64_t(channels.front()*plane);
        for (const auto& p : w.pieces)
            copy_piece(data->data()+offset_of(p.src_lo, chunk_strides_)-origin, p, out_strides, output);
        if (w.has_points()) op->read(data->data(), origin, w);
    }

    struct PreexistingLayerHit {
        std::size_t layer = 0;
        bool is_missing = false;
        File file;
        platform::FileStat stat{};
        MapCache::MappingPtr mapping;
    };

    struct PreexistingHit {
        enum class Kind : std::uint8_t {
            None,
            ChannelMode,
            MemoryWhole,
            WriteBehindWhole,
            DiskLayers,
        };
        Kind kind = Kind::None;
        ChunkPtr whole;
        std::vector<PreexistingLayerHit> disk;

        bool has_any() const noexcept { return kind != Kind::None; }
    };

    // Phase 1 of pre-existing cache resolution: pins handles/FileStats that genuinely
    // existed at or before the ReadSession snapshot, before any chunk decode or remote I/O.
    PreexistingHit snapshot_preexisting(const Work& w, const PointOp* op,
                                        const ZarrStorage::ReadSession& session,
                                        bool stream, bool keep_fds)
    {
        const std::string k = key(w.idx);
        const std::string ck = spec_.identity + "|" + k;
        const std::string sp = shard_path_for(w.idx);

        if (channel_policy_->enabled.load(std::memory_order_acquire)) {
            const auto needed = needed_channels(w, op);
            const std::vector<std::size_t> channels = needed.empty()
                ? all_channels()
                : std::vector<std::size_t>(needed.begin(), needed.end());
            if (cache_) {
                bool all_in_mem = true;
                for (auto c : channels) {
                    auto entry = cache_->get_entry(ck + "|channel=" + std::to_string(c));
                    if (!entry.found || entry.seq > session.mem_start_seq) {
                        all_in_mem = false;
                        break;
                    }
                }
                if (all_in_mem)
                    return PreexistingHit{PreexistingHit::Kind::ChannelMode};
                auto whole = cache_->get_entry(ck);
                if (whole.found && whole.seq <= session.mem_start_seq)
                    return PreexistingHit{PreexistingHit::Kind::ChannelMode};
            }
            if (writes_) {
                auto pending = writes_->pending_entry(k);
                if (pending.found)
                    return pending.generation <= session.wb_start_gen
                        ? PreexistingHit{PreexistingHit::Kind::ChannelMode}
                        : PreexistingHit{};
            }
            for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
                const auto& l = spec_.layers[li];
                const std::string path = l.root + "/" + k;
                File f = File::open_read(path);
                if (f) {
                    platform::FileStat st;
                    if (platform::fstat(f.fd(), st) != 0)
                        throw std::system_error(errno, std::generic_category(), "stat " + path);
                    if (st.regular) {
                        if (l.kind != "array" &&
                            disk_entry_published_after(l.root, st, sp, k, false,
                                                       session.disk_visibility))
                            return {};
                        return PreexistingHit{PreexistingHit::Kind::ChannelMode};
                    }
                }
                if (l.kind == "array")
                    return PreexistingHit{PreexistingHit::Kind::ChannelMode};
                const auto mp = marker_path(l, k);
                if (!mp.empty()) {
                    File mf = File::open_read(mp);
                    if (mf) {
                        platform::FileStat mst;
                        if (platform::fstat(mf.fd(), mst) != 0)
                            throw std::system_error(errno, std::generic_category(), "stat " + mp);
                        if (mst.regular) {
                            if (disk_entry_published_after(l.root, mst, sp, k, true,
                                                           session.disk_visibility))
                                return {};
                            return PreexistingHit{PreexistingHit::Kind::ChannelMode};
                        }
                    }
                }
            }
            return {};
        }

        if (cache_) {
            auto entry = cache_->get_entry(ck);
            if (entry.found) {
                if (entry.seq <= session.mem_start_seq)
                    return PreexistingHit{PreexistingHit::Kind::MemoryWhole, std::move(entry.chunk)};
                // Entry was published into MemoryCache after session start; still check if an older
                // pre-existing disk copy existed below unless it was a fresh remote publication.
            }
        }
        if (writes_) {
            auto pending = writes_->pending_entry(k);
            if (pending.found) {
                if (pending.generation <= session.wb_start_gen)
                    return PreexistingHit{PreexistingHit::Kind::WriteBehindWhole, std::move(pending.chunk)};
                return {};
            }
        }
        const bool try_mmap = (!cache_ || stream) && spec_.read_mode == "mmap";
        PreexistingHit out;
        for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
            const auto& l = spec_.layers[li];
            const std::string path = l.root + "/" + k;
            // Reused mmaps are checked strictly within layer precedence order so a
            // lower-priority cached mapping can never bypass a higher-priority chunk
            // file or missing marker.
            if (try_mmap && codecs_[li] == Codec::Raw) {
                if (auto m = maps_.peek_preexisting(path, session.map_start_seq)) {
                    out.kind = PreexistingHit::Kind::DiskLayers;
                    const bool valid_size = (m->size == chunk_bytes_);
                    const auto mst = m->stat;
                    out.disk.push_back(PreexistingLayerHit{li, false, File{}, mst, std::move(m)});
                    if (valid_size || l.kind == "array")
                        break;
                    continue;
                }
            }
            File f = File::open_read(path);
            if (f) {
                platform::FileStat st;
                if (platform::fstat(f.fd(), st) != 0)
                    throw std::system_error(errno, std::generic_category(), "stat " + path);
                if (st.regular) {
                    if (l.kind != "array" &&
                        disk_entry_published_after(l.root, st, sp, k, false,
                                                   session.disk_visibility))
                        return {};
                    out.kind = PreexistingHit::Kind::DiskLayers;
                    out.disk.push_back(PreexistingLayerHit{li, false, keep_fds ? std::move(f) : File{}, st, {}});
                    if (l.kind == "array")
                        break;
                    continue;
                }
            }
            if (l.kind == "array") {
                out.kind = PreexistingHit::Kind::DiskLayers;
                out.disk.push_back(PreexistingLayerHit{li, true, File{}, {}, {}});
                break;
            }
            const auto mp = marker_path(l, k);
            if (!mp.empty()) {
                File mf = File::open_read(mp);
                if (mf) {
                    platform::FileStat mst;
                    if (platform::fstat(mf.fd(), mst) != 0)
                        throw std::system_error(errno, std::generic_category(), "stat " + mp);
                    if (mst.regular) {
                        if (disk_entry_published_after(l.root, mst, sp, k, true,
                                                       session.disk_visibility))
                            return {};
                        out.kind = PreexistingHit::Kind::DiskLayers;
                        out.disk.push_back(PreexistingLayerHit{li, true, keep_fds ? std::move(mf) : File{}, mst, {}});
                        break;
                    }
                }
            }
        }
        return out;
    }

    // Phase 2 of pre-existing cache resolution: materializes only entries pinned in Phase 1.
    bool materialize_preexisting(const Work& w, PreexistingHit& hit,
                                 ZarrStorage::ReadSession& session,
                                 const std::vector<Index>& out_strides,
                                 const PointOp* op, const BoxOutput* output, bool stream)
    {
        switch (hit.kind) {
        case PreexistingHit::Kind::None:
            return false;
        case PreexistingHit::Kind::ChannelMode: {
            const auto needed = needed_channels(w, op);
            if (needed.empty()) {
                auto [found, data] = selected_span(w.idx, all_channels(), true, nullptr, {}, &session, false);
                return found;
            }
            const std::vector<std::size_t> channels(needed.begin(), needed.end());
            const bool sparse = op && op->read_channels && w.pieces.empty();
            const bool direct = sparse || !w.has_points() || (op && op->reach == std::int64_t(spec_.itemsize) && w.runs.empty());
            std::vector<ChunkPtr> planes;
            auto [found, data] = selected_span(w.idx, channels, true, direct ? &planes : nullptr, {}, &session, false);
            if (!found) return false;
            apply_selected_channels(w, channels, data, planes, direct, sparse, out_strides, op, output);
            return true;
        }
        case PreexistingHit::Kind::MemoryWhole:
            ++stats_.memory_hits;
            apply(hit.whole, w, out_strides, op, output);
            return true;
        case PreexistingHit::Kind::WriteBehindWhole:
            ++stats_.pending_hits;
            apply(hit.whole, w, out_strides, op, output);
            return true;
        case PreexistingHit::Kind::DiskLayers: {
            const std::string k = key(w.idx);
            const std::string ck = spec_.identity + "|" + k;
            const std::string sp = shard_path_for(w.idx);
            for (auto& d : hit.disk) {
                const LayerSpec& l = spec_.layers[d.layer];
                if (d.mapping) {
                    const std::string path = l.root + "/" + k;
                    try {
                        if (apply_raw_mapping(d.mapping, false, path, w, out_strides, op, output) == Found::Copied) {
                            ++stats_.disk_hits;
                            return true;
                        }
                    } catch (const std::runtime_error& error) {
                        corrupt(path, error);
                        if (l.kind == "array") {
                            fill_pieces(w, out_strides, op, output);
                            return true;
                        }
                    }
                    continue;
                }
                if (d.is_missing) {
                    if (l.kind != "array" && !d.file) {
                        const auto mp = marker_path(l, k);
                        File mf = File::open_read(mp);
                        if (!mf) continue;
                        platform::FileStat cur_st;
                        if (platform::fstat(mf.fd(), cur_st) != 0 || !same_file_stat(cur_st, d.stat))
                            continue;
                    }
                    if (cache_ && !stream) {
                        auto prov = (!sp.empty() && l.kind != "array")
                            ? lookup_disk_provenance(l.root, d.stat, sp, k, true, nullptr)
                            : ProvenancePtr{};
                        cache_->put(ck, nullptr, prov);
                    }
                    fill_pieces(w, out_strides, op, output);
                    return true;
                }
                const std::string path = l.root + "/" + k;
                File f = std::move(d.file);
                if (!f) {
                    f = File::open_read(path);
                    if (!f) continue;
                    platform::FileStat cur_st;
                    if (platform::fstat(f.fd(), cur_st) != 0 || !same_file_stat(cur_st, d.stat))
                        continue;
                }
                if ((!cache_ || stream) && codecs_[d.layer] == Codec::Raw) {
                    try {
                        if (d.stat.size < 0 || static_cast<std::size_t>(d.stat.size) != chunk_bytes_)
                            throw std::runtime_error(path + ": chunk file has the wrong size");
                        if (spec_.read_mode == "mmap") {
                            bool fresh = false;
                            auto m = maps_.get_from_fd(path, f.fd(), d.stat, fresh);
                            if (apply_raw_mapping(m, fresh, path, w, out_strides, op, output) == Found::Copied) {
                                ++stats_.disk_hits;
                                return true;
                            }
                        } else {
                            if (read_raw_fd(f.fd(), path, w, out_strides, op, output) == Found::Copied) {
                                ++stats_.disk_hits;
                                return true;
                            }
                        }
                    } catch (const std::runtime_error& error) {
                        corrupt(path, error);
                        if (l.kind == "array") {
                            fill_pieces(w, out_strides, op, output);
                            return true;
                        }
                        continue;
                    }
                    continue;
                }
                auto data = read_whole(f.fd(), path);
                ProvenancePtr prov;
                if (!sp.empty() && l.kind != "array") {
                    const auto dg = hash_bytes_128(data.data(), data.size());
                    prov = lookup_disk_provenance(l.root, d.stat, sp, k, false, &dg);
                }
                auto decoded = decode_layer_bytes(d.layer, std::move(data), path);
                if (!decoded)
                    continue;
                ++stats_.disk_hits;
                if (cache_ && !stream)
                    cache_->put(ck, *decoded, prov);
                apply(*decoded, w, out_strides, op, output);
                return true;
            }
            return false;
        }
        }
        return false;
    }

    void resolve(const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output,
                 bool stream = false, ZarrStorage::ReadSession* session = nullptr, bool during_session = false)
    {
        if (channel_policy_->enabled.load(std::memory_order_acquire)) {
            const auto needed = needed_channels(w, op);
            if (needed.empty()) {
                // A null-output region is an explicit full-chunk prefill.
                selected_span(w.idx, all_channels(), false, nullptr, {}, session, during_session);
                return;
            }
            const std::vector<std::size_t> channels(needed.begin(), needed.end());
            const bool sparse = op && op->read_channels && w.pieces.empty();
            const bool direct = sparse || !w.has_points() || (op && op->reach == std::int64_t(spec_.itemsize) && w.runs.empty());
            std::vector<ChunkPtr> planes;
            auto [found, data] = selected_span(w.idx, channels, op && bool(op->miss),
                                               direct ? &planes : nullptr, {}, session, during_session);
            if (!found) { op->miss(w); return; }
            apply_selected_channels(w, channels, data, planes, direct, sparse, out_strides, op, output);
            return;
        }
        const std::string k = key(w.idx);
        const std::string ck = spec_.identity + "|" + k;
        if (stream && cache_) {
            auto entry = cache_->get_entry(ck);
            if (entry.found) {
                const bool pre = !session || entry.seq <= session->mem_start_seq;
                if (!during_session || pre ||
                    verify_during_session_provenance(entry.provenance, session) == CacheVerdict::Use) {
                    ++stats_.memory_hits;
                    apply(entry.chunk, w, out_strides, op, output);
                    return;
                }
            }
        }
        if ((!cache_ || stream) && writes_) {  // fetched, but its cache file is not written yet
            auto pending = writes_->pending_entry(k);
            if (pending.found) {
                const bool pre = !session || pending.generation <= session->wb_start_gen;
                if (!during_session || pre ||
                    verify_during_session_provenance(pending.provenance, session) == CacheVerdict::Use) {
                    ++stats_.pending_hits;
                    apply(pending.chunk, w, out_strides, op, output);
                    return;
                }
            }
        }
        const bool cached_only = op && bool(op->miss);
        // Explicit uncached raw streaming keeps bounded range I/O: there is no
        // decoder or whole chunk to coalesce, and no full allocation is needed.
        if ((!cache_ || stream) &&
            try_raw_disk(k, w, out_strides, op, output, cached_only, during_session ? session : nullptr))
            return;
        const auto [found, chunk] = full_span(w.idx, cached_only, {}, session, during_session);
        if (!found) { op->miss(w); return; }
        apply(chunk, w, out_strides, op, output);
    }

    // Serves a work item directly from leading Codec::Raw disk layers when
    // whole-chunk memory caching is disabled or streaming, preserving partial
    // pread ("slab") and cached-mapping ("mmap") I/O without reading whole files.
    // When `session` is non-null (during-session lookup after the pre-existing pass),
    // opens the file or marker once, verifies its in-process provenance on that exact
    // open descriptor, and consumes from the same descriptor without TOCTOU races.
    bool try_raw_disk(const std::string& k, const Work& w, const std::vector<Index>& out_strides,
                      const PointOp* op, const BoxOutput* output, bool cached_only,
                      ZarrStorage::ReadSession* session = nullptr)
    {
        if (!session) {
            for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
                const auto& l = spec_.layers[li];
                if (cached_only && l.kind == "array") continue;
                if (codecs_[li] != Codec::Raw) break;
                Found found;
                try {
                    found = read_raw_pieces(l.root + "/" + k, w, out_strides, op, output);
                } catch (const std::runtime_error& error) {  // the wrong size: corrupt
                    corrupt(l.root + "/" + k, error);
                    if (l.kind == "array") {
                        fill_pieces(w, out_strides, op, output);
                        return true;
                    }
                    continue;
                }
                if (found == Found::Copied) {
                    ++stats_.disk_hits;
                    return true;
                }
                if (l.kind == "array" || exists(marker_path(l, k))) {
                    fill_pieces(w, out_strides, op, output);
                    return true;
                }
            }
            return false;
        }

        const std::string sp = shard_path_for(w.idx);
        for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
            const auto& l = spec_.layers[li];
            if (cached_only && l.kind == "array") continue;
            if (codecs_[li] != Codec::Raw) break;
            const std::string path = l.root + "/" + k;
            File f = File::open_read(path);
            if (f) {
                platform::FileStat st;
                if (platform::fstat(f.fd(), st) != 0)
                    throw std::system_error(errno, std::generic_category(), "stat " + path);
                if (!st.regular)
                    f = File{};
                else {
                    if (sp.empty())
                        continue;
                    if (st.size < 0 || static_cast<std::size_t>(st.size) != chunk_bytes_) {
                        corrupt(path, std::runtime_error("chunk file has the wrong size"));
                        if (l.kind == "array") {
                            fill_pieces(w, out_strides, op, output);
                            return true;
                        }
                        continue;
                    }
                    if (spec_.read_mode == "mmap") {
                        bool fresh = false;
                        MapCache::MappingPtr m;
                        try {
                            m = maps_.get_from_fd(path, f.fd(), st, fresh);
                        } catch (const std::runtime_error& error) {
                            corrupt(path, error);
                            if (l.kind == "array") {
                                fill_pieces(w, out_strides, op, output);
                                return true;
                            }
                            continue;
                        }
                        const auto digest = hash_bytes_128(m->data, m->size);
                        auto prov = lookup_disk_provenance(l.root, st, sp, k, false, &digest);
                        if (verify_during_session_provenance(prov, session) == CacheVerdict::Bypass)
                            continue;
                        apply_raw_mapping(m, fresh, path, w, out_strides, op, output);
                        ++stats_.disk_hits;
                        return true;
                    }
                    thread_local std::vector<std::uint8_t> verified_scratch;
                    if (verified_scratch.size() < chunk_bytes_)
                        verified_scratch.resize(chunk_bytes_);
                    try {
                        pread_exact(f.fd(), verified_scratch.data(), chunk_bytes_, 0, path);
                    } catch (const std::runtime_error& error) {
                        corrupt(path, error);
                        if (l.kind == "array") {
                            fill_pieces(w, out_strides, op, output);
                            return true;
                        }
                        continue;
                    }
                    const auto digest = hash_bytes_128(verified_scratch.data(), chunk_bytes_);
                    auto prov = lookup_disk_provenance(l.root, st, sp, k, false, &digest);
                    if (verify_during_session_provenance(prov, session) == CacheVerdict::Bypass)
                        continue;
                    for (const auto& p : w.pieces)
                        copy_piece(verified_scratch.data() + offset_of(p.src_lo, chunk_strides_), p, out_strides, output);
                    if (w.has_points())
                        op->read(verified_scratch.data(), 0, w);
                    ++stats_.disk_hits;
                    return true;
                }
            }
            if (l.kind == "array") {
                fill_pieces(w, out_strides, op, output);
                return true;
            }
            const auto mp = marker_path(l, k);
            if (!mp.empty()) {
                File mf = File::open_read(mp);
                if (mf) {
                    platform::FileStat mst;
                    if (platform::fstat(mf.fd(), mst) != 0)
                        throw std::system_error(errno, std::generic_category(), "stat " + mp);
                    if (!mst.regular)
                        continue;
                    auto prov = !sp.empty()
                        ? lookup_disk_provenance(l.root, mst, sp, k, true, nullptr)
                        : ProvenancePtr{};
                    if (verify_during_session_provenance(prov, session) == CacheVerdict::Bypass)
                        continue;
                    fill_pieces(w, out_strides, op, output);
                    return true;
                }
            }
        }
        return false;
    }

    // An offline miss is reader-local evidence, never shared source absence.
    void offline_miss(const Index& idx)
    {
        std::lock_guard lock(miss_mutex_);
        if (misses_.insert(idx).second)
            ++stats_.offline_misses;
    }

    CacheHit cached_whole_meta(const Index& idx, const std::string& k, const std::string& ck,
                               ZarrStorage::ReadSession* session)
    {
        if (cache_) {
            auto entry = cache_->get_entry(ck);
            if (entry.found) {
                const bool pre = !session || entry.seq <= session->mem_start_seq;
                return CacheHit{true, pre, true, false, std::move(entry.chunk), std::move(entry.provenance),
                                entry.seq, 0};
            }
        }
        if (spec_.offline) {
            std::lock_guard lock(miss_mutex_);
            if (misses_.contains(idx))
                return CacheHit{true, true, false, false, ChunkPtr{}, {}};
        }
        if (writes_) {
            auto pending = writes_->pending_entry(k);
            if (pending.found) {
                const bool pre = !session || pending.generation <= session->wb_start_gen;
                return CacheHit{true, pre, false, true, std::move(pending.chunk), std::move(pending.provenance),
                                0, pending.generation};
            }
        }
        return {};
    }

    void account_cache_hit(const CacheHit& hit)
    {
        if (hit.from_memory) ++stats_.memory_hits;
        else if (hit.from_pending) ++stats_.pending_hits;
    }

    CacheHit disk_whole_meta(const std::string& k, const std::string& ck, bool cached_only, bool& skipped_store,
                             const std::string& shard_path, ZarrStorage::ReadSession* session, bool check_session,
                             bool require_provenance = false)
    {
        for (std::size_t li = 0; li < spec_.layers.size(); ++li) {
            if (cached_only && spec_.layers[li].kind == "array") { skipped_store = true; continue; }
            auto hit = read_layer_chunk_meta(li, k, shard_path, session, check_session, require_provenance);
            if (hit.found) {
                ++stats_.disk_hits;
                if (cache_) cache_->put(ck, hit.chunk, hit.provenance);
                return hit;
            }
        }
        return {};
    }

    // Claim remote misses before planning any ranges. Preserve partial raw-cache
    // reads when memory caching is disabled, verify during-session cache hits against
    // the ReadSession before consumption, resolve each owned producer independently as
    // its chunk settles, and wait on foreign claims before advancing to the next window.
    void run_sharded(std::span<const Work* const> work, const std::vector<Index>& out_strides,
                     const PointOp* op, const BoxOutput* output,
                     ZarrStorage::ReadSession* session = nullptr)
    {
        using Claim = SingleFlight<std::shared_ptr<const ChunkLoad>>::Claim;
        struct Slot {
            std::string key;
            std::optional<Claim> claim;
        };
        std::vector<Slot> batch_slots(work.size());
        std::mutex error_mutex;
        std::size_t first_error_slot = work.size();
        std::exception_ptr first_error;
        const auto record_error = [&](std::size_t slot_index, std::exception_ptr error) {
            std::lock_guard lock(error_mutex);
            if (!first_error || slot_index < first_error_slot) {
                first_error_slot = slot_index;
                first_error = std::move(error);
            }
        };

        try {
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                auto& slot = batch_slots[i];
                const Work& item = *work[i];
                try {
                    slot.key = key(item.idx);
                    const auto ck = spec_.identity + "|" + slot.key;
                    const auto sp = shard_path_for(item.idx);
                    auto hit = cached_whole_meta(item.idx, slot.key, ck, session);
                    if (hit.found) {
                        if (hit.preexisting ||
                            verify_during_session_provenance(hit.provenance, session) == CacheVerdict::Use) {
                            account_cache_hit(hit);
                            apply(hit.chunk, item, out_strides, op, output);
                            return;
                        }
                    }
                    if (!cache_ && try_raw_disk(slot.key, item, out_strides, op, output, false, session))
                        return;
                    auto& claim = slot.claim.emplace(channel_policy_->reads.acquire(flight_key(ck)));
                    if (!claim.owner()) return;
                    hit = cached_whole_meta(item.idx, slot.key, ck, session);
                    bool usable_for_claim = hit.found && (hit.preexisting || (hit.provenance && hit.provenance->valid));
                    if (!usable_for_claim) {
                        bool skipped_store = false;
                        // Inspect disk without throwing THIS reader's session conflict into SingleFlight:
                        // resolve the claim with the provenanced value first so independent waiters
                        // check it against their own session, then verify against our session.
                        hit = disk_whole_meta(slot.key, ck, false, skipped_store, sp, nullptr, false,
                                              /*require_provenance=*/session != nullptr);
                        usable_for_claim = hit.found;
                    }
                    if (!usable_for_claim) return;
                    account_cache_hit(hit);
                    auto prov = hit.provenance;
                    const bool has_prov = prov && prov->valid;
                    claim.resolve([&] {
                        return chunk_result(true, hit.chunk, prov, !has_prov && !sp.empty(),
                                            hit.cache_seq, hit.wb_gen, hit.from_pending ? writes_.get() : nullptr,
                                            hit.disk_source);
                    });
                    slot.claim.reset();
                    if (!hit.preexisting)
                        verify_during_session_provenance(prov, session);
                    apply(hit.chunk, item, out_strides, op, output);
                } catch (...) {
                    auto err = std::current_exception();
                    if (slot.claim && slot.claim->owner()) {
                        try {
                            slot.claim->resolve([&]() -> std::shared_ptr<const ChunkLoad> { std::rethrow_exception(err); });
                        } catch (...) {}
                        slot.claim.reset();
                    }
                    record_error(i, std::move(err));
                }
            });

            std::vector<std::string> keys;
            std::vector<std::size_t> owners;
            for (std::size_t i = 0; i < batch_slots.size(); ++i) {
                if (batch_slots[i].claim && batch_slots[i].claim->owner()) {
                    keys.push_back(batch_slots[i].key);
                    owners.push_back(i);
                }
            }
            if (!keys.empty()) {
                source_->read_batch(keys, *pool_, [&](std::size_t owner_idx, ZarrStorage::BatchChunkResult result) {
                    const auto i = owners[owner_idx];
                    auto& slot = batch_slots[i];
                    if (result.error) {
                        try {
                            slot.claim->resolve([&]() -> std::shared_ptr<const ChunkLoad> {
                                std::rethrow_exception(result.error);
                            });
                        } catch (...) {}
                        slot.claim.reset();
                        record_error(i, std::move(result.error));
                        return;
                    }
                    try {
                        auto prov = make_provenance(&result.revision);
                        const auto loaded = slot.claim->resolve([&] {
                            auto value = finish_fetch(slot.key, std::move(result.body), result.found, prov);
                            if (cache_) cache_->put(spec_.identity + "|" + slot.key, value, prov);
                            return chunk_result(true, std::move(value), prov);
                        });
                        slot.claim.reset();
                        apply(loaded->whole, *work[i], out_strides, op, output);
                    } catch (...) {
                        auto err = std::current_exception();
                        if (slot.claim && slot.claim->owner()) {
                            try {
                                slot.claim->resolve([&]() -> std::shared_ptr<const ChunkLoad> {
                                    std::rethrow_exception(err);
                                });
                            } catch (...) {}
                        }
                        slot.claim.reset();
                        record_error(i, std::move(err));
                    }
                }, session);
            }
        } catch (...) {
            auto error = std::current_exception();
            for (auto& slot : batch_slots) {
                if (slot.claim && slot.claim->owner()) {
                    try {
                        slot.claim->resolve([&]() -> std::shared_ptr<const ChunkLoad> { std::rethrow_exception(error); });
                    } catch (...) {}
                    slot.claim.reset();
                }
            }
            throw;
        }
        if (first_error)
            std::rethrow_exception(first_error);
        if (std::none_of(batch_slots.begin(), batch_slots.end(), [](const Slot& slot) { return slot.claim.has_value(); }))
            return;
        pool_->parallel_for(work.size(), [&](std::size_t i) {
            if (!batch_slots[i].claim) return;
            const auto loaded = batch_slots[i].claim->resolve([]() -> std::shared_ptr<const ChunkLoad> {
                throw std::logic_error("shard batch producer did not complete");
            });
            apply(full_span(work[i]->idx, false, loaded, session, /*during_session=*/session != nullptr).second,
                  *work[i], out_strides, op, output);
        });
    }

    // All whole-chunk loads, including local decoded layers, share the same
    // per-key producer as selected-plane loads. Hot hits bypass coordination.
    std::pair<bool,ChunkPtr> full_span(const Index& idx, bool cached_only,
                                      std::shared_ptr<const ChunkLoad> loaded = {},
                                      ZarrStorage::ReadSession* session = nullptr,
                                      bool during_session = false)
    {
        const auto k=key(idx),ck=spec_.identity+"|"+k;
        const auto sp = shard_path_for(idx);
        if (!loaded) {
            auto hit = cached_whole_meta(idx, k, ck, session);
            if (hit.found) {
                if (!during_session || hit.preexisting ||
                    verify_during_session_provenance(hit.provenance, session) == CacheVerdict::Use) {
                    account_cache_hit(hit);
                    return {true, std::move(hit.chunk)};
                }
            }
        }
        for(;;) {
            if (!loaded) {
                const auto produce=[&]()->std::shared_ptr<const ChunkLoad> {
                    auto hit = cached_whole_meta(idx, k, ck, session);
                    if (hit.found) {
                        const bool has_prov = hit.provenance && hit.provenance->valid;
                        const bool usable = !during_session || hit.preexisting || has_prov;
                        if (usable) {
                            account_cache_hit(hit);
                            return chunk_result(true, std::move(hit.chunk), hit.provenance,
                                                !has_prov && !sp.empty(),
                                                hit.cache_seq, hit.wb_gen,
                                                hit.from_pending ? writes_.get() : nullptr);
                        }
                    }
                    bool skipped_store = false;
                    // On a during-session producer, bypass unprovenanced disk entries (e.g.
                    // separate-process disk writes) so the remote fetch enforces ReadSession
                    // revision consistency. For standalone readers (session == nullptr), accept
                    // them normally while tagging from_unprovenanced_cache for any joining session.
                    auto dhit = disk_whole_meta(k, ck, cached_only, skipped_store, sp, nullptr, false,
                                                /*require_provenance=*/during_session && session != nullptr);
                    if (dhit.found) {
                        return chunk_result(true, std::move(dhit.chunk), dhit.provenance,
                                            (!dhit.provenance || !dhit.provenance->valid) && !sp.empty(),
                                            0, 0, nullptr, std::move(dhit.disk_source));
                    }
                    if(cached_only&&(skipped_store||http_||source_||spec_.compute||spec_.offline))
                        return chunk_result(false);
                    if(spec_.offline) {
                        if(spec_.offline_fill){offline_miss(idx);return chunk_result(true);}
                        throw CacheMiss("chunk "+k+" of "+spec_.identity+" is not in the disk cache (offline)");
                    }
                    if(!http_&&!source_&&!spec_.compute)return chunk_result(true);
                    ZarrStorage::ShardRevision rev;
                    auto value=spec_.compute?compute_now(idx,k):fetch_now(k, &rev, session);
                    auto prov = make_provenance(&rev);
                    if(cache_)cache_->put(ck,value,prov);
                    return chunk_result(true,std::move(value),std::move(prov));
                };
                if(spec_.caller_thread_only)loaded=produce();
                else {
                    auto claim=channel_policy_->reads.acquire(flight_key(ck));
                    if(cached_only&&!claim.owner())return {false,nullptr};
                    loaded=claim.resolve(produce);
                }
            }
            if(!loaded->available) {
                if(cached_only)return {false,nullptr};
                loaded.reset();
                continue;
            }
            if(!loaded->complete) {
                // Channel selection was enabled during an earlier whole read.
                // Delegate to selected_span so per-channel provenance is verified and preserved.
                return selected_span(idx,all_channels(),cached_only,nullptr,loaded,session,during_session);
            }
            const bool pre_for_caller = session && loaded->preexisting_for(
                session->mem_start_seq, session->wb_start_gen,
                session->disk_visibility,
                cache_.get(), writes_.get());
            if (during_session && session && !pre_for_caller && loaded->from_unprovenanced_cache &&
                (!loaded->provenance || !loaded->provenance->valid)) {
                ZarrStorage::ShardRevision rev;
                auto value = fetch_now(k, &rev, session);
                auto prov = make_provenance(&rev);
                if (cache_) cache_->put(ck, value, prov);
                return {true, std::move(value)};
            }
            if (!pre_for_caller)
                verify_session_load(*loaded, session);
            if(cache_&&cache_.get()!=loaded->cache.get()&&(loaded->whole||!spec_.offline))cache_->put(ck,loaded->whole,loaded->provenance);
            return {true,loaded->whole};
        }
    }

    ChunkPtr fetch_now(const std::string& k,
                       ZarrStorage::ShardRevision* out_revision = nullptr,
                       ZarrStorage::ReadSession* session = nullptr)
    {
        std::vector<std::uint8_t> body;
        bool found;
        ZarrStorage::ShardRevision local_rev;
        ZarrStorage::ShardRevision* rev_target = out_revision ? out_revision : &local_rev;
        if (source_) {
            found = source_->read(k, body, rev_target, session);
            if (!http_ && found) ++stats_.disk_hits;
        } else {
            ++stats_.remote_fetches;
            found = http_->get(joinLocation(spec_.remote_url, k), body, chunk_bytes_);
            stats_.remote_bytes += body.size();
        }
        return finish_fetch(k, std::move(body), found, make_provenance(rev_target));
    }

    ChunkPtr finish_fetch(const std::string& k, std::vector<std::uint8_t> body, bool found,
                          ProvenancePtr prov = {})
    {
        if (!found) {
            ++stats_.remote_missing;
            queue_write(k, nullptr, 64, [this, k, prov] { store_missing(k, prov); }, prov);
            return nullptr;
        }
        ChunkPtr chunk;
        ChunkPtr payload;
        try {
            if (remote_codec_ == Codec::Raw) {
                if (body.size() != chunk_bytes_)
                    throw std::runtime_error("body is not one chunk");
                chunk = std::make_shared<const Chunk>(std::move(body));
                payload = chunk;  // the stored bytes are the decoded chunk
            } else {
                auto decoded = std::make_shared<Chunk>(Chunk::Overwrite{},chunk_bytes_);
                decode(remote_codec_, body.data(), body.size(), decoded->data(), chunk_bytes_);
                chunk = std::move(decoded);
                payload = std::make_shared<const Chunk>(std::move(body));
            }
        } catch (const std::exception& error) {  // reads as not stored; nothing is cached on disk
            corrupt((source_ ? spec_.source_root : spec_.remote_url) + "/" + k, error);
            return nullptr;
        }
        // The read returns now; the cache file is written (and encoded) in the background.
        const std::size_t bytes = chunk->size() + (payload == chunk ? 0 : payload->size());
        queue_write(k, chunk, bytes, [this, k, chunk, payload, prov] { store(k, *chunk, *payload, prov); }, prov);
        return chunk;
    }

    ChunkPtr compute_now(const Index& idx, const std::string& k)
    {
        auto chunk = std::make_shared<Chunk>(chunk_bytes_);
        ++stats_.computed;
        if (!spec_.compute(idx, chunk->data())) {
            queue_write(k, nullptr, 64, [this, k] { store_missing(k, {}); });
            return nullptr;
        }
        ChunkPtr out = std::move(chunk);
        queue_write(k, out, out->size(), [this, k, out] { store(k, *out, *out, {}); });
        return out;
    }

    // Writes a fetched chunk to the write layer in that layer's format. A cache another
    // tool compressed some other way only gets read: raw bytes would corrupt it.
    void store(const std::string& k, const Chunk& decoded, const Chunk& payload,
               const ProvenancePtr& prov = {})
    {
        if (write_disabled_.load())
            return;
        const LayerSpec& l = spec_.layers[spec_.write_layer];
        const auto free_space_ok = [this](std::size_t bytes) -> bool {
            return !spec_.disk_cache || spec_.disk_cache->check_free_space(bytes);
        };
        const auto record_bytes = [&](const std::uint8_t* data, std::size_t size) {
            const std::string target = l.root + "/" + k;
            DiskProvenanceRegistry::InflightRenameGuard rename_guard;
            std::function<void(const platform::FileStat&)> before_ren = [&](const platform::FileStat& pre) {
                rename_guard.arm(target, pre);
            };
            std::function<void(const PublishInfo&)> after_pub;
            if (prov && prov->valid) {
                const auto digest = hash_bytes_128(data, size);
                after_pub = [&, digest](const PublishInfo& info) {
                    maps_.erase(target);
                    record_disk_provenance(l.root, target, info, prov->shard_path, k, false, prov, true, digest,
                                           free_space_ok, &rename_guard);
                };
            } else {
                after_pub = [&](const PublishInfo&) {
                    maps_.erase(target);
                    rename_guard.disarm();
                };
            }
            store_bytes(target, data, size, after_pub, before_ren);
        };
        try {
            if (l.kind == "vc3d-mirror") {
                record_bytes(payload.data(), payload.size());  // the source's bytes, verbatim
            } else if (codecs_[spec_.write_layer] == Codec::Delta3d) {  // compressed decoded / VC3D Delta3D
                const std::array<int, 3> shape{static_cast<int>(spec_.chunks[0]), static_cast<int>(spec_.chunks[1]),
                                               static_cast<int>(spec_.chunks[2])};
                auto enc = encode_delta3d(decoded.data(), decoded.size(), shape, spec_.itemsize);
                record_bytes(enc.data(), enc.size());
            } else if (codecs_[spec_.write_layer] == Codec::Raw) {
                record_bytes(decoded.data(), decoded.size());
            }
        } catch (const std::exception& e) {
            write_failed(e.what());
        }
    }

    void store_bytes(const std::string& path, const std::uint8_t* data, std::size_t size,
                     const std::function<void(const PublishInfo&)>& after_publish = {},
                     const std::function<void(const platform::FileStat&)>& before_rename = {})
    {
        if (spec_.disk_cache)
            spec_.disk_cache->write_published(path, data, size, false, after_publish, before_rename);
        else
            atomic_write_published(path, data, size, after_publish, before_rename);
    }

    void store_missing(const std::string& k, const ProvenancePtr& prov = {})
    {
        if (write_disabled_.load())
            return;
        const LayerSpec& l = spec_.layers[spec_.write_layer];
        const std::string path = marker_path(l, k);
        if (path.empty())
            return;
        if (spec_.disk_cache && !spec_.disk_cache->check_free_space(0))
            return;
        const auto free_space_ok = [this](std::size_t bytes) -> bool {
            return !spec_.disk_cache || spec_.disk_cache->check_free_space(bytes);
        };
        DiskProvenanceRegistry::InflightRenameGuard rename_guard;
        std::function<void(const platform::FileStat&)> before_ren = [&](const platform::FileStat& pre) {
            rename_guard.arm(path, pre);
        };
        std::function<void(const PublishInfo&)> after_pub;
        if (prov && prov->valid) {
            after_pub = [&](const PublishInfo& info) {
                record_disk_provenance(l.root, path, info, prov->shard_path, k, true, prov, false, {0, 0},
                                       free_space_ok, &rename_guard);
            };
        } else {
            after_pub = [&](const PublishInfo&) {
                rename_guard.disarm();
            };
        }
        try {
            if (spec_.disk_cache && spec_.disk_cache->contains_path(path))
                spec_.disk_cache->write_missing(path, after_pub, before_ren);
            else
                atomic_write_published(path, nullptr, 0, after_pub, before_ren);
        } catch (const std::exception& e) {
            write_failed(e.what());
        }
    }

    // Queues a background cache write; over the byte budget it is dropped (the
    // chunk stays memory-only) unless a KeepWrites is alive.
    void queue_write(const std::string& k, ChunkPtr visible, std::size_t bytes, std::function<void()> write,
                     ProvenancePtr prov = {})
    {
        if (!writes_ || write_disabled_.load())
            return;
        if (!writes_->submit(k, std::move(visible), bytes, std::move(write), keep_writes_.load() > 0, std::move(prov)))
            ++stats_.dropped_writes;
    }

    void write_failed(const char* what)
    {
        ++stats_.write_errors;
        write_disabled_ = true;
        std::lock_guard lock(error_mutex_);
        last_write_error_ = what;
    }

    ArraySpec spec_;
    std::shared_ptr<ChannelPolicy> channel_policy_;
    // Offline misses/fills describe this reader's cache layers, not the source.
    // Never broadcast them to an online reader or a different offline cache.
    std::string flight_key(const std::string& key) const {
        return spec_.offline ? key+"|offline:"+std::to_string(reinterpret_cast<std::uintptr_t>(this)) : key;
    }
    std::shared_ptr<MemoryCache> cache_;
    std::shared_ptr<ThreadPool> pool_;  // shared with arrays asking for as many workers
    MapCache maps_;
    std::unique_ptr<HttpClient> http_;
    std::vector<ChunkCodec> codecs_;
    ChunkCodec remote_codec_;
    Index chunk_strides_, grid_;
    std::vector<int> chunk_shift_;
    std::size_t chunk_bytes_ = 0;
    Stats stats_;
    std::unique_ptr<ZarrStorage> source_;
    std::atomic<bool> write_disabled_{false};
    std::atomic<int> keep_writes_{0};
    std::mutex error_mutex_;
    std::string last_write_error_, last_corrupt_;
    mutable std::mutex miss_mutex_;
    std::set<Index> misses_;  // offline_fill
    mutable std::mutex pub_readers_mutex_;
    mutable std::vector<std::shared_ptr<SqlitePubReader>> layer_pub_readers_;
    // Last member: destroyed first, so queued writes finish while everything they use still exists.
    std::unique_ptr<WriteBehind> writes_;
};

}  // namespace vcr
