#include <vc_reader/array.hpp>
#include <vc_reader/native/codecs.hpp>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

// Exercise a domain policy without importing any domain-specific reader code.
struct MaskedPolicy {
    static constexpr bool custom=true,clamp_boundary=true;
    static constexpr std::size_t components=2;
    using real_type=float;
    std::vector<float>& output;
    std::int64_t offset(std::size_t c,std::size_t a) const {return a==0?2*std::int64_t(c):0;}
    template<class Cell> void prepare_cell(Cell& cell) const {
        cell.k=3;cell.axes[0]=3;cell.axes[1]=2;cell.axes[2]=1;
    }
    template<class Cell,class Read> float evaluate(const Cell& cell,Read read) const {
        const auto weights=vcr::sampling::cornerWeights(std::array<float,3>{cell.frac[3],cell.frac[2],cell.frac[1]});
        float sum=0.f,total=0.f;
        for(std::size_t k=0;k<8;++k)if(read(k,0)>0) {sum+=weights[k]*read(k,1);total+=weights[k];}
        return total>0?sum/total:-1.f;
    }
    void store(std::size_t p,float v)const{output[p]=v;}
    void outside(std::size_t p)const{output[p]=-1.f;}
};
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Holds a publication between its reserve and finalize steps: the pending row and generation
// stamp DiskCache's reserve step records for a staged temporary (the same columns, written over a
// separate connection as another process would). The real writer path is exercised end to end by the
// LD_PRELOAD barrier suites; this lets a single-process test pause at that exact point.
void reserve_pending_row(const fs::path& db, const vcr::platform::FileStat& tmp_st,
                         const std::string& target, const std::string& tmp, std::int64_t reservation = 7)
{
    sqlite3* conn = nullptr;
    require(sqlite3_open_v2(db.string().c_str(), &conn, SQLITE_OPEN_READWRITE, nullptr) == SQLITE_OK, "open log");
    sqlite3_busy_timeout(conn, 10000);
    sqlite3_stmt* st = nullptr;
    require(sqlite3_prepare_v2(conn,
        "INSERT OR REPLACE INTO pub_inodes(device,inode,size,mtime_s,mtime_ns,ctime_s,ctime_ns,pub_seq,target,tmp,token) "
        "VALUES(?,?,?,0,0,0,0,0,?,?,?)", -1, &st, nullptr) == SQLITE_OK, "prepare pending row");
    sqlite3_bind_int64(st, 1, static_cast<std::int64_t>(tmp_st.device));
    sqlite3_bind_int64(st, 2, static_cast<std::int64_t>(tmp_st.inode));
    sqlite3_bind_int64(st, 3, tmp_st.size);
    sqlite3_bind_text(st, 4, target.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(st, 5, tmp.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(st, 6, reservation);
    const int rc = sqlite3_step(st);
    sqlite3_finalize(st);
    sqlite3_close(conn);
    require(rc == SQLITE_DONE, "insert pending row");
    // Like the reserve step, stamp a new publication generation after the commit.
    std::fstream gen(db.string() + "-pub", std::ios::binary | std::ios::in | std::ios::out);
    const auto token = static_cast<std::int64_t>(std::chrono::steady_clock::now().time_since_epoch().count() | 1);
    gen.write(reinterpret_cast<const char*>(&token), sizeof token);
    require(bool(gen), "stamp publication generation");
}

std::int64_t log_number(const fs::path& db, const char* sql)
{
    sqlite3* conn = nullptr;
    require(sqlite3_open_v2(db.string().c_str(), &conn, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK, "open log");
    sqlite3_stmt* st = nullptr;
    require(sqlite3_prepare_v2(conn, sql, -1, &st, nullptr) == SQLITE_OK, "prepare log query");
    const std::int64_t v = sqlite3_step(st) == SQLITE_ROW ? sqlite3_column_int64(st, 0) : -1;
    sqlite3_finalize(st);
    sqlite3_close(conn);
    return v;
}

// A read's snapshot of one cache layer, exactly as Array::init_read_session takes it.
vcr::DiskVisibilitySnapshot read_snapshot(const fs::path& layer, const fs::path& db)
{
    vcr::DiskVisibilitySnapshot snap;
    vcr::snapshot_layer(layer.string(), std::make_shared<vcr::SqlitePubReader>(db), {}, snap);
    snap.start_realtime_ns = vcr::current_realtime_ns();
    return snap;
}

struct Fixture {
    fs::path root;
    vcr::ArraySpec spec;
    std::size_t first_channel_cached_planes = 1;
    static constexpr std::size_t plane = 512;
    Fixture(const fs::path& base, const std::string& codec) : root(base / codec)
    {
        fs::create_directories(root);
        spec.identity = root.string();
        spec.shape = {5,8,8,8};
        spec.chunks = {4,8,8,8};
        spec.itemsize = 1;
        spec.fill = {9};
        spec.threads = 2;
        spec.layers.push_back({"array",root.string(),codec,"",false});
        for (int block = 0; block < 2; ++block) {
            auto decoded = chunk(block);
            vcr::EncodeOptions options;
            options.blocksize = 128;
            const auto encoded = vcr::encode(vcr::parse_codec(codec), options,
                decoded.data(),decoded.size(),1,spec.chunks);
            if (codec == "zstd") first_channel_cached_planes = 2;
            if (codec == "blosc" && block == 0 && !(encoded[2] & BLOSC_MEMCPYED)) {
                std::size_t raw_size = 0, stored_size = 0, block_size = 0;
                blosc_cbuffer_sizes(encoded.data(),&raw_size,&stored_size,&block_size);
                // Blosc may increase a tiny requested block size. A relevant
                // channel covered by the required physical blocks is retained.
                if ((3*plane-1)/block_size <= (plane-1)/block_size)
                    first_channel_cached_planes = 2;
            }
            std::ofstream file(root / (std::to_string(block)+".0.0.0"),std::ios::binary);
            file.write(reinterpret_cast<const char*>(encoded.data()),encoded.size());
        }
    }
    static std::uint8_t value(int c, int z, int y, int x)
    {
        return std::uint8_t(c*37+z*11+y*3+x);
    }
    static vcr::Chunk chunk(int block)
    {
        vcr::Chunk data(4*plane);
        for (int c=0;c<4;++c) for (int z=0;z<8;++z) for (int y=0;y<8;++y) for (int x=0;x<8;++x)
            data[c*plane+z*64+y*8+x] = value(block*4+c,z,y,x);
        return data;
    }
    static vcr::Chunk read_channel(vcr::Array& reader, int channel)
    {
        vcr::Chunk out(plane);
        reader.read_many({{channel,0,0,0}},{{1,8,8,8}},{out.data()});
        for (int z=0;z<8;++z) for (int y=0;y<8;++y) for (int x=0;x<8;++x)
            require(out[z*64+y*8+x] == value(channel,z,y,x),"channel values");
        return out;
    }
};

void check_codec(const fs::path& path, const std::string& codec)
{
    Fixture f(path,codec);
    auto memory = std::make_shared<vcr::MemoryCache>(1<<20);
    vcr::Array reader(f.spec,memory);
    auto unrelated = f.spec;
    unrelated.identity += "-baseline";
    vcr::Array baseline(unrelated,std::make_shared<vcr::MemoryCache>(1<<20));
    reader.request_channel_cache({0,2,4});
    for(int baseChannel:{0,2}) {
        const std::vector<float> xyz{0,0,0,1.25f,2.5f,3.75f,7,7,7,7.1f,0,0,-1,0,0,NAN,0,0};
        const vcr::PointCoordinates<float> coordinates{xyz.data(),3};
        const vcr::ChannelCoordinates selected{coordinates,baseChannel};
        std::vector<float> actual(6),expected(6,-1.f);
        const MaskedPolicy policy{actual};
        reader.sample_interpolated_coordinates(selected,actual.size(),vcr::ElementType{'u',1,false},policy);
        for(size_t p=0;p<3;++p) {
            // PointCoordinates uses the array's ZYX axis order.
            const float z=xyz[3*p],y=xyz[3*p+1],x=xyz[3*p+2];
            vcr::sampling::Cell<4,float> cell;
            const float c[]{float(baseChannel),z,y,x};
            vcr::sampling::cellOf(c,4,cell,[](auto){return int64_t(0);});policy.prepare_cell(cell);
            expected[p]=policy.evaluate(cell,[&](size_t k,size_t component){
                const auto xx=std::min(7,int(std::floor(x))+int(k&1));
                const auto yy=std::min(7,int(std::floor(y))+int(k>>1&1));
                const auto zz=std::min(7,int(std::floor(z))+int(k>>2&1));
                return float(Fixture::value(baseChannel+2*component,zz,yy,xx));
            });
        }
        require(actual==expected,"custom policy uses direct and split interpolation with masked channels");
        memory->clear();
        actual.assign(6,123.f);
        std::array<uint8_t,6> missing{};
        const auto readsBefore=reader.stats().disk_hits.load();
        reader.sample_interpolated_coordinates(selected,actual.size(),vcr::ElementType{'u',1,false},policy,missing.data());
        for(size_t p=0;p<3;++p)
            require(missing[p]==1&&actual[p]==123.f,"cache-only policy miss preserves interior and split outputs");
        for(size_t p=3;p<6;++p)
            require(missing[p]==0&&actual[p]==-1.f,"policy handles invalid coordinates without source misses");
        require(reader.stats().disk_hits.load()==readsBefore,"cache-only policies perform no source reads");
        memory->clear();
    }
    Fixture::read_channel(reader,0);
    const auto one_read_bytes = memory->nbytes();
    if (one_read_bytes != f.first_channel_cached_planes*Fixture::plane)
        throw std::runtime_error(codec + ": first channel cached " + std::to_string(one_read_bytes) +
            " bytes; expected " + std::to_string(f.first_channel_cached_planes*Fixture::plane));
    require(memory->size() == f.first_channel_cached_planes,"per-channel entry count");
    Fixture::read_channel(reader,4);
    require(memory->nbytes() == one_read_bytes+Fixture::plane,"partial last channel chunk caches only valid requested channel");
    std::array<std::uint8_t,8> a{},b{};
    reader.read_many({{0,1,1,1},{2,2,2,2}},{{1,2,2,2},{1,2,2,2}},{a.data(),b.data()});
    require(a[0] == Fixture::value(0,1,1,1) && b[7] == Fixture::value(2,3,3,3),"disjoint-channel batch region");
    // Arbitrary channel fractions exercise interpolation across channel planes,
    // including padding boundaries, clipping, and the planner's grouped runs.
    std::vector<double> coordinates;
    for (int i=0;i<160;++i) {
        coordinates.insert(coordinates.end(),{double(i%5)+.25,double(i%8)+.125,
            double((i/3)%8)+.5,double((i/7)%8)+.25});
    }
    for (int i=0;i<128;++i)
        coordinates.insert(coordinates.end(),{1.25,double(i%6)+.125,
            double((i/7)%6)+.5,double((i/11)%6)+.25});
    coordinates.insert(coordinates.end(),{-1.,2.,2.,2.,5.,2.,2.,2.,0.,-1.,0.,0.});
    const auto count = coordinates.size()/4;
    vcr::Chunk actual(count),expected(count);
    reader.sample_nearest(coordinates.data(),count,actual.data());
    baseline.sample_nearest(coordinates.data(),count,expected.data());
    require(actual == expected,"nearest channel cache equals full chunk");
    std::vector<float> actual_linear(count),expected_linear(count);
    reader.sample_linear(coordinates.data(),count,{'u',1,false},false,actual_linear.data());
    baseline.sample_linear(coordinates.data(),count,{'u',1,false},false,expected_linear.data());
    require(actual_linear == expected_linear,"linear channel cache equals full chunk bit for bit");
    // Float64 integral coordinates follow nearest; integer reads share the same path.
    const std::int64_t points[]{4,7,7,7,2,3,2,1,0,0,0,0};
    std::array<std::uint8_t,3> values{};
    reader.read_points(points,3,values.data());
    require(values[0] == Fixture::value(4,7,7,7) && values[1] == Fixture::value(2,3,2,1)
        && values[2] == Fixture::value(0,0,0,0),"integer point read");
    auto whole = reader.chunk({1,0,0,0});
    require(whole && *whole == Fixture::chunk(1),"full chunk includes stored channel padding");
    auto hit = reader.cached_chunk({1,0,0,0});
    require(hit.first && hit.second && *hit.second == *whole,"full cached chunk");

    memory->clear();
    const double point[]{2,2,2,2};
    std::uint8_t result = 123,missing = 0;
    reader.sample_nearest_cached(point,1,&result,&missing);
    require(missing == 1 && result == 123,"cache-only source miss leaves output unchanged");
    Fixture::read_channel(reader,2);
    reader.sample_nearest_cached(point,1,&result,&missing);
    require(!missing && result == Fixture::value(2,2,2,2),"cache-only selected hit");
    memory->clear();
    reader.read_many({{0,0,0,0}},{{1,1,1,1}},{nullptr});
    require(reader.cached_chunk({0,0,0,0}).first,"null-output prefill retains full requested chunk");

    // Every same-identity reader sees the growing policy, independently of cache ownership.
    auto second_memory = std::make_shared<vcr::MemoryCache>(1<<20);
    vcr::Array second(f.spec,second_memory);
    require(second.cache_channels() == vcr::Index({0,2,4}),"shared policy across readers");
    second.request_channel_cache({1,2});
    require(reader.cache_channels() == vcr::Index({0,1,2,4}),"relevant channels accumulate as a set");
    Fixture::read_channel(second,1);
    require(second_memory->nbytes() < 4*Fixture::plane,"separate cache obeys same policy");
    vcr::Array same_cache(f.spec,second_memory);
    const auto reads = same_cache.stats().disk_hits.load();
    Fixture::read_channel(same_cache,1);
    require(same_cache.stats().disk_hits == reads && same_cache.stats().memory_hits > 0,
        "shared memory cache reuses selected channel");
    bool rejected = false;
    try { second.request_channel_cache({7}); } catch (const std::out_of_range&) { rejected = true; }
    require(rejected && reader.cache_channels() == vcr::Index({0,1,2,4}),"invalid request cannot mutate policy");
    second_memory->clear();
    std::vector<std::future<void>> tasks;
    for (int i=0;i<8;++i) tasks.push_back(std::async(std::launch::async,[&] {
        for (int j=0;j<20;++j) Fixture::read_channel(second,2);
    }));
    for (auto& task : tasks) task.get();
    require(second_memory->nbytes() <= 3*Fixture::plane,"concurrent reads do not duplicate cache entries");
}

int main()
{
    const auto root = fs::temp_directory_path() / ("vcr-channel-cache-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code e; fs::remove_all(path,e); } } cleanup{root};
    try {
        for (const auto& codec : {"raw","blosc","zstd"}) check_codec(root,codec);
        Fixture migration(root / "migration","raw");
        auto memory = std::make_shared<vcr::MemoryCache>(1<<20);
        vcr::Array reader(migration.spec,memory);
        Fixture::read_channel(reader,0);
        require(memory->nbytes() == 4*Fixture::plane,"default whole-chunk cache");
        reader.request_channel_cache({0,2});
        Fixture::read_channel(reader,0);
        require(memory->nbytes() == 2*Fixture::plane && memory->size() == 2,
            "enabling selected mode replaces full cache entry without duplicate storage");
        {
            auto policy = vcr::ChannelPolicy::for_array(migration.spec.identity);
            std::promise<void> locked,release;
            auto released = release.get_future().share();
            auto holder = std::async(std::launch::async,[&] {
                auto claim=policy->reads.acquire(migration.spec.identity+"|0.0.0.0");
                claim.resolve([&] {
                    locked.set_value();released.wait();
                    return std::shared_ptr<const vcr::ChunkLoad>(std::make_shared<vcr::ChunkLoad>());
                });
            });
            locked.get_future().wait();
            auto reads = std::async(std::launch::async,[&] {
                Fixture::read_channel(reader,0); // resident hits must bypass source-I/O lock
                const double absent[]{3,1,1,1};
                std::uint8_t output = 123,missing = 0;
                reader.sample_nearest_cached(absent,1,&output,&missing);
                require(missing == 1 && output == 123,"busy source read cannot block cache-only miss");
            });
            const auto ready = reads.wait_for(std::chrono::seconds(1));
            release.set_value(); // release even if a regression blocked the reader
            holder.get();
            reads.get();
            require(ready == std::future_status::ready,"resident/cache-only reads waited on in-flight source I/O");
#ifndef _WIN32
            std::lock_guard parent_hold(policy->mutex);
            const auto child = fork();
            require(child >= 0,"fork channel-policy regression");
            if (child == 0) {
                alarm(2); // a regression must fail, not hang the test suite
                if (reader.cache_channels()!=std::vector<std::int64_t>({0,2})) _exit(2);
                auto fresh = vcr::ChannelPolicy::for_array(migration.spec.identity);
                if (fresh.get() == policy.get() || fresh->enabled || !fresh->mutex.try_lock()) _exit(1);
                fresh->mutex.unlock();
                _exit(0);
            }
            int status = 0;
            while (waitpid(child,&status,0) < 0) {
                if (errno != EINTR) throw std::runtime_error("waitpid channel-policy regression");
            }
            require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                "fork inherited locked channel policy instead of a fresh process registry");
#endif
        }
        Fixture corrupt(root / "corrupt","raw");
        fs::resize_file(corrupt.root / "0.0.0.0",1);
        vcr::Array broken(corrupt.spec,std::make_shared<vcr::MemoryCache>(1<<20));
        broken.request_channel_cache({0,2});
        std::uint8_t out = 0;
        broken.read_many({{0,0,0,0}},{{1,1,1,1}},{&out});
        require(out == 9 && broken.stats().corrupt == 1,"corrupt source reads as fill and is counted");
        std::uint8_t miss = 1;
        const double point[]{0,0,0,0};
        broken.sample_nearest_cached(point,1,&out,&miss);
        require(!miss && out == 9,"cached absent selected channel is fill, not cache miss");
#ifndef _WIN32
        // Sharded remote selected_span provenance regressions:
        // 1) Second channel-cache lookup with multiple channels must verify each channel's
        //    provenance (never overwriting an incompatible revision with the last seen_prov).
        // 2) Partial second-lookup cache hit + remote fetch of remaining channels must verify
        //    both cached and remote channel revisions and never relabel across caches.
        // 3) Compatible during-session channel cache entries remain usable without extra fetches.
        {
            struct LoopbackShardServer {
                int listen_fd = -1;
                std::uint16_t port = 0;
                std::mutex m, wm;
                struct Obj { std::vector<std::uint8_t> data; std::string etag; };
                std::map<std::string, Obj> objects;
                std::function<int(const std::string&, const std::string&)> before_range;
                std::atomic<int> payload_gets{0};
                std::thread accept_thread;
                std::vector<std::thread> workers;

                LoopbackShardServer() {
                    listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
                    int yes = 1;
                    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
                    sockaddr_in addr{};
                    addr.sin_family = AF_INET;
                    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    addr.sin_port = 0;
                    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
                        throw std::runtime_error("loopback bind failed");
                    socklen_t len = sizeof(addr);
                    ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len);
                    port = ntohs(addr.sin_port);
                    ::listen(listen_fd, 64);
                    accept_thread = std::thread([this] {
                        for (;;) {
                            int cfd = ::accept(listen_fd, nullptr, nullptr);
                            if (cfd < 0) return;
                            std::lock_guard lock(wm);
                            workers.emplace_back([this, cfd] { serve(cfd); });
                        }
                    });
                }
                ~LoopbackShardServer() {
                    ::shutdown(listen_fd, SHUT_RDWR);
                    ::close(listen_fd);
                    if (accept_thread.joinable()) accept_thread.join();
                    for (auto& w : workers) if (w.joinable()) w.join();
                }
                std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }
                void put(const std::string& p, std::vector<std::uint8_t> d, std::string e) {
                    std::lock_guard lock(m);
                    objects[p] = {std::move(d), std::move(e)};
                }
                static void send_all(int fd, const void* buf, std::size_t n) {
                    const auto* p = static_cast<const char*>(buf);
                    while (n > 0) {
                        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
                        if (k <= 0) return;
                        p += k; n -= std::size_t(k);
                    }
                }
                void serve(int cfd) {
                    std::string req;
                    char buf[4096];
                    while (req.find("\r\n\r\n") == std::string::npos && req.size() < 65536) {
                        const ssize_t k = ::recv(cfd, buf, sizeof(buf), 0);
                        if (k <= 0) { ::close(cfd); return; }
                        req.append(buf, std::size_t(k));
                    }
                    auto trim_s = [](std::string s) {
                        while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
                        std::size_t i = 0; while (i < s.size() && s[i] == ' ') ++i;
                        return s.substr(i);
                    };
                    std::istringstream iss(req);
                    std::string rl, method, path, proto, range_hdr, if_match, line;
                    std::getline(iss, rl);
                    std::istringstream(trim_s(rl)) >> method >> path >> proto;
                    while (std::getline(iss, line)) {
                        line = trim_s(line);
                        if (line.empty()) break;
                        const auto col = line.find(':');
                        if (col == std::string::npos) continue;
                        std::string k = trim_s(line.substr(0, col));
                        for (char& ch : k) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                        const std::string v = trim_s(line.substr(col + 1));
                        if (k == "range") range_hdr = v;
                        else if (k == "if-match") if_match = v;
                    }
                    int forced = before_range ? before_range(path, range_hdr) : 0;
                    if (forced != 0) {
                        std::string r = "HTTP/1.1 " + std::to_string(forced) + " Forced\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        send_all(cfd, r.data(), r.size()); ::close(cfd); return;
                    }
                    if (path.find("/c/") != std::string::npos && !range_hdr.empty() && range_hdr.rfind("bytes=-", 0) != 0)
                        ++payload_gets;
                    Obj obj;
                    {
                        std::lock_guard lock(m);
                        auto it = objects.find(path);
                        if (it == objects.end()) {
                            const char* r404 = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            send_all(cfd, r404, std::strlen(r404)); ::close(cfd); return;
                        }
                        obj = it->second;
                    }
                    if (!if_match.empty() && if_match != obj.etag) {
                        std::string r412 = "HTTP/1.1 412 Precondition Failed\r\nETag: " + obj.etag + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        send_all(cfd, r412.data(), r412.size()); ::close(cfd); return;
                    }
                    std::size_t s = 0, e = obj.data.size() - 1;
                    int code = 200;
                    std::string extra = obj.etag.empty() ? std::string{} : ("ETag: " + obj.etag + "\r\n");
                    if (!range_hdr.empty()) {
                        code = 206;
                        const auto sp = range_hdr.substr(6);
                        if (sp[0] == '-') {
                            s = obj.data.size() - std::stoull(sp.substr(1));
                        } else {
                            const auto d = sp.find('-');
                            s = std::stoull(sp.substr(0, d));
                            e = std::stoull(sp.substr(d + 1));
                        }
                        extra += "Content-Range: bytes " + std::to_string(s) + "-" + std::to_string(e) + "/" + std::to_string(obj.data.size()) + "\r\n";
                    }
                    const std::size_t n = e - s + 1;
                    std::ostringstream hdr;
                    hdr << "HTTP/1.1 " << code << (code == 206 ? " Partial Content" : " OK") << "\r\n"
                        << extra << "Content-Length: " << n << "\r\nConnection: close\r\n\r\n";
                    const auto hs = hdr.str();
                    send_all(cfd, hs.data(), hs.size());
                    send_all(cfd, obj.data.data() + s, n);
                    ::close(cfd);
                }
            };

            auto build_shard = [](std::initializer_list<std::uint8_t> ch_vals, std::size_t n_chunks, std::size_t plane_sz) {
                const std::size_t cbytes = ch_vals.size() * plane_sz;
                std::vector<std::uint8_t> out;
                for (std::size_t c = 0; c < n_chunks; ++c)
                    for (std::uint8_t v : ch_vals)
                        out.insert(out.end(), plane_sz, v);
                std::vector<std::uint8_t> idx;
                auto push64 = [&](std::uint64_t v) { for (int i = 0; i < 8; ++i) idx.push_back(std::uint8_t((v >> (8 * i)) & 0xffu)); };
                for (std::size_t c = 0; c < n_chunks; ++c) { push64(c * cbytes); push64(cbytes); }
                const std::uint32_t crc = vcr::crc32c(idx.data(), idx.size());
                for (int i = 0; i < 4; ++i) idx.push_back(std::uint8_t((crc >> (8 * i)) & 0xffu));
                out.insert(out.end(), idx.begin(), idx.end());
                return out;
            };
            auto make_prov = [](const std::string& sp, const std::string& etag, std::uint64_t total) {
                auto p = std::make_shared<vcr::ChunkProvenance>();
                p->valid = true; p->exists = true; p->shard_path = sp; p->etag = etag; p->total = total;
                return p;
            };
            auto make_spec = [](const std::string& base, const std::string& id) {
                vcr::ArraySpec s;
                s.shape = {3, 1, 1, 8};
                s.chunks = {3, 1, 1, 4};
                s.itemsize = 1;
                s.fill = {0};
                s.separator = "/";
                s.identity = id;
                s.channel_identity = id;
                s.remote_url = base;
                s.source_root = base;
                s.source_prefix = "c/";
                s.shard_chunks = {1, 1, 1, 2};
                s.shard_index_end = true;
                s.shard_index_crc = true;
                s.threads = 2;
                return s;
            };

            // Case A: seen_prov overwrite (incompatible channel 0 = "B" + compatible channel 1 = "A" in second lookup)
            {
                LoopbackShardServer srv;
                const auto shard_a = build_shard({10, 11, 12}, 2, 4);
                srv.put("/arr/c/0/0/0/0", shard_a, "\"A\"");
                const std::string base = srv.url() + "/arr";
                const std::string sp = base + "/c/0/0/0/0";
                auto mc = std::make_shared<vcr::MemoryCache>(1 << 20);
                vcr::Array reader(make_spec(base, "prov-check1-seen"), mc);
                reader.request_channel_cache({2});
                auto policy = vcr::ChannelPolicy::for_array("prov-check1-seen");

                std::promise<void> held, release_claim, chunk1_done;
                std::atomic<bool> signaled{false};
                srv.before_range = [&](const std::string&, const std::string& rng) {
                    if (rng == "bytes=12-19" && !signaled.exchange(true)) chunk1_done.set_value();
                    return 0;
                };
                auto blocker = std::async(std::launch::async, [&] {
                    auto claim = policy->reads.acquire("prov-check1-seen|0/0/0/0");
                    claim.resolve([&] {
                        held.set_value();
                        release_claim.get_future().wait();
                        auto load = std::make_shared<vcr::ChunkLoad>();
                        load->available = false;
                        return std::shared_ptr<const vcr::ChunkLoad>(load);
                    });
                });
                held.get_future().wait();

                std::uint8_t out0[8]{}, out1[8]{};
                auto fut = std::async(std::launch::async, [&] {
                    reader.read_many({{0, 0, 0, 0}, {0, 0, 0, 4}}, {{2, 1, 1, 4}, {2, 1, 1, 4}}, {out0, out1});
                });
                chunk1_done.get_future().wait();
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                mc->put("prov-check1-seen|0/0/0/0|channel=0", std::make_shared<const vcr::Chunk>(4, 100), make_prov(sp, "\"B\"", shard_a.size()));
                mc->put("prov-check1-seen|0/0/0/0|channel=1", std::make_shared<const vcr::Chunk>(4, 11), make_prov(sp, "\"A\"", shard_a.size()));
                release_claim.set_value();
                blocker.get();

                bool rejected_mixed = false;
                try { fut.get(); } catch (const vcr::HttpRangeChanged&) { rejected_mixed = true; }
                require(rejected_mixed, "selected_span second lookup must reject incompatible channel provenance when followed by compatible channel");
            }

            // Case B: Partial second-lookup cache hit (channel 0 = "B") + remote fetch (channel 1 = "A"), plus cross-cache relabeling check
            {
                LoopbackShardServer srv;
                const auto shard_a = build_shard({10, 11, 12}, 2, 4);
                srv.put("/arr/c/0/0/0/0", shard_a, "\"A\"");
                const std::string base = srv.url() + "/arr";
                const std::string sp = base + "/c/0/0/0/0";
                auto mc1 = std::make_shared<vcr::MemoryCache>(1 << 20);
                auto mc2 = std::make_shared<vcr::MemoryCache>(1 << 20);
                vcr::Array r1(make_spec(base, "prov-check1-partial"), mc1);
                vcr::Array r2(make_spec(base, "prov-check1-partial"), mc2);
                r1.request_channel_cache({2});
                auto policy = vcr::ChannelPolicy::for_array("prov-check1-partial");

                std::promise<void> held, release_claim, ch1_remote_entered, release_ch1_remote;
                std::atomic<bool> ch1_signaled{false};
                srv.before_range = [&](const std::string&, const std::string& rng) {
                    if (rng == "bytes=4-7" && !ch1_signaled.exchange(true)) {
                        ch1_remote_entered.set_value();
                        release_ch1_remote.get_future().wait();
                    }
                    return 0;
                };
                auto blocker = std::async(std::launch::async, [&] {
                    auto claim = policy->reads.acquire("prov-check1-partial|0/0/0/0");
                    claim.resolve([&] {
                        held.set_value();
                        release_claim.get_future().wait();
                        auto load = std::make_shared<vcr::ChunkLoad>();
                        load->available = false;
                        return std::shared_ptr<const vcr::ChunkLoad>(load);
                    });
                });
                held.get_future().wait();

                std::uint8_t out0[8]{}, out1[8]{}, waiter_out[8]{};
                auto fut1 = std::async(std::launch::async, [&] {
                    r1.read_many({{0, 0, 0, 0}, {0, 0, 0, 4}}, {{2, 1, 1, 4}, {2, 1, 1, 4}}, {out0, out1});
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                // Populate ONLY channel 0 with incompatible "B"; channel 1 remains missing and goes to HTTP ("bytes=4-7")!
                mc1->put("prov-check1-partial|0/0/0/0|channel=0", std::make_shared<const vcr::Chunk>(4, 100), make_prov(sp, "\"B\"", shard_a.size()));
                release_claim.set_value();
                blocker.get();

                // r1 is now inside SingleFlight fetching channel 1 ("bytes=4-7"). Join r1's SingleFlight from r2 (separate mc2)!
                ch1_remote_entered.get_future().wait();
                auto fut2 = std::async(std::launch::async, [&] {
                    r2.read_many({{0, 0, 0, 0}}, {{2, 1, 1, 4}}, {waiter_out});
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                release_ch1_remote.set_value();

                bool r1_rejected = false, r2_rejected = false;
                try { fut1.get(); } catch (const vcr::HttpRangeChanged&) { r1_rejected = true; }
                try { fut2.get(); } catch (const vcr::HttpRangeChanged&) { r2_rejected = true; }
                require(r1_rejected, "partial second-lookup cached channel + remote channel must reject incompatible provenance");
                require(r2_rejected, "joining waiter must also reject mixed channel provenances");
                const auto mc2_c0 = mc2->get_entry("prov-check1-partial|0/0/0/0|channel=0");
                if (mc2_c0.found) {
                    require(mc2_c0.provenance && mc2_c0.provenance->etag == "\"B\"",
                        "channel 0 from rev B must never be relabeled with rev A provenance in joining cache");
                }
            }

            // Case C: Compatible during-session channel cache entries in second lookup remain usable with 0 extra HTTP fetches!
            {
                LoopbackShardServer srv;
                const auto shard_a = build_shard({10, 11, 12}, 2, 4);
                srv.put("/arr/c/0/0/0/0", shard_a, "\"A\"");
                const std::string base = srv.url() + "/arr";
                const std::string sp = base + "/c/0/0/0/0";
                auto mc = std::make_shared<vcr::MemoryCache>(1 << 20);
                vcr::Array reader(make_spec(base, "prov-check1-compat"), mc);
                reader.request_channel_cache({2});
                auto policy = vcr::ChannelPolicy::for_array("prov-check1-compat");

                std::promise<void> held, release_claim, chunk1_done;
                std::atomic<bool> signaled{false}, forbid_chunk0{false};
                srv.before_range = [&](const std::string&, const std::string& rng) {
                    if (rng == "bytes=12-19" && !signaled.exchange(true)) chunk1_done.set_value();
                    if (forbid_chunk0.load() && (rng == "bytes=0-3" || rng == "bytes=0-7")) return 403;
                    return 0;
                };
                auto blocker = std::async(std::launch::async, [&] {
                    auto claim = policy->reads.acquire("prov-check1-compat|0/0/0/0");
                    claim.resolve([&] {
                        held.set_value();
                        release_claim.get_future().wait();
                        auto load = std::make_shared<vcr::ChunkLoad>();
                        load->available = false;
                        return std::shared_ptr<const vcr::ChunkLoad>(load);
                    });
                });
                held.get_future().wait();

                std::uint8_t out0[8]{}, out1[8]{};
                auto fut = std::async(std::launch::async, [&] {
                    reader.read_many({{0, 0, 0, 0}, {0, 0, 0, 4}}, {{2, 1, 1, 4}, {2, 1, 1, 4}}, {out0, out1});
                });
                chunk1_done.get_future().wait();
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                // Populate channel 0 with COMPATIBLE "A"; forbid HTTP on channel 0 ("bytes=0-3") while allowing channel 1 ("bytes=4-7")!
                mc->put("prov-check1-compat|0/0/0/0|channel=0", std::make_shared<const vcr::Chunk>(4, 10), make_prov(sp, "\"A\"", shard_a.size()));
                forbid_chunk0.store(true);
                release_claim.set_value();
                blocker.get();

                fut.get();
                require(out0[0] == 10 && out0[4] == 11 && out1[0] == 10 && out1[4] == 11,
                    "compatible cached channel 0 + remote channel 1 must succeed without re-fetching channel 0");
            }

            // Phase 7 native regressions (B12, B14, B15, B16, B17):
            // 1) B12: a publication pending at the snapshot and renamed after it is post-snapshot from
            //    its rename on, through finalize and recovery, without touching a competing file already
            //    at the target (pre-existing).
            {
                const auto b12_root = root / "b12-visibility";
                const auto b12_dir = b12_root / "arr";
                fs::create_directories(b12_dir);
                vcr::DiskCache dc(b12_root.string(), -1);
                const std::string sp = "http://127.0.0.1:9/arr/c/0/0/0";
                auto prov_a = make_prov(sp, "\"A\"", 1024);
                auto prov_b = make_prov(sp, "\"B\"", 1024);

                // Competing writer publishes the destination before the snapshot.
                const auto dest = b12_dir / "0.0.2";
                vcr::platform::FileStat dest_st{};
                dc.write(dest.string(), reinterpret_cast<const std::uint8_t*>("AAAA"), 4, false,
                         [&](const vcr::platform::FileStat& st) { dest_st = st; });
                const auto digest_a = vcr::hash_bytes_128(reinterpret_cast<const std::uint8_t*>("AAAA"), 4);
                vcr::record_disk_provenance(b12_dir.string(), dest_st, sp, "0.0.2", false, prov_a, true, digest_a);

                // Another writer has reserved its publication (staged temporary) but not renamed it yet.
                vcr::AtomicFile staged(dest.string());
                staged.write(reinterpret_cast<const std::uint8_t*>("BBBB"), 4);
                vcr::platform::FileStat staged_st{};
                require(vcr::platform::fstat(staged.fd(), staged_st) == 0 && staged_st.inode != 0,
                        "staged temp file fstat");
                require(staged_st.inode != dest_st.inode, "temp file and destination must have distinct inodes");
                reserve_pending_row(dc.db_path(), staged_st, dest.string(), staged.temporary_path());

                const auto snap = read_snapshot(b12_dir, dc.db_path());
                require(snap.pending_unseen.size() == 1 && snap.preexisting_inflight.empty(),
                        "pending publication not yet at its target at the snapshot");
                require(!vcr::disk_entry_published_after(b12_dir.string(), dest_st, sp, "0.0.2", false, snap),
                        "a pending competing writer must not make the pre-existing file post-snapshot");
                require(vcr::disk_entry_published_after(b12_dir.string(), staged_st, sp, "0.0.2", false, snap),
                        "the pending identity is post-snapshot as soon as it is visible");

                vcr::platform::FileStat pub_st{};
                require(staged.publish(false, &pub_st), "staged publish");
                require(vcr::disk_entry_published_after(b12_dir.string(), pub_st, sp, "0.0.2", false, snap),
                        "renamed after the snapshot, before finalize: post-snapshot");
                // Recovery (any DiskCache opening this root) finalizes it: still after the snapshot.
                { vcr::DiskCache recovered(b12_root.string(), -1); }
                require(log_number(dc.db_path(), "SELECT COUNT(*) FROM pub_inodes WHERE pub_seq=0") == 0,
                        "recovery finalized the pending row whose file is at its target");
                require(vcr::disk_entry_published_after(b12_dir.string(), pub_st, sp, "0.0.2", false, snap),
                        "finalized after the snapshot: post-snapshot");
                const auto later = read_snapshot(b12_dir, dc.db_path());
                require(!vcr::disk_entry_published_after(b12_dir.string(), pub_st, sp, "0.0.2", false, later),
                        "a later snapshot sees the finalized file as pre-existing");
                const auto digest_b = vcr::hash_bytes_128(reinterpret_cast<const std::uint8_t*>("BBBB"), 4);
                vcr::record_disk_provenance(b12_dir.string(), pub_st, sp, "0.0.2", false, prov_b, true, digest_b);
                auto got = vcr::lookup_disk_provenance(b12_dir.string(), pub_st, sp, "0.0.2", false, &digest_b);
                require(got && got->etag == "\"B\"", "post-snapshot file must resolve to rev B provenance");

                // 1b) L2 bucket cap keeps its eviction watermark (format compatibility).
                const auto b12_evict_dir = root / "b12-evict";
                fs::create_directories(b12_evict_dir);
                const auto evict_sid = vcr::persisted_shard_id(sp);
                auto bucket_of_key = [&](const std::string& ck) -> std::size_t {
                    std::vector<std::uint8_t> buf;
                    buf.insert(buf.end(), evict_sid.begin(), evict_sid.end());
                    buf.push_back(0);
                    buf.insert(buf.end(), ck.begin(), ck.end());
                    buf.push_back(0);
                    return static_cast<std::size_t>(vcr::hash_bytes_128(buf.data(), buf.size())[0] & 0xFFu);
                };
                std::vector<std::string> same_bucket_keys;
                for (int cand = 0; same_bucket_keys.size() < 132; ++cand) {
                    std::string ck = "ev_" + std::to_string(cand);
                    if (bucket_of_key(ck) == 0)
                        same_bucket_keys.push_back(std::move(ck));
                }
                const std::int64_t ev_snap_ns = 1'000'000'000LL;
                vcr::platform::FileStat first_ev_st{};
                for (std::size_t i = 0; i < same_bucket_keys.size(); ++i) {
                    vcr::platform::FileStat est{};
                    est.device = 77;
                    est.inode = 900000 + i;
                    est.size = 4;
                    est.modified = {0, 995'000'000};
                    est.changed = {0, 995'000'000};
                    if (i == 0) first_ev_st = est;
                    vcr::DiskProvenanceStore::record(
                        b12_evict_dir.string(), est, sp, same_bucket_keys[i], false, prov_b,
                        true, digest_b, ev_snap_ns + static_cast<std::int64_t>(i + 10));
                }
                const auto ev_meta = vcr::DiskProvenanceStore::lookup_with_time(
                    b12_evict_dir.string(), first_ev_st, sp, same_bucket_keys[0], false, &digest_b);
                require(!ev_meta.provenance, "oldest entry beyond 128-entry bucket cap must be evicted");
                require(ev_meta.bucket_evicted_max_published_ns > ev_snap_ns,
                        "L2 bucket must persist evicted_max_published_ns watermark");
            }

            // 2) B14: SHA-256 shard identity, zero query token persistence, V1/V2 invalidation, redactLocation.
            {
                const auto b14_dir = root / "b14-privacy";
                fs::create_directories(b14_dir);
                const std::string token1 = "SYNTH_SECRET_NATIVE_ALPHA_111";
                const std::string token2 = "SYNTH_SECRET_NATIVE_BETA_222";
                const std::string sp1 = "https://user:pass@example.invalid/arr/c/0/0/0?sig=" + token1 + "#frag";
                const std::string sp2 = "https://user:pass@example.invalid/arr/c/0/0/0?sig=" + token2;
                require(vcr::redactLocation(sp1) == "https://example.invalid/arr/c/0/0/0", "redactLocation strips userinfo/query/fragment");
                require(vcr::persisted_shard_id(sp1) != vcr::persisted_shard_id(sp2), "distinct query tokens must produce distinct ShardIds");

                const auto chunk_file = b14_dir / "0.0.0";
                vcr::platform::FileStat st{};
                vcr::atomic_write(chunk_file.string(), reinterpret_cast<const std::uint8_t*>("DATA"), 4,
                                  [&](const vcr::platform::FileStat& s) { st = s; });
                const auto dg = vcr::hash_bytes_128(reinterpret_cast<const std::uint8_t*>("DATA"), 4);
                auto p1 = make_prov(sp1, "\"Q1\"", 512);
                vcr::DiskProvenanceStore::record(b14_dir.string(), st, sp1, "0.0.0", false, p1, true, dg);

                // Verify byte-for-byte absence of synthetic tokens and userinfo across .vc_reader_prov.
                const auto prov_dir = b14_dir / ".vc_reader_prov";
                require(fs::is_directory(prov_dir), "V3 provenance dir created");
                int bin_count = 0;
                for (const auto& ent : fs::recursive_directory_iterator(prov_dir)) {
                    require(ent.path().filename().string().find(token1) == std::string::npos, "no token in filename");
                    if (!ent.is_regular_file()) continue;
                    std::ifstream in(ent.path(), std::ios::binary);
                    std::string raw((std::istreambuf_iterator<char>(in)), {});
                    require(raw.find(token1) == std::string::npos, "no token1 in provenance artifact");
                    require(raw.find("user:pass") == std::string::npos, "no userinfo in provenance artifact");
                    if (ent.path().extension() == ".bin") {
                        require(raw.size() >= 8 && raw.compare(0, 8, "VCRPROV3") == 0, "bucket must use VCRPROV3 magic");
                        ++bin_count;
                    }
                }
                require(bin_count == 1, "expected 1 V3 bucket file");
                // Same query matches; distinct query is isolated!
                auto hit1 = vcr::DiskProvenanceStore::lookup(b14_dir.string(), st, sp1, "0.0.0", false, &dg);
                auto hit2 = vcr::DiskProvenanceStore::lookup(b14_dir.string(), st, sp2, "0.0.0", false, &dg);
                require(hit1 && hit1->etag == "\"Q1\"" && hit1->shard_path == sp1, "matching query resolves provenance");
                require(!hit2, "distinct query resource must not match provenance");

                // Overwrite bucket with legacy VCRPROV2 magic -> must be invalidated on read and replaced with V3 on write!
                for (const auto& ent : fs::directory_iterator(prov_dir)) {
                    if (ent.path().extension() == ".bin") {
                        static constexpr char kLegacyV2[] = "VCRPROV2\x01\x00\x00\x00legacy-raw-url?sig=OLD_TOKEN";
                        std::ofstream out(ent.path(), std::ios::binary | std::ios::trunc);
                        out.write(kLegacyV2, static_cast<std::streamsize>(sizeof(kLegacyV2) - 1));
                    }
                }
                require(!vcr::DiskProvenanceStore::lookup(b14_dir.string(), st, sp1, "0.0.0", false, &dg),
                        "legacy VCRPROV2 bucket must be invalidated on read");
                vcr::DiskProvenanceStore::record(b14_dir.string(), st, sp1, "0.0.0", false, p1, true, dg);
                for (const auto& ent : fs::directory_iterator(prov_dir)) {
                    if (ent.path().extension() == ".bin") {
                        std::ifstream in(ent.path(), std::ios::binary);
                        std::string raw((std::istreambuf_iterator<char>(in)), {});
                        require(raw.compare(0, 8, "VCRPROV3") == 0 && raw.find("OLD_TOKEN") == std::string::npos,
                                "next write must replace legacy V2 bucket cleanly with V3");
                    }
                }
            }

            // 3) B15: DiskProvenanceStore honors free-space policy for creation and replacement overhead.
            {
                const auto b15_dir = root / "b15-space";
                fs::create_directories(b15_dir);
                const std::string sp = "http://127.0.0.1:9/b15/c/0/0/0";
                vcr::platform::FileStat st{};
                vcr::atomic_write((b15_dir / "0.0.0.missing").string(), nullptr, 0,
                                  [&](const vcr::platform::FileStat& s) { st = s; });
                auto prov = make_prov(sp, "\"FS\"", 512);
                // Deny all writes: must not even create .vc_reader_prov directory!
                vcr::DiskProvenanceStore::record(b15_dir.string(), st, sp, "0.0.0", true, prov, false, {0, 0}, 0,
                                                 [](std::size_t) { return false; });
                require(!fs::exists(b15_dir / ".vc_reader_prov"), "denied free-space check must not create provenance dir");

                // Allow creation (1 record), then set tight limit allowing min_bucket_bytes but refusing replacement size.
                vcr::DiskProvenanceStore::record(b15_dir.string(), st, sp, "0.0.0", true, prov, false, {0, 0}, 0,
                                                 [](std::size_t) { return true; });
                fs::path bin_file;
                for (const auto& ent : fs::directory_iterator(b15_dir / ".vc_reader_prov"))
                    if (ent.path().extension() == ".bin") bin_file = ent.path();
                require(!bin_file.empty() && fs::file_size(bin_file) > 0, "bucket created when space allowed");
                const auto sz_before = fs::file_size(bin_file);
                vcr::DiskProvenanceStore::record(b15_dir.string(), st, sp, "0.0.0", true,
                                                 make_prov(sp, "\"FS-NEW-LONGER-ETAG-VALUE\"", 1024),
                                                 false, {0, 0}, 0,
                                                 [&](std::size_t needed) { return needed <= sz_before; });
                require(fs::file_size(bin_file) == sz_before, "existing bucket untouched when replacement exceeds free-space floor");
                for (const auto& ent : fs::recursive_directory_iterator(b15_dir / ".vc_reader_prov"))
                    require(ent.path().filename().string().find(".tmp.") == std::string::npos, "no temp files left behind");
            }

            // 4) B16: Fork while parent holds provenance bucket flock -> child closes inherited lock fd without releasing parent lock.
            {
                const auto b16_dir = root / "b16-fork";
                fs::create_directories(b16_dir);
                const std::string sp = "http://127.0.0.1:9/b16/c/0/0/0";
                vcr::platform::FileStat st{};
                vcr::atomic_write((b16_dir / "0.0.0").string(), reinterpret_cast<const std::uint8_t*>("FORK"), 4,
                                  [&](const vcr::platform::FileStat& s) { st = s; });
                const auto dg = vcr::hash_bytes_128(reinterpret_cast<const std::uint8_t*>("FORK"), 4);
                auto prov = make_prov(sp, "\"FK\"", 512);
                // Seed bucket so lock path exists.
                vcr::DiskProvenanceStore::record(b16_dir.string(), st, sp, "0.0.0", false, prov, true, dg);
                fs::path lock_file;
                for (const auto& ent : fs::directory_iterator(b16_dir / ".vc_reader_prov"))
                    if (ent.path().extension() == ".lock") lock_file = ent.path();
                require(!lock_file.empty(), "provenance lock file exists");

                // Hold flock from a separate child blocker so parent writer blocks INSIDE flock(lfd, LOCK_EX) with active_lock_fds populated!
                int blk_ready[2], blk_go[2];
                require(::pipe(blk_ready) == 0 && ::pipe(blk_go) == 0, "pipes");
                const pid_t blocker_pid = ::fork();
                require(blocker_pid >= 0, "fork blocker");
                if (blocker_pid == 0) {
                    ::close(blk_ready[0]); ::close(blk_go[1]);
                    const int bfd = vcr::platform::open_file(lock_file, O_RDWR | O_CREAT, 0644);
                    if (bfd < 0 || vcr::platform::lock_exclusive(bfd, true) != 0) _exit(2);
                    char ok = '1';
                    if (::write(blk_ready[1], &ok, 1) != 1) _exit(3);
                    char g = 0;
                    const ssize_t rr = ::read(blk_go[0], &g, 1);
                    (void)rr;
                    ::close(bfd);
                    _exit(0);
                }
                ::close(blk_ready[1]); ::close(blk_go[0]);
                char ok = 0;
                require(::read(blk_ready[0], &ok, 1) == 1, "blocker locked");
                ::close(blk_ready[0]);

                // Start parent thread writing provenance -> opens lock_file and blocks on flock(LOCK_EX).
                std::atomic<bool> parent_writer_done{false};
                std::thread parent_writer([&] {
                    vcr::DiskProvenanceStore::record(b16_dir.string(), st, sp, "0.0.0", false, prov, true, dg);
                    parent_writer_done.store(true);
                });
                // Deterministically wait until parent_writer has opened lock_file (visible in /proc/self/fd on Linux).
                bool opened = false;
                for (int tries = 0; tries < 500 && !opened; ++tries) {
                    if (fs::exists("/proc/self/fd")) {
                        for (const auto& fdent : fs::directory_iterator("/proc/self/fd")) {
                            std::error_code ec;
                            const auto target = fs::read_symlink(fdent.path(), ec);
                            if (!ec && target == lock_file) { opened = true; break; }
                        }
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        opened = true;
                    }
                    if (!opened) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                require(opened, "parent writer opened lock_file");

                int child_go[2];
                require(::pipe(child_go) == 0, "child_go pipe");
                const pid_t worker_pid = ::fork();
                require(worker_pid >= 0, "fork worker");
                if (worker_pid == 0) {
                    alarm(5);
                    ::close(blk_go[1]);
                    ::close(child_go[1]);
                    // Verify ZERO inherited .vc_reader_prov/*.lock descriptors in child!
                    if (fs::exists("/proc/self/fd")) {
                        for (const auto& fdent : fs::directory_iterator("/proc/self/fd")) {
                            std::error_code ec;
                            const auto target = fs::read_symlink(fdent.path(), ec);
                            if (!ec && target == lock_file) _exit(10);
                        }
                    }
                    char go_byte = 0;
                    if (::read(child_go[0], &go_byte, 1) != 1) _exit(11);
                    ::close(child_go[0]);
                    // Parent has finished and released lock; child MUST acquire lock and complete immediately!
                    vcr::DiskProvenanceStore::record(b16_dir.string(), st, sp, "0.0.0", false, prov, true, dg);
                    auto got = vcr::DiskProvenanceStore::lookup(b16_dir.string(), st, sp, "0.0.0", false, &dg);
                    _exit((got && got->etag == "\"FK\"") ? 0 : 12);
                }
                ::close(child_go[0]);
                // Release blocker -> parent_writer acquires flock, completes write, closes fd.
                char g = 'g';
                require(::write(blk_go[1], &g, 1) == 1, "release blocker");
                ::close(blk_go[1]);
                int bstatus = 0;
                while (::waitpid(blocker_pid, &bstatus, 0) < 0 && errno == EINTR) {}
                parent_writer.join();
                require(parent_writer_done.load(), "parent writer finished");

                // Signal worker child and verify bounded completion!
                require(::write(child_go[1], &g, 1) == 1, "signal worker child");
                ::close(child_go[1]);
                int wstatus = 0;
                while (::waitpid(worker_pid, &wstatus, 0) < 0 && errno == EINTR) {}
                require(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
                        "forked child must close inherited flock fd and finish provenance publication");
            }

            // 5) B17: Joined failure on periodic no-ETag revalidation boundary (no hang, no stampede).
            {
                LoopbackShardServer srv;
                const std::size_t n_chunks = 24;
                const auto shard_body = build_shard({7}, n_chunks, 4);
                srv.put("/b17/c/0/0/0/0", shard_body, ""); // empty ETag -> no-ETag path!
                std::atomic<int> suffix_calls{0};
                srv.before_range = [&](const std::string& p, const std::string& rng) -> int {
                    if (p == "/b17/c/0/0/0/0" && rng.rfind("bytes=-", 0) == 0) {
                        const int call = ++suffix_calls;
                        if (call >= 2) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(40));
                            return 500;
                        }
                    }
                    return 0;
                };
                vcr::ArraySpec spec;
                spec.shape = {1, 1, 1, static_cast<std::int64_t>(n_chunks * 4)};
                spec.chunks = {1, 1, 1, 4};
                spec.itemsize = 1;
                spec.fill = {0};
                spec.separator = "/";
                spec.identity = "b17-native-joined-fail";
                spec.channel_identity = "b17-native-joined-fail";
                spec.remote_url = srv.url() + "/b17";
                spec.source_root = spec.remote_url;
                spec.source_prefix = "c/";
                spec.shard_chunks = {1, 1, 1, static_cast<std::int64_t>(n_chunks)};
                spec.shard_index_end = true;
                spec.shard_index_crc = true;
                spec.threads = 4;
                spec.http.connections = 4;
                spec.http.retries = 0;
                // Force non-batched path via cancelable read_many (pass cancel flag)!
                vcr::Array reader(spec, nullptr);
                std::vector<vcr::Index> starts, sizes;
                std::vector<std::uint8_t> out(n_chunks, 0);
                std::vector<std::uint8_t*> ptrs;
                for (std::size_t i = 0; i < n_chunks; ++i) {
                    starts.push_back({0, 0, 0, static_cast<std::int64_t>(i * 4)});
                    sizes.push_back({1, 1, 1, 1});
                    ptrs.push_back(&out[i]);
                }
                std::atomic<bool> cancel{false};
                bool failed = false;
                try {
                    reader.read_many(starts, sizes, ptrs, nullptr, false, &cancel);
                } catch (const std::exception&) {
                    failed = true;
                }
                require(failed, "HTTP 500 on periodic boundary must propagate error to caller and waiters");
                require(suffix_calls.load() == 2, "failed periodic boundary must share exactly 1 suffix request across 4 threads");

                // 5b) B17 cancellation: cancel set while workers share a periodic boundary revalidation.
                std::atomic<bool> cancel_flag{false};
                std::atomic<int> cancel_suffix_calls{0};
                srv.before_range = [&](const std::string& p, const std::string& rng) -> int {
                    if (p == "/b17/c/0/0/0/0" && rng.rfind("bytes=-", 0) == 0) {
                        const int call = ++cancel_suffix_calls;
                        if (call == 2) {
                            cancel_flag.store(true, std::memory_order_release);
                            std::this_thread::sleep_for(std::chrono::milliseconds(40));
                        }
                    }
                    return 0;
                };
                vcr::Array cancel_reader(spec, nullptr);
                bool cancelled = false;
                try {
                    cancel_reader.read_many(starts, sizes, ptrs, nullptr, false, &cancel_flag);
                } catch (const vcr::Cancelled&) {
                    cancelled = true;
                }
                require(cancelled, "cancel set during periodic boundary revalidation must throw Cancelled without hanging");
                require(cancel_suffix_calls.load() <= 2, "cancelled periodic boundary must not spawn extra suffix requests");
            }

            // Phase 8 native deterministic barrier regressions (B18-A, B18-B, B19):
            // P8-1) B18-A: a file whose rename happened before the read began stays pre-existing (0 HTTP
            //       requests under HTTP 403) in slab & mmap modes while its finalize is still pending,
            //       and after it commits; a publication renamed after the snapshot stays post-snapshot.
            {
                const auto p8a_root = root / "p8-b18a";
                const auto p8a_layer = p8a_root / "arr";
                fs::create_directories(p8a_layer);
                vcr::DiskCache dc(p8a_root.string(), 64LL << 20);

                LoopbackShardServer srv;
                const auto shard_a = build_shard({11, 12, 13, 14}, 1, 4);
                srv.put("/p8a/c/0/0/0/0", shard_a, "\"revA\"");
                const std::string base = srv.url() + "/p8a";
                const std::string sp = base + "/c/0/0/0/0";
                auto prov_a = make_prov(sp, "\"revA\"", shard_a.size());

                // Seed chunk 0/0/0/0 = 11 cleanly.
                const std::array<std::uint8_t, 4> c0_bytes{11, 11, 11, 11};
                const auto c0_path = (p8a_layer / "0/0/0/0").string();
                dc.write_published(c0_path, c0_bytes.data(), c0_bytes.size(), false,
                    [&](const vcr::PublishInfo& info) {
                        const auto dg = vcr::hash_bytes_128(c0_bytes.data(), c0_bytes.size());
                        vcr::record_disk_provenance(p8a_layer.string(), c0_path, info, sp, "0/0/0/0", false, prov_a, true, dg);
                    });

                // Chunk 0/0/0/3 = 14 reserved and renamed, its finalize (and provenance) still pending.
                const std::array<std::uint8_t, 4> c3_bytes{14, 14, 14, 14};
                const auto c3_path = (p8a_layer / "0/0/0/3").string();
                vcr::platform::FileStat c3_st{};
                {
                    vcr::AtomicFile staged(c3_path);
                    staged.write(c3_bytes.data(), c3_bytes.size());
                    vcr::platform::FileStat pre{};
                    require(vcr::platform::fstat(staged.fd(), pre) == 0, "staged fstat");
                    reserve_pending_row(dc.db_path(), pre, c3_path, staged.temporary_path());
                    require(staged.publish(false, &c3_st), "staged publish");
                }

                std::atomic<int> denied_reqs{0};
                srv.before_range = [&](const std::string&, const std::string&) {
                    ++denied_reqs;
                    return 403;
                };
                for (const char* mode : {"slab", "mmap"}) {
                    vcr::ArraySpec spec;
                    spec.shape = {1, 1, 1, 16};
                    spec.chunks = {1, 1, 1, 4};
                    spec.itemsize = 1;
                    spec.fill = {0};
                    spec.separator = "/";
                    spec.identity = std::string("p8-b18a-") + mode;
                    spec.channel_identity = spec.identity;
                    spec.remote_url = base;
                    spec.source_root = base;
                    spec.source_prefix = "c/";
                    spec.shard_chunks = {1, 1, 1, 16};
                    spec.shard_index_end = true;
                    spec.shard_index_crc = true;
                    spec.read_mode = mode;
                    spec.threads = 1;
                    spec.layers.push_back(vcr::LayerSpec{"decoded", p8a_layer.string(), "", "", false});
                    vcr::Array reader(spec, nullptr);  // finds the layer's log; opens no DiskCache
                    std::uint8_t out0[4]{}, out3[4]{};
                    reader.read_many({{0, 0, 0, 0}, {0, 0, 0, 12}}, {{1, 1, 1, 4}, {1, 1, 1, 4}}, {out0, out3});
                    require(out0[0] == 11 && out3[0] == 14, "B18-A reader must return [11, 14] while finalize is pending");
                    require(denied_reqs.load() == 0, "B18-A must make zero remote requests under HTTP 403");
                }
                // Snapshot taken while pending, finalize (recovery) commits before the file is opened.
                const auto snap_before_cb = read_snapshot(p8a_layer, dc.db_path());
                require(snap_before_cb.preexisting_inflight.size() == 1, "renamed pending file seen at the snapshot");
                { vcr::DiskCache recovered(p8a_root.string(), -1); }
                require(!vcr::disk_entry_published_after(p8a_layer.string(), c3_st, sp, "0/0/0/3", false, snap_before_cb),
                        "B18-A already-visible file must stay pre-existing after its delayed finalize");

                // Contrast with B12: staged file NOT YET renamed at the snapshot is post-snapshot.
                const auto c2_path = (p8a_layer / "0/0/0/2").string();
                const std::array<std::uint8_t, 4> c2_bytes{13, 13, 13, 13};
                vcr::AtomicFile staged(c2_path);
                staged.write(c2_bytes.data(), c2_bytes.size());
                vcr::platform::FileStat pre_st{};
                require(vcr::platform::fstat(staged.fd(), pre_st) == 0, "staged fstat");
                reserve_pending_row(dc.db_path(), pre_st, c2_path, staged.temporary_path());
                const auto snap_pre_rename = read_snapshot(p8a_layer, dc.db_path());
                vcr::PublishInfo c2_pub{};
                require(staged.publish(false, &c2_pub.stat, &c2_pub.rename_ns), "staged publish");
                require(vcr::disk_entry_published_after(p8a_layer.string(), c2_pub.stat, sp, "0/0/0/2", false, snap_pre_rename),
                        "B12 file renamed AFTER the snapshot is post-snapshot while finalize is pending");
                { vcr::DiskCache recovered(p8a_root.string(), -1); }
                require(vcr::disk_entry_published_after(p8a_layer.string(), c2_pub.stat, sp, "0/0/0/2", false, snap_pre_rename),
                        "B12 file renamed AFTER the snapshot stays post-snapshot after finalize");

                // B18-A for missing markers: marker visible while its finalize is pending is pre-existing.
                const auto m1_path = (p8a_layer / "0/0/0/1.missing").string();
                {
                    vcr::AtomicFile mstaged(m1_path);
                    vcr::platform::FileStat pre{};
                    require(vcr::platform::fstat(mstaged.fd(), pre) == 0, "staged marker fstat");
                    reserve_pending_row(dc.db_path(), pre, m1_path, mstaged.temporary_path());
                    require(mstaged.publish(false, &pre), "staged marker publish");
                }
                {
                    vcr::ArraySpec spec;
                    spec.shape = {1, 1, 1, 16};
                    spec.chunks = {1, 1, 1, 4};
                    spec.itemsize = 1;
                    spec.fill = {253};
                    spec.separator = "/";
                    spec.identity = "p8-b18a-missing";
                    spec.channel_identity = spec.identity;
                    spec.remote_url = base;
                    spec.source_root = base;
                    spec.source_prefix = "c/";
                    spec.shard_chunks = {1, 1, 1, 16};
                    spec.shard_index_end = true;
                    spec.shard_index_crc = true;
                    spec.read_mode = "slab";
                    spec.threads = 1;
                    spec.layers.push_back(vcr::LayerSpec{"decoded", p8a_layer.string(), "", "", false});
                    vcr::Array reader(spec, nullptr);
                    std::uint8_t out0[4]{}, out1[4]{};
                    reader.read_many({{0, 0, 0, 0}, {0, 0, 0, 4}}, {{1, 1, 1, 4}, {1, 1, 1, 4}}, {out0, out1});
                    require(out0[0] == 11 && out1[0] == 253, "B18-A visible missing marker must return fill without HTTP");
                    require(denied_reqs.load() == 0, "B18-A visible missing marker must issue zero remote requests");
                }
            }

            // P8-2) B18-B: SQLite monotonic publication log across independent handles/processes,
            //       delayed callbacks after snapshot, simultaneous pre-existing + post-snapshot,
            //       backward clock step immunity, reconcile() preservation, and multi-directory caches.
            {
                const auto p8b_root = root / "p8-b18b";
                const auto p8b_layer = p8b_root / "arr";
                fs::create_directories(p8b_layer);
                vcr::DiskCache dc_w1(p8b_root.string(), 64LL << 20);
                vcr::DiskCache dc_w2(p8b_root.string(), 64LL << 20);
                auto ro_pub = std::make_shared<vcr::SqlitePubReader>(dc_w1.db_path());

                const std::string sp = "http://127.0.0.1:9/p8b/c/0/0/0/0";
                auto prov_a = make_prov(sp, "\"revA\"", 512);
                auto prov_b = make_prov(sp, "\"revB\"", 512);

                const std::array<std::uint8_t, 4> b1{12, 12, 12, 12};
                const std::array<std::uint8_t, 4> b2{103, 103, 103, 103};
                const std::array<std::uint8_t, 4> b3{104, 104, 104, 104};
                const auto p1 = (p8b_layer / "0/0/0/1").string();
                const auto p2 = (p8b_layer / "0/0/0/2").string();
                const auto p3 = (p8b_layer / "0/0/0/3").string();

                // Writers 1 (rev A) and 2 (rev B) commit SQLite BEFORE reader snapshot, holding L2 callbacks!
                vcr::PublishInfo info1{}, info2{};
                dc_w1.write_published(p1, b1.data(), b1.size(), false, [&](const vcr::PublishInfo& i) { info1 = i; });
                dc_w2.write_published(p2, b2.data(), b2.size(), false, [&](const vcr::PublishInfo& i) { info2 = i; });
                require(info1.pub_epoch_id != 0 && info1.pub_epoch_id == info2.pub_epoch_id, "shared SQLite pub_epoch_id");
                require(info2.pub_seq == info1.pub_seq + 1, "monotonic SQLite pub_seq");

                // Reader captures snapshot AFTER both commits, BEFORE delayed callbacks run!
                const auto snap_state = ro_pub->read_state();
                require(snap_state.valid && snap_state.seq == info2.pub_seq, "SqlitePubReader sees committed pub_seq");
                vcr::DiskVisibilitySnapshot snap;
                snap.start_realtime_ns = vcr::current_realtime_ns();
                vcr::DiskLayerSnapshot lsnap;
                lsnap.layer_root = p8b_layer.string();
                lsnap.has_sqlite = true;
                lsnap.sqlite_epoch_id = snap_state.epoch_id;
                lsnap.sqlite_start_seq = snap_state.seq;
                lsnap.check_sqlite = [ro_pub](const vcr::platform::FileStat& fst, std::uint64_t ep, std::uint64_t seq,
                                              bool force_lk, bool& ev, bool& unch) {
                    return ro_pub->check_published_after(fst, ep, seq, force_lk, ev, unch);
                };
                snap.layers.push_back(lsnap);

                // Delayed L2 callbacks run strictly AFTER snapshot (simulate another process by writing L2 directly,
                // skipping local L1!) with a deliberately LATER timestamp (+5 seconds!) to prove callback time is ignored!
                const std::int64_t future_cb_ns = snap.start_realtime_ns + 5'000'000'000LL;
                const auto dg1 = vcr::hash_bytes_128(b1.data(), b1.size());
                const auto dg2 = vcr::hash_bytes_128(b2.data(), b2.size());
                vcr::DiskProvenanceStore::record(p8b_layer.string(), info1.stat, sp, "0/0/0/1", false, prov_a, true, dg1,
                                                 future_cb_ns, {}, p1, info1.pub_epoch_id, info1.pub_seq);
                vcr::DiskProvenanceStore::record(p8b_layer.string(), info2.stat, sp, "0/0/0/2", false, prov_b, true, dg2,
                                                 future_cb_ns, {}, p2, info2.pub_epoch_id, info2.pub_seq);

                // BOTH pre-existing chunks MUST classify as pre-existing even with future callback timestamps!
                require(!vcr::disk_entry_published_after(p8b_layer.string(), info1.stat, sp, "0/0/0/1", false, snap),
                        "B18-B chunk 1 committed before snapshot must stay pre-existing");
                require(!vcr::disk_entry_published_after(p8b_layer.string(), info2.stat, sp, "0/0/0/2", false, snap),
                        "B18-B chunk 2 committed before snapshot must stay pre-existing");

                // Backward wall-clock jump immunity: snapshot realtime 60s BEFORE file ctime still classifies pre-existing!
                auto backward_clock_snap = snap;
                backward_clock_snap.start_realtime_ns -= 60'000'000'000LL;
                require(!vcr::disk_entry_published_after(p8b_layer.string(), info1.stat, sp, "0/0/0/1", false, backward_clock_snap),
                        "B18-B SQLite pub_seq must survive backward wall-clock jump");

                // Now publish chunk 3 AFTER snapshot (simulate another process: SQLite committed, L2 pending AND L2 written)!
                vcr::PublishInfo info3{};
                dc_w2.write_published(p3, b3.data(), b3.size(), false, [&](const vcr::PublishInfo& i) { info3 = i; });
                require(info3.pub_seq > snap_state.seq, "chunk 3 pub_seq > snapshot");
                // Even BEFORE L2 callback runs, SQLite pub_inodes classifies chunk 3 as post-snapshot,
                // while chunks 1 & 2 STILL classify as pre-existing!
                require(vcr::disk_entry_published_after(p8b_layer.string(), info3.stat, sp, "0/0/0/3", false, snap),
                        "post-snapshot SQLite publication must classify as published_after even before L2 callback");
                require(!vcr::disk_entry_published_after(p8b_layer.string(), info1.stat, sp, "0/0/0/1", false, snap),
                        "pre-existing chunk 1 must remain pre-existing after another writer commits chunk 3");
                // Also after L2 callback runs for chunk 3:
                const auto dg3 = vcr::hash_bytes_128(b3.data(), b3.size());
                vcr::DiskProvenanceStore::record(p8b_layer.string(), info3.stat, sp, "0/0/0/3", false, prov_b, true, dg3,
                                                 info3.rename_ns, {}, p3, info3.pub_epoch_id, info3.pub_seq);
                require(vcr::disk_entry_published_after(p8b_layer.string(), info3.stat, sp, "0/0/0/3", false, snap),
                        "post-snapshot SQLite publication must remain published_after after L2 callback");

                // Missing marker published via DiskCache::write_missing before vs after snapshot + reconcile() monotonicity!
                const auto m_pre = (p8b_layer / "0/0/0/4.missing").string();
                const auto m_post = (p8b_layer / "0/0/0/5.missing").string();
                vcr::PublishInfo minfo_pre{}, minfo_post{};
                dc_w1.write_missing(m_pre, [&](const vcr::PublishInfo& i) { minfo_pre = i; });
                const auto pre_reconcile_seq = ro_pub->read_state().seq;
                // Trigger reconcile() via set_max_bytes -> pub_state.seq MUST NOT reset!
                dc_w1.set_max_bytes(32LL << 20);
                const auto post_reconcile_state = ro_pub->read_state();
                require(post_reconcile_state.valid && post_reconcile_state.seq >= pre_reconcile_seq &&
                        post_reconcile_state.epoch_id == snap_state.epoch_id,
                        "DiskCache reconcile() must never reset pub_state.seq or pub_epoch_id");
                lsnap.sqlite_start_seq = post_reconcile_state.seq;
                snap.layers[0] = lsnap;
                dc_w2.write_missing(m_post, [&](const vcr::PublishInfo& i) { minfo_post = i; });
                require(!vcr::disk_entry_published_after(p8b_layer.string(), minfo_pre.stat, sp, "0/0/0/4", true, snap),
                        "missing marker committed before snapshot must classify as pre-existing");
                require(vcr::disk_entry_published_after(p8b_layer.string(), minfo_post.stat, sp, "0/0/0/5", true, snap),
                        "missing marker committed after snapshot must classify as post-snapshot");
            }

            // P8-3) B19: Stale, reordered, and repeated replacement callbacks must NEVER erase or overwrite
            //       the surviving file's provenance (same bytes/ETag, different bytes/ETag, missing markers,
            //       evicted/unlinked files, and concurrent multi-thread stress!).
            {
                const auto p8c_root = root / "p8-b19";
                const auto p8c_layer = p8c_root / "arr";
                fs::create_directories(p8c_layer);
                vcr::DiskCache dc_a(p8c_root.string(), 64LL << 20);
                vcr::DiskCache dc_b(p8c_root.string(), 64LL << 20);

                const std::string sp = "http://127.0.0.1:9/p8c/c/0/0/0/0";
                auto prov_e1 = make_prov(sp, "\"E1\"", 512);
                auto prov_e2 = make_prov(sp, "\"E2\"", 512);

                // 3a) Official B19: identical bytes & identical ETag; A pauses callback, B replaces & records, A resumes!
                const auto target_same = (p8c_layer / "0/0/0/1").string();
                const std::array<std::uint8_t, 4> same_bytes{42, 42, 42, 42};
                const auto dg_same = vcr::hash_bytes_128(same_bytes.data(), same_bytes.size());
                std::promise<void> a_committed, resume_a;
                vcr::PublishInfo info_a{}, info_b{};
                auto fut_a = std::async(std::launch::async, [&] {
                    dc_a.write_published(target_same, same_bytes.data(), same_bytes.size(), false,
                        [&](const vcr::PublishInfo& info) {
                            info_a = info;
                            a_committed.set_value();
                            resume_a.get_future().wait();
                            vcr::DiskProvenanceStore::record(p8c_layer.string(), info.stat, sp, "0/0/0/1", false,
                                                             prov_e1, true, dg_same, info.rename_ns, {},
                                                             target_same, info.pub_epoch_id, info.pub_seq);
                        });
                });
                a_committed.get_future().wait();
                dc_b.write_published(target_same, same_bytes.data(), same_bytes.size(), false,
                    [&](const vcr::PublishInfo& info) {
                        info_b = info;
                        vcr::DiskProvenanceStore::record(p8c_layer.string(), info.stat, sp, "0/0/0/1", false,
                                                         prov_e1, true, dg_same, info.rename_ns, {},
                                                         target_same, info.pub_epoch_id, info.pub_seq);
                    });
                require(info_b.stat.inode != info_a.stat.inode, "B must replace A with a distinct inode");
                resume_a.set_value();
                fut_a.get();

                // Verify surviving file on disk (inode B) STILL has verifiable L2 provenance!
                auto got_b = vcr::DiskProvenanceStore::lookup(p8c_layer.string(), info_b.stat, sp, "0/0/0/1", false, &dg_same);
                require(got_b && got_b->valid && got_b->etag == "\"E1\"",
                        "B19: delayed writer A callback must NOT erase newer surviving file B's L2 provenance");

                // 3b) Different bytes & different ETag: A (rev E1) paused, B (rev E2) replaces & records, A resumes!
                const auto target_diff = (p8c_layer / "0/0/0/2").string();
                const std::array<std::uint8_t, 4> bytes_v1{10, 10, 10, 10};
                const std::array<std::uint8_t, 4> bytes_v2{99, 99, 99, 99};
                const auto dg_v1 = vcr::hash_bytes_128(bytes_v1.data(), bytes_v1.size());
                const auto dg_v2 = vcr::hash_bytes_128(bytes_v2.data(), bytes_v2.size());
                vcr::PublishInfo diff_a{}, diff_b{};
                dc_a.write_published(target_diff, bytes_v1.data(), bytes_v1.size(), false, [&](const vcr::PublishInfo& i) { diff_a = i; });
                dc_b.write_published(target_diff, bytes_v2.data(), bytes_v2.size(), false, [&](const vcr::PublishInfo& i) { diff_b = i; });
                // B records first, then stale A runs!
                vcr::DiskProvenanceStore::record(p8c_layer.string(), diff_b.stat, sp, "0/0/0/2", false, prov_e2, true, dg_v2,
                                                 diff_b.rename_ns, {}, target_diff, diff_b.pub_epoch_id, diff_b.pub_seq);
                vcr::DiskProvenanceStore::record(p8c_layer.string(), diff_a.stat, sp, "0/0/0/2", false, prov_e1, true, dg_v1,
                                                 diff_a.rename_ns, {}, target_diff, diff_a.pub_epoch_id, diff_a.pub_seq);
                auto got_diff = vcr::DiskProvenanceStore::lookup(p8c_layer.string(), diff_b.stat, sp, "0/0/0/2", false, &dg_v2);
                require(got_diff && got_diff->valid && got_diff->etag == "\"E2\"",
                        "B19: stale E1 callback must preserve surviving E2 provenance");

                // 3c) Repeated 5-way replacements with reversed & scrambled callback order!
                const auto target_rep = (p8c_layer / "0/0/0/3").string();
                std::vector<vcr::PublishInfo> infos(5);
                std::vector<vcr::ContentDigest> dgs(5);
                std::vector<vcr::ProvenancePtr> provs(5);
                for (int r = 0; r < 5; ++r) {
                    std::array<std::uint8_t, 4> buf{static_cast<std::uint8_t>(20 + r), 0, 0, 0};
                    dgs[r] = vcr::hash_bytes_128(buf.data(), buf.size());
                    provs[r] = make_prov(sp, "\"R" + std::to_string(r) + "\"", 512);
                    dc_a.write_published(target_rep, buf.data(), buf.size(), false, [&](const vcr::PublishInfo& i) { infos[r] = i; });
                }
                for (int idx : {2, 0, 4, 1, 3}) {
                    vcr::DiskProvenanceStore::record(p8c_layer.string(), infos[idx].stat, sp, "0/0/0/3", false,
                                                     provs[idx], true, dgs[idx], infos[idx].rename_ns, {},
                                                     target_rep, infos[idx].pub_epoch_id, infos[idx].pub_seq);
                }
                auto got_rep = vcr::DiskProvenanceStore::lookup(p8c_layer.string(), infos[4].stat, sp, "0/0/0/3", false, &dgs[4]);
                require(got_rep && got_rep->valid && got_rep->etag == "\"R4\"",
                        "B19: scrambled 5-way callbacks must preserve final surviving file R4");

                // 3d) Missing marker replacement race!
                const auto target_mk = (p8c_layer / "0/0/0/4.missing").string();
                vcr::PublishInfo mk_a{}, mk_b{};
                dc_a.write_missing(target_mk, [&](const vcr::PublishInfo& i) { mk_a = i; });
                dc_b.write_missing(target_mk, [&](const vcr::PublishInfo& i) { mk_b = i; });
                vcr::DiskProvenanceStore::record(p8c_layer.string(), mk_b.stat, sp, "0/0/0/4", true, prov_e2, false, {0, 0},
                                                 mk_b.rename_ns, {}, target_mk, mk_b.pub_epoch_id, mk_b.pub_seq);
                vcr::DiskProvenanceStore::record(p8c_layer.string(), mk_a.stat, sp, "0/0/0/4", true, prov_e1, false, {0, 0},
                                                 mk_a.rename_ns, {}, target_mk, mk_a.pub_epoch_id, mk_a.pub_seq);
                auto got_mk = vcr::DiskProvenanceStore::lookup(p8c_layer.string(), mk_b.stat, sp, "0/0/0/4", true, nullptr);
                require(got_mk && got_mk->valid && got_mk->etag == "\"E2\"",
                        "B19: stale missing-marker callback must preserve surviving marker provenance");

                // 3e) Concurrent 8-thread replacement + reader stress (TSan-clean, surviving file always verifiable)!
                const auto target_stress = (p8c_layer / "0/0/0/5").string();
                std::atomic<bool> stop_readers{false};
                std::vector<std::thread> threads;
                for (int w = 0; w < 6; ++w) {
                    threads.emplace_back([&, w] {
                        vcr::DiskCache dc_local(p8c_root.string(), 64LL << 20);
                        auto p_w = make_prov(sp, "\"W" + std::to_string(w) + "\"", 512);
                        for (int it = 0; it < 12; ++it) {
                            std::array<std::uint8_t, 4> buf{static_cast<std::uint8_t>(w), static_cast<std::uint8_t>(it), 7, 9};
                            const auto dg = vcr::hash_bytes_128(buf.data(), buf.size());
                            dc_local.write_published(
                                target_stress, buf.data(), buf.size(), false,
                                [&](const vcr::PublishInfo& info) {
                                    vcr::record_disk_provenance(p8c_layer.string(), target_stress, info, sp, "0/0/0/5",
                                                                false, p_w, true, dg);
                                });
                        }
                    });
                }
                std::vector<std::thread> readers;
                for (int r = 0; r < 2; ++r) {
                    readers.emplace_back([&] {
                        vcr::SqlitePubReader ro_local(dc_a.db_path());
                        while (!stop_readers.load(std::memory_order_acquire)) {
                            auto st_pub = ro_local.read_state();
                            vcr::platform::FileStat fst{};
                            if (vcr::platform::stat_path(vcr::utf8Path(target_stress), fst) == 0 && fst.regular) {
                                bool ev = false, unch = false;
                                if (st_pub.valid)
                                    (void)ro_local.check_published_after(fst, st_pub.epoch_id, st_pub.seq, false, ev, unch);
                                (void)vcr::DiskProvenanceStore::lookup(p8c_layer.string(), fst, sp, "0/0/0/5", false, nullptr);
                            }
                        }
                    });
                }
                for (auto& t : threads) t.join();
                stop_readers.store(true, std::memory_order_release);
                for (auto& t : readers) t.join();

                // After all concurrent writers finish, the surviving file on disk MUST have matching L2 provenance!
                vcr::File surv = vcr::File::open_read(target_stress);
                require(bool(surv), "surviving stress file must exist");
                vcr::platform::FileStat surv_st{};
                require(vcr::platform::fstat(surv.fd(), surv_st) == 0 && surv_st.size == 4, "surviving stress file stat");
                auto surv_raw = vcr::read_whole(surv.fd(), target_stress);
                const auto surv_dg = vcr::hash_bytes_128(surv_raw.data(), surv_raw.size());
                auto surv_prov = vcr::DiskProvenanceStore::lookup(p8c_layer.string(), surv_st, sp, "0/0/0/5", false, &surv_dg);
                const std::string expected_etag = "\"W" + std::to_string(surv_raw[0]) + "\"";
                require(surv_prov && surv_prov->valid && surv_prov->etag == expected_etag,
                        "B19 stress: final surviving file on disk must have exact matching L2 provenance");
            }

            // P8.1) Publication log: reserved targets survive eviction, abandoned temporaries are
            //       recovered, identity-less records are keyed by content, every log change stamps
            //       a new generation, and a snapshot is reused only while the generation holds.
            {
                const auto p81_root = root / "p81-log";
                const auto p81_layer = p81_root / "arr";
                fs::create_directories(p81_layer);
                const std::array<std::uint8_t, 4> four{1, 2, 3, 4};
                const auto c0 = (p81_layer / "0").string(), c1 = (p81_layer / "1").string(), c3 = (p81_layer / "3").string();
                const auto gen_path = p81_root / ".vc_reader_cache.sqlite3-pub";
                const auto read_gen = [&] {
                    std::ifstream in(gen_path, std::ios::binary);
                    std::string raw((std::istreambuf_iterator<char>(in)), {});
                    return raw;
                };
                {
                    vcr::DiskCache dc(p81_root.string(), 8);
                    const auto g0 = read_gen();
                    dc.write(c0, four.data(), four.size());
                    const auto g1 = read_gen();
                    require(g1.size() == 8 && g1 != g0, "a publication stamps a new generation");
                    dc.write(c1, four.data(), four.size());
                    require(read_gen() != g1, "every publication stamps a new generation");

                    // A writer re-publishing chunk 0 has reserved it (pending row on target c0).
                    vcr::AtomicFile staged(c0);
                    staged.write(four.data(), four.size());
                    vcr::platform::FileStat pre{};
                    require(vcr::platform::fstat(staged.fd(), pre) == 0, "staged fstat");
                    reserve_pending_row(dc.db_path(), pre, c0, staged.temporary_path());
                    dc.write(c3, four.data(), four.size());  // needs 4 bytes: the oldest, c0, is reserved
                    require(fs::exists(c0) && !fs::exists(c1) && fs::exists(c3),
                            "eviction skips a reserved target and evicts the next oldest");
                    require(dc.total_bytes() == 8, "budget stays within its limit");
                }

                // Abandoned temporary (writer died before its rename): kept while young, removed and
                // its row finalized once older than a day.
                {
                    const auto c5 = (p81_layer / "5").string();
                    const auto tmp = c5 + ".tmp.1.2";
                    { std::ofstream(tmp, std::ios::binary) << "dead"; }
                    vcr::platform::FileStat tst{};
                    require(vcr::platform::stat_path(vcr::utf8Path(tmp), tst) == 0, "temp stat");
                    reserve_pending_row(p81_root / ".vc_reader_cache.sqlite3", tst, c5, tmp);
                    const auto pending = [&] {
                        return log_number(p81_root / ".vc_reader_cache.sqlite3",
                                          "SELECT COUNT(*) FROM pub_inodes WHERE pub_seq=0");
                    };
                    const auto c5_pending = [&] {
                        return log_number(p81_root / ".vc_reader_cache.sqlite3",
                                          "SELECT COUNT(*) FROM pub_inodes WHERE pub_seq=0 AND target LIKE '%/arr/5'");
                    };
                    { vcr::DiskCache reopened(p81_root.string(), -1); }
                    require(c5_pending() == 1 && fs::exists(tmp), "a young temporary may belong to a live writer");
                    fs::last_write_time(tmp, fs::file_time_type::clock::now() - std::chrono::hours(48));
                    { vcr::DiskCache reopened(p81_root.string(), -1); }
                    require(!fs::exists(tmp), "an abandoned temporary is removed by recovery");
                    require(pending() == 0, "recovery finalizes every pending row it can end");
                }

                // Snapshot reuse: an unchanged generation reuses the last snapshot; a change rereads.
                {
                    auto reader = std::make_shared<vcr::SqlitePubReader>(p81_root / ".vc_reader_cache.sqlite3");
                    const auto s1 = reader->snapshot();
                    const auto s2 = reader->snapshot();
                    require(s1.state.valid && s1.generation == s2.generation && s1.state.seq == s2.state.seq,
                            "unchanged generation: same snapshot");
                    vcr::DiskCache dc(p81_root.string(), -1);
                    dc.write_missing((p81_layer / "7.missing").string());
                    const auto s3 = reader->snapshot();
                    require(s3.generation != s1.generation && s3.state.seq == s1.state.seq + 1,
                            "a publication after the snapshot changes generation and sequence");
                }

                // A file seen at its pending target is pre-existing only while its reservation
                // owns the inode: after an eviction a later publication can reuse the inode with
                // the same size, and its new reservation makes it post-snapshot.
                {
                    const auto c8 = (p81_layer / "8").string();
                    vcr::DiskCache dc(p81_root.string(), -1);
                    vcr::AtomicFile staged(c8);
                    staged.write(four.data(), four.size());
                    vcr::platform::FileStat pre{}, now{};
                    require(vcr::platform::fstat(staged.fd(), pre) == 0, "staged fstat");
                    reserve_pending_row(dc.db_path(), pre, c8, staged.temporary_path(), 11);
                    require(staged.publish(false, &now), "staged publish");
                    const auto snap = read_snapshot(p81_layer, dc.db_path());
                    require(snap.preexisting_inflight.size() == 1, "renamed pending file seen at the snapshot");
                    require(!vcr::disk_entry_published_after(p81_layer.string(), now, "", "", false, snap),
                            "a file seen at its pending target is pre-existing");
                    dc.write((p81_layer / "9").string(), four.data(), four.size());
                    require(!vcr::disk_entry_published_after(p81_layer.string(), now, "", "", false, snap),
                            "other publications after the snapshot leave it pre-existing");
                    reserve_pending_row(dc.db_path(), now, c8, c8 + ".tmp.reuse", 12);
                    require(vcr::disk_entry_published_after(p81_layer.string(), now, "", "", false, snap),
                            "a later publication reusing its inode is post-snapshot");
                }

                // Identity-less files (inode 0): delayed records of other bytes never replace the
                // record of the bytes a reader hashes, in L1 or L2, whatever the callback order.
                {
                    const std::string sp = "http://127.0.0.1:9/p81/c/0";
                    vcr::platform::FileStat st0{};
                    st0.regular = true;
                    st0.size = 4;
                    st0.modified = {1700000000, 0};
                    st0.changed = {1700000000, 0};
                    const vcr::ContentDigest da{1, 2}, db{3, 4};
                    auto pa = make_prov(sp, "\"revA\"", 64), pb = make_prov(sp, "\"revB\"", 64);
                    const auto dir0 = p81_root / "inode0";
                    fs::create_directories(dir0);
                    vcr::record_disk_provenance(dir0.string(), st0, sp, "0", false, pb, true, db);
                    vcr::record_disk_provenance(dir0.string(), st0, sp, "0", false, pa, true, da);  // delayed
                    auto l1 = vcr::DiskProvenanceRegistry::instance().lookup(st0, sp, "0", false, &db);
                    auto l2 = vcr::DiskProvenanceStore::lookup(dir0.string(), st0, sp, "0", false, &db);
                    require(l1 && l1->etag == "\"revB\"" && l2 && l2->etag == "\"revB\"",
                            "inode-0 record of B's bytes survives A's delayed record");
                    auto l2a = vcr::DiskProvenanceStore::lookup(dir0.string(), st0, sp, "0", false, &da);
                    require(l2a && l2a->etag == "\"revA\"", "A's record matches only A's bytes");
                }
            }

            // P8.3) Another writer's file on a logged inode is judged by its ctime; provenance
            //       records are ordered by publication and bound to the publication the log names;
            //       tokens and temporaries stay distinct across fork().
            {
                const auto p83_root = root / "p83-log";
                const auto p83_layer = p83_root / "arr";
                fs::create_directories(p83_layer);
                const std::array<std::uint8_t, 4> four{1, 2, 3, 4}, other{9, 9, 9, 9};
                vcr::DiskCache dc(p83_root.string(), -1);
                const auto db = dc.db_path();
                const auto rewrite_in_place = [](const std::string& path, const std::array<std::uint8_t, 4>& bytes) {
                    std::ofstream out(path, std::ios::binary | std::ios::trunc);  // same inode, new times
                    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                };

                // A file the log does not describe (same device, inode and size as a logged row,
                // other times: written by an older version or another tool) is pre-existing only
                // when its ctime does not follow the snapshot; the stale row never overrides that.
                {
                    const auto c0 = (p83_layer / "0").string();
                    vcr::platform::FileStat logged{}, foreign{};
                    dc.write(c0, four.data(), four.size(), false, [&](const vcr::platform::FileStat& s) { logged = s; });
                    const auto snap = read_snapshot(p83_layer, db);
                    require(!vcr::disk_entry_published_after(p83_layer.string(), logged, "", "", false, snap),
                            "a logged file finalized before the snapshot is pre-existing");
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    rewrite_in_place(c0, other);
                    require(vcr::platform::stat_path(vcr::utf8Path(c0), foreign) == 0 &&
                            foreign.inode == logged.inode && foreign.size == logged.size, "same identity, other times");
                    require(vcr::disk_entry_published_after(p83_layer.string(), foreign, "", "", false, snap),
                            "a stranger on a logged inode written after the snapshot is post-snapshot");
                    auto early = snap;
                    early.start_realtime_ns = foreign.changed.seconds * 1000000000LL + foreign.changed.nanoseconds;
                    require(!vcr::disk_entry_published_after(p83_layer.string(), foreign, "", "", false, early),
                            "a stranger whose ctime does not follow the snapshot is pre-existing (best effort)");
                    // Logged after the snapshot, then replaced in place: post whatever the clock says.
                    const auto c1 = (p83_layer / "1").string();
                    auto late = read_snapshot(p83_layer, db);
                    dc.write(c1, four.data(), four.size());
                    rewrite_in_place(c1, other);
                    vcr::platform::FileStat c1st{};
                    require(vcr::platform::stat_path(vcr::utf8Path(c1), c1st) == 0, "c1 stat");
                    late.start_realtime_ns = std::numeric_limits<std::int64_t>::max();
                    require(vcr::disk_entry_published_after(p83_layer.string(), c1st, "", "", false, late),
                            "a stranger on the inode of a publication after the snapshot is post-snapshot");
                }

                // Provenance: one ordering rule (log sequence, else rename time) in L1 and L2, no
                // record for a publication the log does not name, and lookups bound to the
                // publication the log names for the file.
                {
                    const std::string sp = "http://127.0.0.1:9/p83/c/0";
                    const auto c2 = (p83_layer / "2").string();
                    vcr::PublishInfo info{};
                    dc.write_published(c2, four.data(), four.size(), false, [&](const vcr::PublishInfo& i) { info = i; });
                    require(info.pub_epoch_id != 0 && info.pub_seq != 0, "a finalized publication is sequenced");
                    const auto dg = vcr::hash_bytes_128(four.data(), four.size());
                    auto pa = make_prov(sp, "\"revA\"", 64), pb = make_prov(sp, "\"revB\"", 64), pc = make_prov(sp, "\"revC\"", 64);
                    auto newer = info, older = info, unnamed = info;
                    older.pub_seq = info.pub_seq - 1;
                    unnamed.pub_seq = 0;
                    vcr::record_disk_provenance(p83_layer.string(), c2, info, sp, "2", false, pb, true, dg);
                    vcr::record_disk_provenance(p83_layer.string(), c2, older, sp, "2", false, pa, true, dg);    // delayed
                    vcr::record_disk_provenance(p83_layer.string(), c2, unnamed, sp, "2", false, pc, true, dg);  // finalize failed
                    auto l1 = vcr::DiskProvenanceRegistry::instance().lookup(info.stat, sp, "2", false, &dg);
                    auto l2 = vcr::DiskProvenanceStore::lookup(p83_layer.string(), info.stat, sp, "2", false, &dg);
                    require(l1 && l1->etag == "\"revB\"" && l2 && l2->etag == "\"revB\"",
                            "a delayed or unfinalized record never replaces a later publication's, in L1 or L2");
                    auto reader = std::make_shared<vcr::SqlitePubReader>(db);
                    const vcr::PublicationCheck check = [&](const vcr::platform::FileStat& s, std::uint64_t e, std::uint64_t q) {
                        return reader->is_publication(s, e, q);
                    };
                    auto bound = vcr::lookup_disk_provenance(p83_layer.string(), info.stat, sp, "2", false, &dg, check);
                    require(bound && bound->etag == "\"revB\"", "the record of the publication the log names is used");
                    // A later publication took the inode (same identity within one timestamp tick):
                    // the row now names another sequence, so the old record describes nothing here.
                    sqlite3* conn = nullptr;
                    require(sqlite3_open_v2(db.string().c_str(), &conn, SQLITE_OPEN_READWRITE, nullptr) == SQLITE_OK, "open log");
                    sqlite3_busy_timeout(conn, 10000);
                    require(sqlite3_exec(conn, ("UPDATE pub_inodes SET pub_seq=pub_seq+1000 WHERE inode=" +
                                                std::to_string(info.stat.inode)).c_str(), nullptr, nullptr, nullptr) == SQLITE_OK,
                            "move the row to a later publication");
                    sqlite3_close(conn);
                    require(!vcr::lookup_disk_provenance(p83_layer.string(), info.stat, sp, "2", false, &dg, check),
                            "a record of an earlier publication on the same identity is not returned");
                    newer.pub_seq = info.pub_seq + 1000;
                    vcr::record_disk_provenance(p83_layer.string(), c2, newer, sp, "2", false, pc, true, dg);
                    auto rebound = vcr::lookup_disk_provenance(p83_layer.string(), info.stat, sp, "2", false, &dg, check);
                    require(rebound && rebound->etag == "\"revC\"", "the later publication's own record is used");
                    // Without a log sequence (no log at the writer) the rename time orders records.
                    vcr::platform::FileStat st0{};
                    st0.regular = true;
                    st0.size = 4;
                    st0.modified = st0.changed = {1700000300, 0};
                    vcr::PublishInfo nb{st0, 2000, 0, 0}, na{st0, 1000, 0, 0};
                    const auto d0 = p83_root / "nolog";
                    fs::create_directories(d0);
                    vcr::record_disk_provenance(d0.string(), "", nb, sp, "3", false, pb, true, dg);
                    vcr::record_disk_provenance(d0.string(), "", na, sp, "3", false, pa, true, dg);
                    auto n1 = vcr::DiskProvenanceRegistry::instance().lookup(st0, sp, "3", false, &dg);
                    auto n2 = vcr::DiskProvenanceStore::lookup(d0.string(), st0, sp, "3", false, &dg);
                    require(n1 && n1->etag == "\"revB\"" && n2 && n2->etag == "\"revB\"",
                            "without a log the later rename's record survives in L1 and L2");
                }

                // fork(): reservation tokens, generation tokens and temporary names of two children
                // forked after their parent drew its own are all distinct.
                {
                    dc.write((p83_layer / "seed").string(), four.data(), four.size());
                    const auto parent_tmp = vcr::temporary_path((p83_layer / "t").string());
                    std::int64_t got[2][3] = {};
                    std::string tmps[2];
                    for (int c = 0; c < 2; ++c) {
                        int fds[2];
                        require(::pipe(fds) == 0, "pipe");
                        const pid_t pid = ::fork();
                        require(pid >= 0, "fork");
                        if (pid == 0) {
                            ::close(fds[0]);
                            std::int64_t msg[3] = {0, 0, 0};
                            char tmp[512] = {};
                            try {
                                vcr::DiskCache child(p83_root.string(), -1);
                                vcr::PublishInfo pi{};
                                const auto name = (p83_layer / ("child" + std::to_string(c))).string();
                                child.write_published(name, four.data(), four.size(), false,
                                                      [&](const vcr::PublishInfo& i) { pi = i; });
                                msg[0] = log_number(child.db_path(), ("SELECT token FROM pub_inodes WHERE inode=" +
                                                                      std::to_string(pi.stat.inode)).c_str());
                                std::ifstream g(child.db_path().string() + "-pub", std::ios::binary);
                                g.read(reinterpret_cast<char*>(&msg[1]), sizeof msg[1]);
                                msg[2] = static_cast<std::int64_t>(pi.pub_seq);
                                std::snprintf(tmp, sizeof tmp, "%s", vcr::temporary_path((p83_layer / "t").string()).c_str());
                            } catch (...) {}
                            (void)!::write(fds[1], msg, sizeof msg);
                            (void)!::write(fds[1], tmp, sizeof tmp);
                            ::close(fds[1]);
                            _exit(0);
                        }
                        ::close(fds[1]);
                        char tmp[512] = {};
                        require(::read(fds[0], got[c], sizeof got[c]) == sizeof got[c] &&
                                ::read(fds[0], tmp, sizeof tmp) == sizeof tmp, "child report");
                        ::close(fds[0]);
                        int status = 0;
                        ::waitpid(pid, &status, 0);
                        tmps[c] = tmp;
                    }
                    require(got[0][0] != 0 && got[1][0] != 0 && got[0][0] != got[1][0],
                            "forked children draw distinct reservation tokens");
                    require(got[0][1] != 0 && got[1][1] != 0 && got[0][1] != got[1][1],
                            "forked children stamp distinct generation tokens");
                    require(!tmps[0].empty() && tmps[0] != tmps[1] && tmps[0] != parent_tmp && tmps[1] != parent_tmp,
                            "forked children use temporaries of their own");
                }
            }
        }
#endif
        std::cout << "Channel cache codec parity, sharing, superset, batching, edges, sampling, prefill, corruption and concurrency passed\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
