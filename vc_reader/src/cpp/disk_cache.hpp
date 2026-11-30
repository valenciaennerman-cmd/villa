// Cross-process FIFO budget for decoded chunk caches. SQLite serializes the
// rename, accounting and eviction together (payloads are written before that);
// reads never wait on this index.
#pragma once

#include "chunk_io.hpp"
#include "http.hpp"
#include "vc_reader/zarr.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <sqlite3.h>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <thread>
#include <tuple>

namespace vcr {

class DiskCache {
public:
    // max_bytes -1 keeps the limit stored in the root, unlimited for a new root;
    // anything else replaces it. Only a limit ever evicts.
    DiskCache(const std::string& root, std::int64_t max_bytes)
        : root_(std::filesystem::weakly_canonical(utf8Path(root)))
    {
        if (max_bytes < -1)
            throw std::invalid_argument("invalid cache_max_bytes");
        std::filesystem::create_directories(root_);
        const auto path = utf8String(root_ / ".vc_reader_cache.sqlite3");  // SQLite takes UTF-8
        if (sqlite3_open_v2(path.c_str(), &db_, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE |
                            SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
            const std::string error = db_ ? sqlite3_errmsg(db_) : "cannot open disk cache index";
            sqlite3_close(db_);
            db_ = nullptr;
            throw std::runtime_error(error);
        }
        sqlite3_busy_timeout(db_, 60000);
        try {
            // PRAGMA journal_mode=WAL cannot run inside a transaction; when multiple processes
            // create the same new SQLite file simultaneously, SQLite may return SQLITE_BUSY
            // immediately during rollback-to-WAL mode transition without waiting on busy_timeout.
            for (int attempt = 0;; ++attempt) {
                const int rc = sqlite3_exec(db_, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;",
                                            nullptr, nullptr, nullptr);
                if (rc == SQLITE_OK)
                    break;
                if ((rc == SQLITE_BUSY || rc == SQLITE_LOCKED) && attempt < 200) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(std::min(50, 2 + attempt)));
                    continue;
                }
                throw std::runtime_error(sqlite3_errmsg(db_));
            }
            // Run all schema DDL and initial seeding atomically inside BEGIN IMMEDIATE so
            // concurrent process startups serialize cleanly without SHARED->RESERVED deadlocks.
            transaction([&] {
                exec("CREATE TABLE IF NOT EXISTS budget(id INTEGER PRIMARY KEY, max_bytes INTEGER,"
                     " total INTEGER NOT NULL DEFAULT 0, clock INTEGER NOT NULL DEFAULT 0);"
                     "INSERT OR IGNORE INTO budget(id,max_bytes) VALUES(1,9223372036854775807);"
                     "CREATE TABLE IF NOT EXISTS chunks(path TEXT PRIMARY KEY, size INTEGER, age INTEGER);"
                     "CREATE INDEX IF NOT EXISTS oldest_chunk ON chunks(age,path);"
                     "CREATE TRIGGER IF NOT EXISTS add_chunk AFTER INSERT ON chunks BEGIN "
                     "UPDATE budget SET total=total+new.size WHERE id=1; END;"
                     "CREATE TRIGGER IF NOT EXISTS remove_chunk AFTER DELETE ON chunks BEGIN "
                     "UPDATE budget SET total=total-old.size WHERE id=1; END;"
                     "CREATE TRIGGER IF NOT EXISTS resize_chunk AFTER UPDATE OF size ON chunks BEGIN "
                     "UPDATE budget SET total=total+new.size-old.size WHERE id=1; END;"
                     // Remote files this budget downloaded (open_file); files found in place are not owned.
                     "DROP TABLE IF EXISTS file_headers;"
                     "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY);"
                     "CREATE TABLE IF NOT EXISTS adopted_namespaces(path TEXT PRIMARY KEY);"
                     "CREATE TABLE IF NOT EXISTS downloads(path TEXT PRIMARY KEY, size INTEGER NOT NULL);"
                     // Cross-process monotonic publication state (never reset by reconcile()).
                     "CREATE TABLE IF NOT EXISTS pub_state("
                     "id INTEGER PRIMARY KEY, epoch_id INTEGER NOT NULL,"
                     " seq INTEGER NOT NULL DEFAULT 0, evicted_max_seq INTEGER NOT NULL DEFAULT 0);"
                     "CREATE TABLE IF NOT EXISTS pub_inodes("
                     "device INTEGER NOT NULL, inode INTEGER NOT NULL, size INTEGER NOT NULL,"
                     " mtime_s INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,"
                     " ctime_s INTEGER NOT NULL, ctime_ns INTEGER NOT NULL,"
                     " pub_seq INTEGER NOT NULL, PRIMARY KEY(device, inode));"
                     "CREATE INDEX IF NOT EXISTS pub_inodes_seq ON pub_inodes(pub_seq);");
                std::uint64_t seed_epoch = 0;
                while (seed_epoch == 0) {
                    std::random_device rd;
                    seed_epoch = (static_cast<std::uint64_t>(rd()) << 32) | static_cast<std::uint64_t>(rd());
                }
                {
                    Statement init_pub(db_, "INSERT OR IGNORE INTO pub_state(id,epoch_id,seq,evicted_max_seq) VALUES(1,?,0,0)");
                    init_pub.integer(1, static_cast<std::int64_t>(seed_epoch));
                    init_pub.step();
                }
                pub_epoch_id_ = static_cast<std::uint64_t>(number("SELECT epoch_id FROM pub_state WHERE id=1"));
                clean_downloads();
                // Budgets used to be seeded at 1 GiB, which nobody chose and which evicted the
                // cache of whoever opened the root without a limit. Once, per index: lift it.
                if (number("PRAGMA user_version") == 0)
                    exec("UPDATE budget SET max_bytes=9223372036854775807 WHERE id=1 AND max_bytes=1073741824;"
                         "PRAGMA user_version=1");
                if (max_bytes >= 0) set_limit(max_bytes);
                // Without a byte limit nothing reads the index: a walk of a large root on
                // every open would only keep an unused total right.
                if (number("SELECT max_bytes FROM budget WHERE id=1") != std::numeric_limits<std::int64_t>::max())
                    reconcile();
            });
        } catch (...) {
            sqlite3_close(db_);
            db_ = nullptr;
            throw;
        }
    }

    ~DiskCache() { sqlite3_close(db_); }
    DiskCache(const DiskCache&) = delete;
    DiskCache& operator=(const DiskCache&) = delete;

    // Adopt existing array chunks under a cache namespace once, preserving metadata.
    // Persist its namespace so crash reconciliation also counts these chunks.
    void adopt_chunks(const std::string& path)
    {
        const auto canonical=utf8String(std::filesystem::weakly_canonical(utf8Path(path)));
        check_path(canonical);
        std::lock_guard lock(mutex_);
        transaction([&] {
            Statement known(db_, "SELECT 1 FROM adopted_namespaces WHERE path=?");
            known.text(1,canonical);
            if (known.step()) return;
            Statement adopted(db_, "INSERT INTO adopted_namespaces(path) VALUES(?)");
            adopted.text(1,canonical); adopted.step();
            if (!reconciled_) return;  // no limit: the walk waits until one needs the index
            using Entry=std::tuple<std::filesystem::file_time_type,std::string,std::int64_t>;
            std::vector<Entry> files;
            scan(utf8Path(canonical),files);
            std::sort(files.begin(),files.end());
            for (const auto& [time,file,size] : files) record(file,size);
            evict();
        });
    }

    void set_max_bytes(std::int64_t bytes)
    {
        if (bytes < 0)
            throw std::invalid_argument("cache_max_bytes must be nonnegative");
        std::lock_guard lock(mutex_);
        transaction([&] {
            set_limit(bytes);
            if (!reconciled_ && bytes != std::numeric_limits<std::int64_t>::max()) reconcile();
            evict();
        });
    }

    // Keep this much of the disk free: a write that would leave less is skipped
    // (served without caching) and nothing cached is removed. The first skip warns
    // on stderr; low_space() reports the current state.
    void set_min_free_bytes(std::int64_t bytes)
    {
        if (bytes < 0)
            throw std::invalid_argument("cache_min_free_bytes must be nonnegative");
        min_free_bytes_.store(bytes, std::memory_order_relaxed);
    }

    const std::filesystem::path& root() const noexcept { return root_; }
    std::filesystem::path db_path() const { return root_ / ".vc_reader_cache.sqlite3"; }
    std::uint64_t pub_epoch_id() const noexcept { return pub_epoch_id_; }

    bool contains_path(const std::string& path) const
    {
        const auto rel = utf8Path(path).lexically_relative(root_);
        return !rel.empty() && !rel.is_absolute() && *rel.begin() != "..";
    }

    // owned_file also registers non-Zarr payloads for startup reconciliation.
    // They share the same budget and atomic publication as numeric chunks.
    void write(const std::string& path, const std::uint8_t* data, std::size_t size, bool owned_file = false,
               const std::function<void(const platform::FileStat&)>& after_publish = {},
               const std::function<void(const platform::FileStat&)>& before_rename = {})
    {
        std::function<void(const PublishInfo&)> wrapped;
        if (after_publish)
            wrapped = [&](const PublishInfo& info) { after_publish(info.stat); };
        write_published(path, data, size, owned_file, wrapped, before_rename);
    }

    // Same as write(), delivering the atomic PublishInfo (FileStat, immediate post-rename
    // timestamp, and SQLite monotonic publication sequence assigned in the same transaction
    // as rename) to after_publish strictly outside DiskCache::mutex_ and SQLite COMMIT.
    void write_published(const std::string& path, const std::uint8_t* data, std::size_t size, bool owned_file = false,
                         const std::function<void(const PublishInfo&)>& after_publish = {},
                         const std::function<void(const platform::FileStat&)>& before_rename = {})
    {
        check_path(path);
        if (!leaves_free_space(size))
            return;
        // The payload goes to its per-thread temporary outside the index's lock, so writers
        // only serialize on the rename, accounting and eviction. Unpublished, it is unlinked.
        AtomicFile file(path);
        file.write(data, size);
        PublishInfo info{};
        info.pub_epoch_id = pub_epoch_id_;
        bool have_stat = false;
        {
            std::lock_guard lock(mutex_);
            transaction([&] {
                const auto available = number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes();
                if (size > static_cast<std::uint64_t>(available))
                    return;  // A chunk larger than the budget is served without caching.
                evict_to(available - static_cast<std::int64_t>(size));
                have_stat = file.publish(false, &info.stat, before_rename, &info.rename_ns);
                info.pub_seq = record_pub_locked(info.stat, have_stat);
                record(path, static_cast<std::int64_t>(size));
                if (owned_file) {
                    Statement owned(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                    owned.text(1, path); owned.step();
                }
                evict();
            });
        }
        if (after_publish && have_stat)
            after_publish(info);
    }

    // Atomically publishes a zero-byte missing marker under this cache root, assigning a
    // cross-process monotonic publication sequence in the same SQLite transaction without
    // charging or evicting the chunk byte budget.
    void write_missing(const std::string& path,
                       const std::function<void(const PublishInfo&)>& after_publish = {},
                       const std::function<void(const platform::FileStat&)>& before_rename = {})
    {
        check_path(path);
        if (!leaves_free_space(0))
            return;
        AtomicFile file(path);
        PublishInfo info{};
        info.pub_epoch_id = pub_epoch_id_;
        bool have_stat = false;
        {
            std::lock_guard lock(mutex_);
            transaction([&] {
                have_stat = file.publish(false, &info.stat, before_rename, &info.rename_ns);
                info.pub_seq = record_pub_locked(info.stat, have_stat);
            });
        }
        if (after_publish && have_stat)
            after_publish(info);
    }

    std::int64_t max_bytes()
    {
        std::lock_guard lock(mutex_);
        return number("SELECT max_bytes FROM budget WHERE id=1");
    }

    // A cache's own metadata file (array and group documents, kept state): written atomically
    // when the disk keeps its free-space floor. The byte limit bounds chunk bytes, which these
    // documents never count toward: not accounted and never evicted, as reconcile() treats
    // metadata. Whether it was written.
    bool write_metadata(const std::string& path, const std::uint8_t* data, std::size_t size)
    {
        check_path(path);
        std::lock_guard lock(mutex_);
        if (!leaves_free_space(size))
            return false;
        atomic_write(path, data, size);
        return true;
    }

    // Whether the last write was skipped to keep the disk's free space.
    bool low_space() const noexcept { return low_space_.load(std::memory_order_relaxed); }

    // Whether writing `size` additional bytes under this root honors the configured free-space floor.
    bool check_free_space(std::size_t size) { return leaves_free_space(size); }

    // The bytes this budget accounts for.
    std::int64_t total_bytes()
    {
        std::lock_guard lock(mutex_);
        if (!reconciled_) transaction([&] { reconcile(); });
        return number("SELECT total FROM budget WHERE id=1");
    }

    // A remote file cached at `path` (its URL's decoded-cache path, so mirrors
    // laid out by bucket path are found in place). A cached copy is trusted like
    // a chunk: it is never revalidated. Missing files are downloaded into the
    // budget; files found in place are used, not owned, so never evicted.
    // Returns the open descriptor (-1 if the remote file does not exist) and the
    // bytes received. Eviction unlinks without invalidating the descriptor.
    std::pair<int, std::size_t> open_file(const std::string& path, const std::string& url, const Auth& auth)
    {
        check_path(path);
        if (int fd = platform::open_file(utf8Path(path), O_RDONLY); fd >= 0 || errno != ENOENT) {
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "open " + path);
            platform::FileStat st;
            if (platform::fstat(fd, st) != 0 || !st.regular) {
                ::close(fd);
                throw std::runtime_error("cached file is not a regular file: " + path);
            }
            return {fd, 0};
        }
        // Only callers for the same object wait through its network request.
        // Keep the lock file: unlinking it could split concurrent lock owners.
        const auto locks = root_ / ".vc_reader_locks";
        std::filesystem::create_directories(locks);
        const auto lock_path = locks / (std::to_string(std::hash<std::string>{}(path)) + ".lock");
        File object_lock(platform::open_file(lock_path, O_RDWR | O_CREAT, 0644));
        if (!object_lock) throw std::system_error(errno, std::generic_category(), "open cache file lock");
        lock_file(object_lock.fd());
        if (int fd = platform::open_file(utf8Path(path), O_RDONLY); fd >= 0)
            return {fd, 0};  // another owner published it while we waited
        int fd = -1;
        std::unique_ptr<AtomicFile> output;
        std::string temporary;
        try {
            {
                std::lock_guard lock(mutex_);
                transaction([&] {
                    output = std::make_unique<AtomicFile>(path);
                    temporary = output->temporary_path();
                    lock_file(output->fd());
                    record_download(temporary, 0);
                });
            }
            auto client = http_client(auth);
            std::size_t received = 0, reserved = 0;
            bool grows = false;
            File unsized_turn;
            auto response = client->get_stream(url, [&] {
                std::lock_guard lock(mutex_);
                transaction([&] { output->reset(); record_download(temporary, 0); });
                received = reserved = 0;
            }, [&](const char* data, std::size_t n) {
                if (n > reserved - received) {
                    if (!grows)
                        throw std::runtime_error("encoded file exceeds cache_max_bytes or declared Content-Length");
                    if (!leaves_free_space(n)) refuse_low_space(url);
                    reserved = grow_download(temporary, received + n);
                }
                output->write(reinterpret_cast<const std::uint8_t*>(data), n);
                received += n;
            }, {}, 200, [&](const HttpResponse& header) {
                // Content-Length describes wire bytes. Compressed or unsized responses
                // reserve as their bytes arrive, one at a time on a limited budget: two
                // each holding part of it could otherwise wait for each other forever.
                // Sized downloads never grow, so they always finish and free what they hold.
                const auto size = header.content_encoding.empty() || header.content_encoding == "identity"
                    ? header.content_length : std::nullopt;
                grows = !size;
                if (size && !leaves_free_space(*size)) refuse_low_space(url);
                if (grows && unsized_turn.fd() < 0 && max_bytes() != std::numeric_limits<std::int64_t>::max()) {
                    unsized_turn = File(platform::open_file(locks / "unsized.lock", O_RDWR | O_CREAT, 0644));
                    if (unsized_turn.fd() < 0) throw std::system_error(errno, std::generic_category(), "open cache file lock");
                    lock_file(unsized_turn.fd());
                }
                reserved = size ? reserve_download(temporary, *size) : 0;
            });
            std::lock_guard lock(mutex_);
            transaction([&] {
                if (response.status == 200) {
                    output->publish();
                    forget_download(temporary);
                    record(path, static_cast<std::int64_t>(received));
                    Statement f(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                    f.text(1, path); f.step();
                    fd = platform::open_file(utf8Path(path), O_RDONLY);
                    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open " + path);
                }
                output.reset();
                forget_download(temporary);
            });
            return {fd, response.bytes};
        } catch (...) {
            if (fd >= 0) ::close(fd);
            try {
                std::lock_guard lock(mutex_);
                // Delete/truncate payload before making its reservation reusable.
                transaction([&] { output.reset(); forget_download(temporary); });
            } catch (...) {} // Preserve the original I/O error; startup reclaims abandoned reservations.
            throw;
        }
    }

private:
    class Statement {
    public:
        Statement(sqlite3* db, const char* sql) : db_(db)
        {
            if (sqlite3_prepare_v2(db_, sql, -1, &stmt_, nullptr) != SQLITE_OK)
                throw std::runtime_error(sqlite3_errmsg(db_));
        }
        ~Statement() { sqlite3_finalize(stmt_); }
        void text(int index, const std::string& value)
        {
            if (sqlite3_bind_text(stmt_, index, value.c_str(), -1, SQLITE_TRANSIENT) != SQLITE_OK)
                throw std::runtime_error(sqlite3_errmsg(db_));
        }
        void integer(int index, std::int64_t value) { sqlite3_bind_int64(stmt_, index, value); }
        bool step()
        {
            const int rc = sqlite3_step(stmt_);
            if (rc != SQLITE_ROW && rc != SQLITE_DONE)
                throw std::runtime_error(sqlite3_errmsg(db_));
            return rc == SQLITE_ROW;
        }
        sqlite3_stmt* get() { return stmt_; }
    private:
        sqlite3* db_;
        sqlite3_stmt* stmt_ = nullptr;
    };

    void exec(const char* sql)
    {
        if (sqlite3_exec(db_, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(db_));
    }

    template<class F> void transaction(F work)
    {
        exec("BEGIN IMMEDIATE");
        try {
            work();
            exec("COMMIT");
        } catch (...) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
            throw;
        }
    }

    std::int64_t number(const char* sql)
    {
        Statement s(db_, sql);
        s.step();
        return sqlite3_column_int64(s.get(), 0);
    }

    void set_limit(std::int64_t bytes)
    {
        clean_downloads();
        if (bytes < reserved_bytes())
            throw std::runtime_error("cache_max_bytes is below active download reservations");
        Statement s(db_, "UPDATE budget SET max_bytes=? WHERE id=1");
        s.integer(1, bytes);
        s.step();
    }

    static constexpr std::uint64_t kMaxPubLogEntries = 8192;

    std::uint64_t record_pub_locked(const platform::FileStat& st, bool have_stat)
    {
        exec("UPDATE pub_state SET seq=seq+1 WHERE id=1");
        const auto pub_seq = static_cast<std::uint64_t>(number("SELECT seq FROM pub_state WHERE id=1"));
        if (have_stat && st.inode != 0) {
            Statement ps(db_,
                "INSERT INTO pub_inodes(device,inode,size,mtime_s,mtime_ns,ctime_s,ctime_ns,pub_seq) "
                "VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(device,inode) DO UPDATE SET "
                "size=excluded.size,mtime_s=excluded.mtime_s,mtime_ns=excluded.mtime_ns,"
                "ctime_s=excluded.ctime_s,ctime_ns=excluded.ctime_ns,pub_seq=excluded.pub_seq");
            ps.integer(1, static_cast<std::int64_t>(st.device));
            ps.integer(2, static_cast<std::int64_t>(st.inode));
            ps.integer(3, st.size);
            ps.integer(4, st.modified.seconds);
            ps.integer(5, st.modified.nanoseconds);
            ps.integer(6, st.changed.seconds);
            ps.integer(7, st.changed.nanoseconds);
            ps.integer(8, static_cast<std::int64_t>(pub_seq));
            ps.step();
            if ((pub_seq & 255ULL) == 0 && pub_seq > kMaxPubLogEntries) {
                const auto cutoff = pub_seq - kMaxPubLogEntries;
                Statement del(db_, "DELETE FROM pub_inodes WHERE pub_seq <= ?");
                del.integer(1, static_cast<std::int64_t>(cutoff));
                del.step();
                Statement wm(db_, "UPDATE pub_state SET evicted_max_seq=MAX(evicted_max_seq,?) WHERE id=1");
                wm.integer(1, static_cast<std::int64_t>(cutoff));
                wm.step();
            }
        }
        return pub_seq;
    }

    void record(const std::string& path, std::int64_t size)
    {
        exec("UPDATE budget SET clock=clock+1 WHERE id=1");
        Statement s(db_, "INSERT INTO chunks(path,size,age) VALUES(?,?,(SELECT clock FROM budget WHERE id=1)) "
                         "ON CONFLICT(path) DO UPDATE SET size=excluded.size,age=excluded.age");
        s.text(1, path);
        s.integer(2, size);
        s.step();
    }

    void evict() { evict_to(number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes()); }

    static void lock_file(int fd)
    {
        while (platform::lock_exclusive(fd, true) != 0)
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "lock cache file");
    }

    // Called under the publication transaction, so no live writer can register
    // a new temporary file between opening it and checking its lifetime lock.
    static bool remove_abandoned(const std::string& path)
    {
        auto file = File::open_read(path);
        if (!file) return true;
        if (platform::lock_exclusive(file.fd(), false) != 0) {
            if (errno == EWOULDBLOCK || errno == EAGAIN) return false;
            throw std::system_error(errno, std::generic_category(), "check download lock");
        }
        std::filesystem::remove(utf8Path(path));
        return true;
    }

    void forget_download(const std::string& path)
    {
        Statement s(db_, "DELETE FROM downloads WHERE path=?");
        s.text(1, path); s.step();
    }

    void record_download(const std::string& path, std::size_t size)
    {
        Statement s(db_, "INSERT INTO downloads(path,size) VALUES(?,?) "
                         "ON CONFLICT(path) DO UPDATE SET size=excluded.size");
        s.text(1, path); s.integer(2, static_cast<std::int64_t>(size)); s.step();
    }

    std::int64_t reserved_bytes() { return number("SELECT COALESCE(SUM(size),0) FROM downloads"); }

    void clean_downloads()
    {
        std::vector<std::string> paths;
        {
            Statement s(db_, "SELECT path FROM downloads");
            while (s.step()) paths.emplace_back(reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0)));
        }
        for (const auto& path : paths) {
            check_path(path);
            if (remove_abandoned(path)) forget_download(path);
        }
    }

    std::size_t reserve_download(const std::string& path, std::size_t needed)
    {
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                bool admitted = false;
                transaction([&] {
                    const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                    if (needed > static_cast<std::uint64_t>(limit))
                        throw std::runtime_error("encoded file exceeds cache_max_bytes; increase the disk limit");
                    auto reserved = reserved_bytes();
                    if (needed > static_cast<std::uint64_t>(limit - reserved)) {
                        clean_downloads();
                        reserved = reserved_bytes();
                    }
                    if (needed <= static_cast<std::uint64_t>(limit - reserved)) {
                        evict_to(limit - reserved - static_cast<std::int64_t>(needed));
                        record_download(path, needed);
                        admitted = true;
                    }
                });
                if (admitted) return needed;
            }
            // Cross-process capacity wait; neither the mutex nor SQLite writer
            // lock is held while active transfers finish and publish their files.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // Raises a growing download's reservation to at least `needed` bytes, evicting only what
    // that takes. Spare room is reserved too, so a free budget is not asked on every write.
    std::size_t grow_download(const std::string& path, std::size_t needed)
    {
        constexpr std::int64_t step = 16 << 20;
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                std::size_t granted = 0;
                transaction([&] {
                    const auto limit = number("SELECT max_bytes FROM budget WHERE id=1");
                    if (needed > static_cast<std::uint64_t>(limit))
                        throw std::runtime_error("encoded file exceeds cache_max_bytes; increase the disk limit");
                    std::int64_t own = 0;
                    {
                        Statement s(db_, "SELECT COALESCE(SUM(size),0) FROM downloads WHERE path=?");
                        s.text(1, path);
                        s.step();
                        own = sqlite3_column_int64(s.get(), 0);
                    }
                    auto others = reserved_bytes() - own;
                    const auto wanted = static_cast<std::int64_t>(needed);
                    if (wanted > limit - others) {
                        clean_downloads();
                        others = reserved_bytes() - own;
                        if (wanted > limit - others) return;  // sized downloads hold it; they finish
                    }
                    const auto spare = limit - others - number("SELECT total FROM budget WHERE id=1") - wanted;
                    const auto target = wanted + std::clamp<std::int64_t>(spare, 0, step);
                    evict_to(limit - others - target);
                    record_download(path, static_cast<std::size_t>(target));
                    granted = static_cast<std::size_t>(target);
                });
                if (granted) return granted;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    void evict_to(std::int64_t limit)
    {
        while (number("SELECT total FROM budget WHERE id=1") > limit) {
            std::string path;
            {
                Statement s(db_, "SELECT path FROM chunks ORDER BY age,path LIMIT 1");
                if (!s.step())
                    throw std::runtime_error("disk cache accounting is inconsistent");
                path = reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0));
            }
            check_path(path);
            std::filesystem::remove(utf8Path(path));  // unlink, never truncate a mapped file
            Statement s(db_, "DELETE FROM chunks WHERE path=?");
            s.text(1, path);
            s.step();
            Statement f(db_, "DELETE FROM files WHERE path=?");
            f.text(1, path); f.step();
        }
    }

    // One pooled client per set of credentials, so files downloaded one after another
    // reuse connections instead of paying a TLS handshake each (a directory of small files).
    std::shared_ptr<HttpClient> http_client(const Auth& auth)
    {
        const auto key = auth.kind + '\0' + auth.user + '\0' + auth.secret + '\0' + auth.token + '\0' + auth.region;
        std::lock_guard lock(mutex_);
        auto& client = clients_[key];
        if (!client) {
            HttpOptions options;
            options.auth = auth;
            client = std::make_shared<HttpClient>(options);
        }
        return client;
    }

    [[noreturn]] void refuse_low_space(const std::string& url) const
    {
        throw zarr::LowDiskSpace(url + ": caching it would leave under " +
                                 std::to_string(min_free_bytes_.load(std::memory_order_relaxed)) +
                                 " bytes free on the disk of " + utf8String(root_) +
                                 "; not cached, and nothing cached was removed");
    }

    bool leaves_free_space(std::size_t size)
    {
        const auto wanted = static_cast<std::uintmax_t>(min_free_bytes_.load(std::memory_order_relaxed));
        if (wanted == 0) {
            low_space_.store(false, std::memory_order_relaxed);  // nothing is skipped without a floor
            return true;
        }
        std::error_code ec;
        const auto info = std::filesystem::space(root_, ec);
        const bool enough = !ec && info.available >= wanted && (info.available - wanted) >= size;
        if (!enough && !low_space_warned_.exchange(true, std::memory_order_relaxed))
            std::cerr << "vc_reader: under " << wanted << " bytes free on the disk of " << utf8String(root_)
                      << "; no longer caching chunks there (reads continue from the network)\n";
        low_space_.store(!enough, std::memory_order_relaxed);
        return enough;
    }

    void check_path(const std::string& path)
    {
        const auto rel = utf8Path(path).lexically_relative(root_);
        if (rel.empty() || rel.is_absolute() || *rel.begin() == "..")
            throw std::runtime_error("disk cache entry outside its root: " + path);
    }

    // Rebuild the index from the files, after a crash or writes by an unbounded reader.
    // Only numeric chunk files in the decoded-cache namespaces count, plus explicitly
    // adopted VC3D arrays. Metadata and markers stay.
    void reconcile()
    {
        exec("DELETE FROM chunks; UPDATE budget SET total=0,clock=0 WHERE id=1;");
        using Entry = std::tuple<std::filesystem::file_time_type, std::string, std::int64_t>;
        std::vector<Entry> files;
        for (const auto* scheme : {"http", "https", "s3"}) {
            const auto base = root_ / scheme;
            if (!std::filesystem::is_directory(base) || std::filesystem::is_symlink(base))
                continue;
            scan(base, files);
        }
        {
            Statement adopted(db_, "SELECT path FROM adopted_namespaces");
            while (adopted.step()) {
                const std::string path=reinterpret_cast<const char*>(sqlite3_column_text(adopted.get(),0));
                check_path(path);
                const auto directory = utf8Path(path);
                if (std::filesystem::is_directory(directory) && !std::filesystem::is_symlink(directory))
                    scan(directory,files);
            }
        }
        {
            Statement owned(db_, "SELECT path FROM files");
            while (owned.step()) {
                const auto path = utf8Path(reinterpret_cast<const char*>(sqlite3_column_text(owned.get(), 0)));
                check_path(utf8String(path));
                std::error_code ec;
                if (std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)))
                    files.emplace_back(std::filesystem::last_write_time(path), utf8String(path),
                                       std::filesystem::file_size(path));
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& [time, file, size] : files)
            record(file, size);
        exec("DELETE FROM files WHERE path NOT IN (SELECT path FROM chunks);");
        evict();
        reconciled_ = true;
    }

    template<class Entries> void scan(const std::filesystem::path& base, Entries& files)
    {
        namespace fs = std::filesystem;
        for (auto it = fs::recursive_directory_iterator(base); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_symlink()) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->path().filename() != ".zarray" || !it->is_regular_file())
                continue;
            const auto array = it->path().parent_path();
            for (auto chunk = fs::recursive_directory_iterator(array); chunk != fs::recursive_directory_iterator(); ++chunk) {
                if (chunk->is_symlink()) {
                    chunk.disable_recursion_pending();
                    continue;
                }
                if (!chunk->is_regular_file())
                    continue;
                const auto key = utf8GenericString(chunk->path().lexically_relative(array));
                if (key.empty() || key.front() < '0' || key.front() > '9' ||
                    key.find_first_not_of("0123456789./") != std::string::npos)
                    continue;
                files.emplace_back(chunk->last_write_time(), utf8String(chunk->path()), chunk->file_size());
            }
        }
    }

    std::filesystem::path root_;
    sqlite3* db_ = nullptr;
    std::uint64_t pub_epoch_id_ = 0;
    std::mutex mutex_;
    bool reconciled_ = false;
    std::atomic<std::int64_t> min_free_bytes_{0};
    std::map<std::string, std::shared_ptr<HttpClient>> clients_;
    std::atomic<bool> low_space_{false}, low_space_warned_{false};
};

// Lightweight, read-only, fork-safe SQLite WAL reader for cross-process DiskCache
// publication state (`pub_state` and `pub_inodes`). Never creates database files,
// never acquires SQLite write locks, and never contends with DiskCache::mutex_.
class SqlitePubReader {
public:
    struct State {
        bool valid = false;
        std::uint64_t epoch_id = 0;
        std::uint64_t seq = 0;
        std::uint64_t evicted_max_seq = 0;
    };

    explicit SqlitePubReader(std::filesystem::path db_path) : db_path_(std::move(db_path)) {}
    ~SqlitePubReader()
    {
        if (db_ && pid_ == platform::process_id()) {
            close_locked();
        }
    }
    SqlitePubReader(const SqlitePubReader&) = delete;
    SqlitePubReader& operator=(const SqlitePubReader&) = delete;

    State read_state()
    {
        std::lock_guard lock(mutex_);
        if (!ensure_open_locked())
            return {};
        auto s = read_state_locked();
        if (!s.valid) {
            close_locked();
            if (ensure_open_locked())
                s = read_state_locked();
        }
        return s;
    }

    // Classifies `st` against a snapshot `(start_epoch, start_seq)`:
    // - returns `true` if proven published after `start_seq`;
    // - returns `false` if proven published at or before `start_seq`;
    // - returns `std::nullopt` if SQLite is unavailable, epoch changed, or `st` is not in `pub_inodes`.
    // Sets `out_unchanged = true` when `pub_state.seq == start_seq` (no SQLite writes since snapshot).
    // Sets `out_evicted_after = true` when `pub_state.evicted_max_seq > start_seq`.
    std::optional<bool> check_published_after(const platform::FileStat& st,
                                              std::uint64_t start_epoch, std::uint64_t start_seq,
                                              bool force_lookup,
                                              bool& out_evicted_after, bool& out_unchanged)
    {
        out_evicted_after = false;
        out_unchanged = false;
        if (start_epoch == 0)
            return std::nullopt;
        std::lock_guard lock(mutex_);
        if (!ensure_open_locked())
            return std::nullopt;
        auto cur = read_state_locked();
        if (!cur.valid) {
            close_locked();
            if (!ensure_open_locked())
                return std::nullopt;
            cur = read_state_locked();
        }
        if (!cur.valid || cur.epoch_id != start_epoch)
            return std::nullopt;
        if (cur.seq == start_seq) {
            out_unchanged = true;
            if (!force_lookup)
                return std::nullopt;
        }
        if (st.inode != 0 && stmt_lookup_) {
            sqlite3_reset(stmt_lookup_);
            sqlite3_clear_bindings(stmt_lookup_);
            sqlite3_bind_int64(stmt_lookup_, 1, static_cast<std::int64_t>(st.device));
            sqlite3_bind_int64(stmt_lookup_, 2, static_cast<std::int64_t>(st.inode));
            const int rc = sqlite3_step(stmt_lookup_);
            if (rc == SQLITE_ROW) {
                const std::int64_t size = sqlite3_column_int64(stmt_lookup_, 0);
                const std::int64_t ms = sqlite3_column_int64(stmt_lookup_, 1);
                const std::int64_t mns = sqlite3_column_int64(stmt_lookup_, 2);
                const std::int64_t cs = sqlite3_column_int64(stmt_lookup_, 3);
                const std::int64_t cns = sqlite3_column_int64(stmt_lookup_, 4);
                const std::uint64_t pseq = static_cast<std::uint64_t>(sqlite3_column_int64(stmt_lookup_, 5));
                sqlite3_reset(stmt_lookup_);
                if (size == st.size &&
                    ms == st.modified.seconds && mns == st.modified.nanoseconds &&
                    cs == st.changed.seconds && cns == st.changed.nanoseconds) {
                    return pseq > start_seq;
                }
            } else {
                sqlite3_reset(stmt_lookup_);
            }
        }
        out_evicted_after = cur.evicted_max_seq > start_seq;
        return std::nullopt;
    }

private:
    void close_locked()
    {
        if (stmt_state_) { sqlite3_finalize(stmt_state_); stmt_state_ = nullptr; }
        if (stmt_lookup_) { sqlite3_finalize(stmt_lookup_); stmt_lookup_ = nullptr; }
        if (db_) { sqlite3_close(db_); db_ = nullptr; }
    }

    bool ensure_open_locked()
    {
        const long pid = platform::process_id();
        if (db_ && pid_ != pid) {
            // Abandon inherited sqlite3 handle in forked child without closing it.
            db_ = nullptr;
            stmt_state_ = nullptr;
            stmt_lookup_ = nullptr;
            pid_ = pid;
        }
        if (db_) {
            if (!stmt_state_)
                prepare_stmts_locked();
            return stmt_state_ != nullptr;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(db_path_, ec) || ec)
            return false;
        const std::string path_str = utf8String(db_path_);
        if (sqlite3_open_v2(path_str.c_str(), &db_, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
            if (db_) { sqlite3_close(db_); db_ = nullptr; }
            return false;
        }
        pid_ = pid;
        sqlite3_busy_timeout(db_, 5000);
        prepare_stmts_locked();
        return stmt_state_ != nullptr;
    }

    void prepare_stmts_locked()
    {
        if (!db_)
            return;
        if (!stmt_state_) {
            if (sqlite3_prepare_v2(db_, "SELECT epoch_id,seq,evicted_max_seq FROM pub_state WHERE id=1",
                                   -1, &stmt_state_, nullptr) != SQLITE_OK) {
                if (stmt_state_) { sqlite3_finalize(stmt_state_); stmt_state_ = nullptr; }
                return;
            }
        }
        if (!stmt_lookup_) {
            if (sqlite3_prepare_v2(db_,
                                   "SELECT size,mtime_s,mtime_ns,ctime_s,ctime_ns,pub_seq "
                                   "FROM pub_inodes WHERE device=? AND inode=?",
                                   -1, &stmt_lookup_, nullptr) != SQLITE_OK) {
                if (stmt_lookup_) { sqlite3_finalize(stmt_lookup_); stmt_lookup_ = nullptr; }
            }
        }
    }

    State read_state_locked()
    {
        if (!stmt_state_)
            return {};
        sqlite3_reset(stmt_state_);
        const int rc = sqlite3_step(stmt_state_);
        State out{};
        if (rc == SQLITE_ROW) {
            out.valid = true;
            out.epoch_id = static_cast<std::uint64_t>(sqlite3_column_int64(stmt_state_, 0));
            out.seq = static_cast<std::uint64_t>(sqlite3_column_int64(stmt_state_, 1));
            out.evicted_max_seq = static_cast<std::uint64_t>(sqlite3_column_int64(stmt_state_, 2));
        }
        sqlite3_reset(stmt_state_);
        return out;
    }

    std::filesystem::path db_path_;
    long pid_ = platform::process_id();
    std::mutex mutex_;
    sqlite3* db_ = nullptr;
    sqlite3_stmt* stmt_state_ = nullptr;
    sqlite3_stmt* stmt_lookup_ = nullptr;
};

}  // namespace vcr
