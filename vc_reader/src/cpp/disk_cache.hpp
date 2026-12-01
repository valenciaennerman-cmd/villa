// Cross-process FIFO budget for decoded chunk caches, plus the cache's publication log.
// Payloads are written to a temporary first; SQLite serializes accounting, eviction and the
// publication log, never the rename itself. Reads never wait on this index.
//
// Publication protocol (docs/source-reading.md, "Cache publication log"):
//   1. reserve:  one transaction charges the budget and records a pending row
//                (device, inode, size, target, token, pub_seq = 0) for the temporary file.
//   2. rename:   outside every lock and transaction; the file becomes visible here.
//   3. finalize: one transaction assigns the next pub_state.seq to the row.
// A reader's snapshot (SqlitePubReader::snapshot) reads pub_state and every pending row in one
// read transaction and stats each pending target, so a file renamed before the snapshot is
// pre-existing even while its finalize is still pending, failed, or killed, and a file renamed
// after it is recognisable from its pending or later-sequenced row. Pending rows are never
// deleted once their file may be visible: recover_pending() finalizes them.
// After every committed change of the log (and before any rename it allows) a writer stamps a
// fresh random token into <root>/.vc_reader_cache.sqlite3-pub (8 bytes, mapped by readers), so
// a reader learns whether the log changed since its snapshot without any read call or SQLite
// read transaction.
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
        std::size_t recovered = 0;
        try {
            gen_ = File(platform::open_file(root_ / ".vc_reader_cache.sqlite3-pub", O_RDWR | O_CREAT, 0644));
            platform::FileStat gst{};
            // Readers map the 8 bytes; extending never overwrites a token another writer stamped.
            if (!gen_ || platform::fstat(gen_.fd(), gst) != 0 || (gst.size < 8 && ::ftruncate(gen_.fd(), 8) != 0))
                throw std::system_error(errno, std::generic_category(), "open cache publication generation");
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
                // Pending-publication columns (pub_seq = 0): the target a reader's snapshot
                // stats, the temporary recovery checks, and the writer's ownership token.
                bool has_target = false;
                {
                    Statement cols(db_, "SELECT 1 FROM pragma_table_info('pub_inodes') WHERE name='target'");
                    has_target = cols.step();
                }
                if (!has_target)
                    exec("ALTER TABLE pub_inodes ADD COLUMN target TEXT;"
                         "ALTER TABLE pub_inodes ADD COLUMN tmp TEXT;"
                         "ALTER TABLE pub_inodes ADD COLUMN token INTEGER NOT NULL DEFAULT 0;");
                std::uint64_t seed_epoch = 0;
                while (seed_epoch == 0) seed_epoch = platform::random_u64();
                {
                    Statement init_pub(db_, "INSERT OR IGNORE INTO pub_state(id,epoch_id,seq,evicted_max_seq) VALUES(1,?,0,0)");
                    init_pub.integer(1, static_cast<std::int64_t>(seed_epoch));
                    init_pub.step();
                }
                pub_epoch_id_ = static_cast<std::uint64_t>(number("SELECT epoch_id FROM pub_state WHERE id=1"));
                recovered = recover_pending();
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
            if (recovered)
                bump_generation();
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
               const std::function<void(const platform::FileStat&)>& after_publish = {})
    {
        std::function<void(const PublishInfo&)> wrapped;
        if (after_publish)
            wrapped = [&](const PublishInfo& info) { after_publish(info.stat); };
        write_published(path, data, size, owned_file, wrapped);
    }

    // Same as write(), delivering the PublishInfo (post-rename FileStat, rename time and the
    // publication sequence the finalize assigned) to after_publish outside every lock. A chunk
    // the budget cannot admit (larger than it, or only in-flight reservations left to evict) is
    // served without caching. after_publish runs whenever the rename happened, also when the
    // finalize failed (its error is rethrown afterwards; the row then stays pending, which every
    // reader treats as published after its snapshot unless it saw the file at the snapshot).
    // PublishInfo::pub_seq is 0 then, and also when a later publication already took the row:
    // the log names no publication of this file, so nothing is recorded about it.
    void write_published(const std::string& path, const std::uint8_t* data, std::size_t size, bool owned_file = false,
                         const std::function<void(const PublishInfo&)>& after_publish = {})
    {
        check_path(path);
        if (!leaves_free_space(size))
            return;
        // The payload goes to its per-thread temporary outside the index's lock, so writers
        // only serialize on accounting, eviction and the log. Unpublished, it is unlinked.
        AtomicFile file(path);
        file.write(data, size);
        publish(file, path, static_cast<std::int64_t>(size), true, owned_file, after_publish);
    }

    // Publishes a zero-byte missing marker under this cache root through the same publication
    // log, without charging or evicting the chunk byte budget.
    void write_missing(const std::string& path,
                       const std::function<void(const PublishInfo&)>& after_publish = {})
    {
        check_path(path);
        if (!leaves_free_space(0))
            return;
        AtomicFile file(path);
        publish(file, path, 0, false, false, after_publish);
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

    // Finalized rows kept for readers; older ones are trimmed and covered by evicted_max_seq.
    // Pending rows (pub_seq = 0) are never trimmed: they are bounded by the writes in flight
    // plus abandoned temporaries younger than kAbandonedTemporaryNs.
    static constexpr std::uint64_t kMaxPubLogEntries = 8192;
    static constexpr std::int64_t kAbandonedTemporaryNs = 24LL * 3600 * 1000000000LL;

    struct Reservation {
        std::uint64_t device = 0, inode = 0;
        std::int64_t token = 0;
    };

    // Reservation and generation tokens come straight from the operating system's random source
    // on every call: no generator state a fork() could hand to two processes, so tokens stay
    // distinct across processes, threads, nested forks and restarts. Throws if the source fails
    // (the publication is then abandoned: the chunk is served without caching).
    static std::int64_t new_token()
    {
        std::int64_t t = 0;
        while (t == 0) t = static_cast<std::int64_t>(platform::random_u64() >> 1);
        return t;
    }

    // reserve -> rename -> finalize (see the top of this file).
    void publish(AtomicFile& file, const std::string& path, std::int64_t size, bool charge, bool owned_file,
                 const std::function<void(const PublishInfo&)>& after_publish)
    {
        platform::FileStat pre{};
        if (platform::fstat(file.fd(), pre) != 0)
            throw std::system_error(errno, std::generic_category(), "stat " + file.temporary_path());
        Reservation r{pre.device, pre.inode, new_token()};
        bool admitted = false;
        {
            std::lock_guard lock(mutex_);
            transaction([&] {
                if (charge) {
                    const auto available = number("SELECT max_bytes FROM budget WHERE id=1") - reserved_bytes();
                    if (size > available || !evict_to(available - size))
                        return;  // served without caching
                    record(path, size);
                    if (owned_file) {
                        Statement owned(db_, "INSERT OR IGNORE INTO files(path) VALUES(?)");
                        owned.text(1, path); owned.step();
                    }
                }
                if (r.inode != 0) {
                    // Replaces a row left by an unlinked file whose inode the temporary reuses.
                    Statement ps(db_,
                        "INSERT INTO pub_inodes(device,inode,size,mtime_s,mtime_ns,ctime_s,ctime_ns,pub_seq,target,tmp,token) "
                        "VALUES(?,?,?,?,?,?,?,0,?,?,?) ON CONFLICT(device,inode) DO UPDATE SET "
                        "size=excluded.size,mtime_s=excluded.mtime_s,mtime_ns=excluded.mtime_ns,ctime_s=excluded.ctime_s,"
                        "ctime_ns=excluded.ctime_ns,pub_seq=0,target=excluded.target,tmp=excluded.tmp,token=excluded.token");
                    ps.integer(1, static_cast<std::int64_t>(r.device));
                    ps.integer(2, static_cast<std::int64_t>(r.inode));
                    ps.integer(3, size);
                    ps.integer(4, pre.modified.seconds);
                    ps.integer(5, pre.modified.nanoseconds);
                    ps.integer(6, pre.changed.seconds);
                    ps.integer(7, pre.changed.nanoseconds);
                    ps.text(8, path);
                    ps.text(9, file.temporary_path());
                    ps.integer(10, r.token);
                    ps.step();
                }
                admitted = true;
            });
            // Before the rename: a reader whose snapshot preceded this reservation must see the
            // log as changed. If this fails the row stays pending without a rename (recovery).
            if (admitted)
                bump_generation();
        }
        if (!admitted)
            return;
        PublishInfo info{};
        info.pub_epoch_id = pub_epoch_id_;
        bool have_stat = false;
        try {
            have_stat = file.publish(false, &info.stat, &info.rename_ns);
        } catch (...) {
            // Not renamed: no reader can hold this file, so its reservation can go. Renamed
            // (an error after the rename): the row stays pending and recover_pending() ends it.
            if (!file.temporary_path().empty())
                abandon(r);
            throw;
        }
        std::exception_ptr failed;
        try {
            std::lock_guard lock(mutex_);
            std::uint64_t seq = 0;
            transaction([&] { seq = finalize(r, have_stat ? &info.stat : nullptr); });
            info.pub_seq = seq;  // only once committed: a rolled-back sequence names nothing
            bump_generation();
        } catch (...) {
            failed = std::current_exception();
        }
        if (after_publish && have_stat)
            after_publish(info);
        if (failed)
            std::rethrow_exception(failed);
    }

    void abandon(const Reservation& r) noexcept
    {
        if (r.inode == 0)
            return;
        try {
            std::lock_guard lock(mutex_);
            transaction([&] {
                Statement s(db_, "DELETE FROM pub_inodes WHERE device=? AND inode=? AND token=? AND pub_seq=0");
                s.integer(1, static_cast<std::int64_t>(r.device));
                s.integer(2, static_cast<std::int64_t>(r.inode));
                s.integer(3, r.token);
                s.step();
            });
            bump_generation();
        } catch (...) {}  // a pending row whose temporary is gone is finalized by recovery
    }

    // Assigns the next publication sequence to a pending row this reservation still owns.
    // `st` (post-rename identity) refines the row; without it the reserved identity stays.
    // Returns the sequence that names this publication in the log: the new one, the one a
    // recovery already gave it, or 0 when its row was since taken by a later publication that
    // reused the inode (the file is gone; nothing may be recorded about it).
    std::uint64_t finalize(const Reservation& r, const platform::FileStat* st)
    {
        exec("UPDATE pub_state SET seq=seq+1 WHERE id=1");
        const auto assigned = static_cast<std::uint64_t>(number("SELECT seq FROM pub_state WHERE id=1"));
        std::uint64_t pub_seq = assigned;
        if (r.inode != 0) {
            Statement ps(db_, st
                ? "UPDATE pub_inodes SET pub_seq=?,target=NULL,tmp=NULL,size=?,mtime_s=?,mtime_ns=?,ctime_s=?,ctime_ns=? "
                  "WHERE device=? AND inode=? AND token=? AND pub_seq=0"
                : "UPDATE pub_inodes SET pub_seq=?,target=NULL,tmp=NULL WHERE device=? AND inode=? AND token=? AND pub_seq=0");
            int i = 1;
            ps.integer(i++, static_cast<std::int64_t>(pub_seq));
            if (st) {
                ps.integer(i++, st->size);
                ps.integer(i++, st->modified.seconds);
                ps.integer(i++, st->modified.nanoseconds);
                ps.integer(i++, st->changed.seconds);
                ps.integer(i++, st->changed.nanoseconds);
            }
            ps.integer(i++, static_cast<std::int64_t>(r.device));
            ps.integer(i++, static_cast<std::int64_t>(r.inode));
            ps.integer(i++, r.token);
            ps.step();
            if (sqlite3_changes(db_) == 0) {
                Statement own(db_, "SELECT pub_seq FROM pub_inodes WHERE device=? AND inode=? AND token=?");
                own.integer(1, static_cast<std::int64_t>(r.device));
                own.integer(2, static_cast<std::int64_t>(r.inode));
                own.integer(3, r.token);
                pub_seq = own.step() ? static_cast<std::uint64_t>(sqlite3_column_int64(own.get(), 0)) : 0;
            }
        }
        if ((assigned & 255ULL) == 0 && assigned > kMaxPubLogEntries) {
            const auto cutoff = assigned - kMaxPubLogEntries;
            Statement del(db_, "DELETE FROM pub_inodes WHERE pub_seq > 0 AND pub_seq <= ?");
            del.integer(1, static_cast<std::int64_t>(cutoff));
            del.step();
            Statement wm(db_, "UPDATE pub_state SET evicted_max_seq=MAX(evicted_max_seq,?) WHERE id=1");
            wm.integer(1, static_cast<std::int64_t>(cutoff));
            wm.step();
        }
        return pub_seq;
    }

    // Ends pending rows left by writers that died or failed to finalize. A row is finalized
    // (never deleted: an active reader may hold its file) once its rename has provably happened
    // (the target has its identity) or can no longer happen (its temporary is gone). A temporary
    // still present belongs to a writer that may be alive, unless it is older than a day: then
    // it is removed first, which makes a later rename by a stalled writer fail instead.
    std::size_t recover_pending()
    {
        struct Pending {
            std::uint64_t device, inode;
            std::int64_t token;
            std::string target, tmp;
        };
        std::vector<Pending> rows;
        {
            Statement s(db_, "SELECT device,inode,token,target,tmp FROM pub_inodes WHERE pub_seq=0");
            while (s.step()) {
                const auto text = [&](int c) {
                    const auto* t = sqlite3_column_text(s.get(), c);
                    return t ? std::string(reinterpret_cast<const char*>(t)) : std::string();
                };
                rows.push_back({static_cast<std::uint64_t>(sqlite3_column_int64(s.get(), 0)),
                                static_cast<std::uint64_t>(sqlite3_column_int64(s.get(), 1)),
                                sqlite3_column_int64(s.get(), 2), text(3), text(4)});
            }
        }
        std::size_t ended = 0;
        for (const auto& p : rows) {
            const auto holds = [&](const std::string& file, platform::FileStat& st) {
                return !file.empty() && platform::stat_path(utf8Path(file), st) == 0 &&
                       st.device == p.device && st.inode == p.inode;
            };
            const Reservation r{p.device, p.inode, p.token};
            platform::FileStat st{};
            if (holds(p.target, st)) {
                finalize(r, &st);
                ++ended;
                continue;
            }
            if (holds(p.tmp, st)) {
                const std::int64_t age = current_realtime_ns() -
                    (st.modified.seconds * 1000000000LL + st.modified.nanoseconds);
                if (age < kAbandonedTemporaryNs)
                    continue;  // possibly a live writer between reserve and rename
                std::error_code ignored;
                std::filesystem::remove(utf8Path(p.tmp), ignored);
                if (holds(p.tmp, st))
                    continue;
            }
            // Renamed in the meantime, or renamed and since replaced, or never renamed.
            finalize(r, holds(p.target, st) ? &st : nullptr);
            ++ended;
        }
        return ended;
    }

    // Stamps a fresh token into the publication generation file (mutex_ held, after a commit).
    void bump_generation()
    {
        const std::int64_t token = new_token();
        if (::lseek(gen_.fd(), 0, SEEK_SET) != 0 ||
            static_cast<long long>(::write(gen_.fd(), &token, sizeof token)) != static_cast<long long>(sizeof token))
            throw std::system_error(errno, std::generic_category(), "write cache publication generation");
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

    // Evicts oldest first down to `limit`, never a target an in-flight publication reserved
    // (pending row). Whether it got there: only reserved chunks may be left over it.
    bool evict_to(std::int64_t limit)
    {
        while (number("SELECT total FROM budget WHERE id=1") > limit) {
            std::string path;
            {
                Statement s(db_, "SELECT path FROM chunks WHERE path NOT IN "
                                 "(SELECT target FROM pub_inodes WHERE pub_seq=0 AND target IS NOT NULL) "
                                 "ORDER BY age,path LIMIT 1");
                if (!s.step()) {
                    if (number("SELECT COUNT(*) FROM chunks") > 0)
                        return false;
                    throw std::runtime_error("disk cache accounting is inconsistent");
                }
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
        return true;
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
        // In-flight reservations whose rename has not happened yet keep their charge.
        exec("UPDATE budget SET clock=clock+1 WHERE id=1;"
             "INSERT OR IGNORE INTO chunks(path,size,age) SELECT target,size,(SELECT clock FROM budget WHERE id=1) "
             "FROM pub_inodes WHERE pub_seq=0 AND size>0 AND target IS NOT NULL;");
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
    File gen_;
    std::uint64_t pub_epoch_id_ = 0;
    std::mutex mutex_;
    bool reconciled_ = false;
    std::atomic<std::int64_t> min_free_bytes_{0};
    std::map<std::string, std::shared_ptr<HttpClient>> clients_;
    std::atomic<bool> low_space_{false}, low_space_warned_{false};
};

// Read-only, fork-safe view of one cache root's publication log (pub_state, pub_inodes) for
// readers. Never creates the database, never takes a write lock, never waits on DiskCache.
class SqlitePubReader {
public:
    struct State {
        bool valid = false;
        std::uint64_t epoch_id = 0;
        std::uint64_t seq = 0;
        std::uint64_t evicted_max_seq = 0;
    };

    // A pending publication at snapshot time: its target is statted by the reader. `token`
    // names the reservation, so a later publication reusing the inode is not mistaken for it.
    struct Pending {
        std::uint64_t device = 0;
        std::uint64_t inode = 0;
        std::string target;
        std::int64_t token = 0;
    };

    // pub_state and every pending row from one read transaction (one consistent point of the
    // log), plus the publication generation read before it (kUnknownGeneration: no fast path).
    struct Snapshot {
        State state;
        std::int64_t generation = kUnknownGeneration;
        std::vector<Pending> pending;
    };
    static constexpr std::int64_t kUnknownGeneration = std::numeric_limits<std::int64_t>::min();

    explicit SqlitePubReader(std::filesystem::path db_path) : db_path_(std::move(db_path)) {}
    ~SqlitePubReader()
    {
        if (db_ && pid_ == platform::process_id())
            close_locked();
    }
    SqlitePubReader(const SqlitePubReader&) = delete;
    SqlitePubReader& operator=(const SqlitePubReader&) = delete;

    const std::filesystem::path& db_path() const noexcept { return db_path_; }

    State read_state()
    {
        return snapshot(false).state;
    }

    // `with_pending` also lists pending rows. A database replaced at its path since it was
    // opened is reopened first, so the snapshot describes the index writers now use. An
    // unchanged generation (no committed log change since the last snapshot) reuses it.
    Snapshot snapshot(bool with_pending = true)
    {
        std::lock_guard lock(mutex_);
        Snapshot out;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ensure_open_locked(true))
                return out;
            out.generation = read_generation_locked();  // before the transaction: see check_published_after
            if (with_pending && out.generation != kUnknownGeneration && last_.state.valid &&
                last_.generation == out.generation)
                return last_;
            if (read_txn_locked([&] {
                    out.state = read_state_locked();
                    if (!out.state.valid)
                        return false;
                    if (with_pending) {
                        out.pending.clear();
                        sqlite3_reset(stmt_pending_);
                        int rc;
                        while ((rc = sqlite3_step(stmt_pending_)) == SQLITE_ROW) {
                            const auto* t = sqlite3_column_text(stmt_pending_, 2);
                            if (t)
                                out.pending.push_back({static_cast<std::uint64_t>(sqlite3_column_int64(stmt_pending_, 0)),
                                                       static_cast<std::uint64_t>(sqlite3_column_int64(stmt_pending_, 1)),
                                                       reinterpret_cast<const char*>(t),
                                                       sqlite3_column_int64(stmt_pending_, 3)});
                        }
                        sqlite3_reset(stmt_pending_);
                        if (rc != SQLITE_DONE)
                            return false;
                    }
                    return true;
                })) {
                if (with_pending)
                    last_ = out;
                return out;
            }
            close_locked();  // e.g. tables a newer writer added since this handle prepared
            out = {};
        }
        return out;
    }

    // Classifies `st` against a snapshot (start_epoch, start_seq):
    //   true    published after the snapshot (pending row, or finalized after start_seq), or the
    //           log the snapshot read is gone or replaced (fail closed);
    //   false   finalized at or before start_seq;
    //   nullopt no row for this file: pre-existing unless out_evicted_after (rows finalized after
    //           the snapshot were trimmed) or the caller's fallback says otherwise.
    // start_epoch == 0 means the log did not exist at the snapshot: every row is after it.
    // Fast path: with `snapshot_generation` known and `force_lookup` false, an unchanged
    // generation answers nullopt without SQLite and sets out_unchanged. Sound because every
    // reservation stamps a new generation after its commit and before its rename, and the
    // snapshot read the generation before its transaction: a file `st` (already open) renamed
    // after the snapshot either had its reservation in the snapshot (pending_unseen, decided by
    // the caller) or stamped a generation the snapshot did not see.
    std::optional<bool> check_published_after(const platform::FileStat& st,
                                              std::uint64_t start_epoch, std::uint64_t start_seq,
                                              bool force_lookup,
                                              bool& out_evicted_after, bool& out_unchanged,
                                              std::int64_t snapshot_generation = kUnknownGeneration)
    {
        out_evicted_after = false;
        out_unchanged = false;
        if (st.inode == 0)
            return std::nullopt;  // no file identity: the log cannot name this file
        std::lock_guard lock(mutex_);
        if (!ensure_open_locked(false))
            return start_epoch == 0 ? std::nullopt : std::optional<bool>(true);
        if (!force_lookup && snapshot_generation != kUnknownGeneration &&
            read_generation_locked() == snapshot_generation) {
            out_unchanged = true;
            return std::nullopt;
        }
        if (start_epoch != 0) {
            platform::FileStat now{};
            if (platform::stat_path(db_path_, now) != 0 || now.device != db_id_.device || now.inode != db_id_.inode)
                return true;  // the index was replaced after the snapshot: fail closed
        }
        Row row{};
        State cur{};
        if (!lookup_locked(st, row, cur))
            return start_epoch == 0 ? std::nullopt : std::optional<bool>(true);
        if (start_epoch != 0 && cur.epoch_id != start_epoch)
            return true;  // the index was replaced after the snapshot
        if (row.found) {
            // Pending now, and not a file the snapshot saw pending (the caller decided those):
            // reserved after the snapshot, or a stranger on the inode of an abandoned temporary.
            if (row.seq == 0)
                return true;
            if (row.describes(st))
                return row.seq > start_seq;
            // Another file on a logged inode (an older version or another tool wrote it after
            // the logged file was evicted). After a publication the snapshot did not see, so is
            // this file; otherwise the row says nothing about it.
            if (row.seq > start_seq)
                return true;
        }
        out_evicted_after = cur.evicted_max_seq > start_seq;
        return std::nullopt;
    }

    // Whether provenance recorded for publication (epoch, seq) may be used for `st`: false only
    // when the log shows that `st` is another publication (its inode's row names another
    // sequence of the same log, or no longer describes the file): an earlier or later file that
    // had the same identity (an inode reused within one timestamp tick). A record states which
    // revision holds the bytes it hashed (or a missing chunk), so using one of another
    // publication can at worst fail a read closed ("shard changed"); this check spares reads that
    // error. Whatever the log cannot tell (no sequence, no identity, log unreadable or replaced,
    // row trimmed) is left to the record's ordering: true.
    bool is_publication(const platform::FileStat& st, std::uint64_t epoch, std::uint64_t seq)
    {
        if (st.inode == 0 || epoch == 0 || seq == 0)
            return true;
        std::lock_guard lock(mutex_);
        if (!ensure_open_locked(true))
            return true;
        Row row{};
        State cur{};
        if (!lookup_locked(st, row, cur) || cur.epoch_id != epoch || !row.found)
            return true;
        return row.seq == seq && row.describes(st);
    }

    // Whether `st`, seen at its pending target during the snapshot under reservation `token`,
    // is still that publication. After an eviction a later publication can reuse the inode
    // with the same size; it reserved anew (another token, a new generation). False (another
    // publication, or the log cannot tell) makes the caller treat `st` as published after.
    bool same_publication(const platform::FileStat& st, std::int64_t token, std::uint64_t start_epoch,
                          std::uint64_t start_seq, std::int64_t snapshot_generation)
    {
        std::lock_guard lock(mutex_);
        if (!ensure_open_locked(false))
            return false;
        if (snapshot_generation != kUnknownGeneration && read_generation_locked() == snapshot_generation)
            return true;  // no reservation since the snapshot: nothing reused the inode
        platform::FileStat now{};
        if (platform::stat_path(db_path_, now) != 0 || now.device != db_id_.device || now.inode != db_id_.inode)
            return false;
        Row row{};
        State cur{};
        if (!lookup_locked(st, row, cur) || cur.epoch_id != start_epoch)
            return false;
        if (row.found)
            return row.token == token;
        return cur.evicted_max_seq <= start_seq;  // its row was trimmed: a reuse would have a row
    }

private:
    // One pub_inodes row: what a finalize recorded of the published file (post-rename size,
    // mtime, ctime), or a pending reservation's temporary as reserved.
    struct Row {
        bool found = false;
        std::int64_t size = 0;
        std::uint64_t seq = 0;
        std::int64_t token = 0;
        platform::FileTime modified{}, changed{};
        bool describes(const platform::FileStat& st) const noexcept
        {
            return size == st.size && modified.seconds == st.modified.seconds &&
                   modified.nanoseconds == st.modified.nanoseconds && changed.seconds == st.changed.seconds &&
                   changed.nanoseconds == st.changed.nanoseconds;
        }
    };

    // The row of `st`'s (device, inode) and the log state, from one read transaction.
    bool lookup_locked(const platform::FileStat& st, Row& row, State& cur)
    {
        return read_txn_locked([&] {
            sqlite3_reset(stmt_lookup_);
            sqlite3_bind_int64(stmt_lookup_, 1, static_cast<std::int64_t>(st.device));
            sqlite3_bind_int64(stmt_lookup_, 2, static_cast<std::int64_t>(st.inode));
            const int rc = sqlite3_step(stmt_lookup_);
            if (rc == SQLITE_ROW) {
                row.found = true;
                row.size = sqlite3_column_int64(stmt_lookup_, 0);
                row.seq = static_cast<std::uint64_t>(sqlite3_column_int64(stmt_lookup_, 1));
                row.token = sqlite3_column_int64(stmt_lookup_, 2);
                row.modified = {sqlite3_column_int64(stmt_lookup_, 3), sqlite3_column_int64(stmt_lookup_, 4)};
                row.changed = {sqlite3_column_int64(stmt_lookup_, 5), sqlite3_column_int64(stmt_lookup_, 6)};
            }
            sqlite3_reset(stmt_lookup_);
            if (rc != SQLITE_ROW && rc != SQLITE_DONE)
                return false;
            cur = read_state_locked();
            return cur.valid;
        });
    }

    void close_locked()
    {
        for (auto* stmt : {&stmt_state_, &stmt_lookup_, &stmt_pending_})
            if (*stmt) { sqlite3_finalize(*stmt); *stmt = nullptr; }
        if (db_) { sqlite3_close(db_); db_ = nullptr; }
        close_generation_locked();
        last_ = {};
    }

    void close_generation_locked()
    {
        if (gen_map_) { platform::unmap(gen_map_, sizeof(std::int64_t)); gen_map_ = nullptr; }
        if (gen_fd_ >= 0) { ::close(gen_fd_); gen_fd_ = -1; }
    }

    template <class F> bool read_txn_locked(F work)
    {
        if (sqlite3_exec(db_, "BEGIN", nullptr, nullptr, nullptr) != SQLITE_OK)
            return false;
        const bool ok = work();
        sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr);
        return ok;
    }

    bool ensure_open_locked(bool check_identity)
    {
        const long pid = platform::process_id();
        if (db_ && pid_ != pid) {
            // Abandon inherited sqlite3 handle in forked child without closing it.
            db_ = nullptr;
            stmt_state_ = stmt_lookup_ = stmt_pending_ = nullptr;
            close_generation_locked();
            last_ = {};
        }
        pid_ = pid;
        if (db_ && check_identity) {
            platform::FileStat now{};
            if (platform::stat_path(db_path_, now) != 0 || now.device != db_id_.device || now.inode != db_id_.inode)
                close_locked();
        }
        if (db_)
            return true;
        platform::FileStat id{};
        if (platform::stat_path(db_path_, id) != 0 || !id.regular)
            return false;
        const std::string path_str = utf8String(db_path_);
        if (sqlite3_open_v2(path_str.c_str(), &db_, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
            if (db_) { sqlite3_close(db_); db_ = nullptr; }
            return false;
        }
        db_id_ = id;
        sqlite3_busy_timeout(db_, 5000);
        const auto prepare = [&](const char* sql, sqlite3_stmt** stmt) {
            return sqlite3_prepare_v2(db_, sql, -1, stmt, nullptr) == SQLITE_OK;
        };
        if (!prepare("SELECT epoch_id,seq,evicted_max_seq FROM pub_state WHERE id=1", &stmt_state_) ||
            !prepare("SELECT size,pub_seq,token,mtime_s,mtime_ns,ctime_s,ctime_ns FROM pub_inodes "
                     "WHERE device=? AND inode=?", &stmt_lookup_) ||
            !prepare("SELECT device,inode,target,token FROM pub_inodes WHERE pub_seq=0", &stmt_pending_)) {
            close_locked();  // no publication log here (yet): an older index or a foreign file
            return false;
        }
        return true;
    }

    // The token last stamped into <index>-pub (0 before any), or kUnknownGeneration when the
    // file is absent, not yet sized by a writer of this version, or was unlinked (an index
    // reset) since it was mapped. A mapped load: no read call, nothing counted as file I/O.
    std::int64_t read_generation_locked()
    {
        if (!gen_map_) {
            close_generation_locked();
            gen_fd_ = platform::open_file(utf8Path(utf8String(db_path_) + "-pub"), O_RDONLY);
            platform::FileStat st{};
            if (gen_fd_ < 0 || platform::fstat(gen_fd_, st) != 0 || st.size < 8 ||
                !(gen_map_ = platform::map_read(gen_fd_, sizeof(std::int64_t)))) {
                close_generation_locked();
                return kUnknownGeneration;
            }
        }
        if (platform::unlinked(gen_fd_))
            return kUnknownGeneration;
        auto* word = reinterpret_cast<std::int64_t*>(const_cast<std::uint8_t*>(gen_map_));
        return std::atomic_ref<std::int64_t>(*word).load(std::memory_order_acquire);
    }

    State read_state_locked()
    {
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
    platform::FileStat db_id_{};
    int gen_fd_ = -1;
    const std::uint8_t* gen_map_ = nullptr;
    Snapshot last_;
    sqlite3_stmt* stmt_state_ = nullptr;
    sqlite3_stmt* stmt_lookup_ = nullptr;
    sqlite3_stmt* stmt_pending_ = nullptr;
};

// Adds one cache layer to a read's snapshot (docs/source-reading.md, "Cache publication log"):
// one read transaction of its log (state, pending publications), then a stat of
// each pending target. A pending file already at its target was visible before the read and is
// pre-existing whenever its finalize commits; one not there yet can only become visible after
// the snapshot. Without a readable log (`reader` null or no log yet), whatever log appears later
// at one of `late_candidates` (nearest first) records only publications after the snapshot.
// Never waits on writers.
inline void snapshot_layer(const std::string& layer_root, const std::shared_ptr<SqlitePubReader>& reader,
                           std::vector<std::filesystem::path> late_candidates, DiskVisibilitySnapshot& vis)
{
    DiskLayerSnapshot ls;
    ls.layer_root = layer_root;
    const auto snap = reader ? reader->snapshot() : SqlitePubReader::Snapshot{};
    if (snap.state.valid && snap.state.epoch_id != 0) {
        ls.has_sqlite = true;
        ls.sqlite_epoch_id = snap.state.epoch_id;
        ls.sqlite_start_seq = snap.state.seq;
        for (const auto& p : snap.pending) {
            platform::FileStat cur{};
            if (platform::stat_path(utf8Path(p.target), cur) == 0 && cur.regular &&
                cur.device == p.device && cur.inode == p.inode)
                vis.preexisting_inflight.push_back({cur, p.token});
            else
                vis.pending_unseen.emplace_back(p.device, p.inode);
        }
        ls.same_publication = [reader, gen = snap.generation, epoch = snap.state.epoch_id,
                               seq = snap.state.seq](const platform::FileStat& st, std::int64_t token) {
            return reader->same_publication(st, token, epoch, seq, gen);
        };
        ls.check_sqlite = [reader, gen = snap.generation](
                const platform::FileStat& st, std::uint64_t epoch, std::uint64_t start_seq,
                bool force_lookup, bool& evicted_after, bool& unchanged) {
            return reader->check_published_after(st, epoch, start_seq, force_lookup, evicted_after, unchanged, gen);
        };
    } else {
        struct LateLog {
            std::vector<std::filesystem::path> candidates;
            std::mutex mutex;
            std::shared_ptr<SqlitePubReader> reader;
        };
        auto late = std::make_shared<LateLog>();
        late->candidates = std::move(late_candidates);
        if (reader)
            late->candidates.insert(late->candidates.begin(), reader->db_path());
        ls.check_sqlite = [late](const platform::FileStat& st, std::uint64_t, std::uint64_t, bool,
                                 bool& evicted_after, bool& unchanged) -> std::optional<bool> {
            evicted_after = unchanged = false;
            std::shared_ptr<SqlitePubReader> r;
            {
                std::lock_guard lock(late->mutex);
                for (std::size_t i = 0; !late->reader && i < late->candidates.size(); ++i) {
                    platform::FileStat db{};
                    if (platform::stat_path(late->candidates[i], db) == 0 && db.regular)
                        late->reader = std::make_shared<SqlitePubReader>(late->candidates[i]);
                }
                r = late->reader;
            }
            if (!r)
                return std::nullopt;
            return r->check_published_after(st, 0, 0, true, evicted_after, unchanged);
        };
    }
    vis.layers.push_back(std::move(ls));
}

}  // namespace vcr
