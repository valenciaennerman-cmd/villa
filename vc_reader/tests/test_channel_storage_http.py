"""Selective channel transport uses the existing range/ETag fixtures."""
import hashlib
import numpy as np
import pickle
import multiprocessing
import threading
import unittest

from test_source_storage import RemoteFixtureCase
from vc_reader.reader import MemoryCache, ZarrReader
from vc_reader.reader.writer import ZarrWriter


def fork_channel_registration(reader, connection):
    try:
        connection.send((reader.cache_channels, int(reader[5, 0, 0, 0])))
    except BaseException as error:
        connection.send(error)
    finally:
        connection.close()
class ChannelStorageHttpTests(RemoteFixtureCase):
    def make_volume(self, name, version, sharded=False):
        shape = (7, 64, 64, 64)
        data = (np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) // 17 % 251).astype(np.uint8)
        writer = ZarrWriter.create(self.root/name, shape=shape, chunks=shape,
                                  dtype='u1', compressor='blosc', cname='zstd', level=3,
                                  version=version, separator='/', shards=shape if sharded else None)
        writer[:] = data
        return data

    def test_partial_ranges_and_shared_channel_policy(self):
        for version, sharded in [(2, False), (3, False), (3, True)]:
            with self.subTest(version=version, sharded=sharded):
                name = f'v{version}-{sharded}'
                data = self.make_volume(name, version, sharded)
                cache = MemoryCache(8 << 20)
                with ZarrReader.open(self.url+'/'+name, memory_cache=cache, threads=1) as reader:
                    reader.request_channel_cache([4, 5])
                    regions = [(4, slice(None), slice(None), slice(None)),
                               (5, slice(None), slice(None), slice(None))]
                    got = reader.read_many(regions)
                    for channel, value in zip([4, 5], got):
                        np.testing.assert_array_equal(value, data[channel])
                    floats = reader.read_many(regions, dtype=np.float32)
                    for channel, value in zip([4, 5], floats):
                        np.testing.assert_array_equal(value, data[channel].astype(np.float32))
                    first = reader.stats()
                    # An independent user sees the same volume policy and extends it.
                    with ZarrReader.open(self.url+'/'+name, memory_cache=cache, threads=1) as other:
                        self.assertEqual(other.cache_channels, [4, 5])
                        other.request_channel_cache([6])
                        self.assertEqual(reader.cache_channels, [4, 5, 6])
                        restored = pickle.loads(pickle.dumps(reader))
                        self.assertEqual(restored.cache_channels, [4, 5, 6])
                        restored.close()
                        np.testing.assert_array_equal(other[4], data[4])
                        self.assertEqual(other.stats()['remote_fetches'], 0)
                    np.testing.assert_array_equal(reader[5], data[5])
                    self.assertEqual(reader.stats()['remote_fetches'], first['remote_fetches'])
                    self.assertLessEqual(cache.nbytes, 3*64**3)
                    # Reading the whole chunk remains value-exact after partial caching.
                    np.testing.assert_array_equal(reader[:], data)
                    self.assertLess(first['remote_bytes'], reader.stats()['remote_bytes'])

    def test_channel_ranges_preserve_revision_check(self):
        self.make_volume('changing', 3)
        payload = next(p for p in (self.root/'changing'/'c').rglob('*') if p.is_file())
        calls = 0

        def change_after_header(handler):
            nonlocal calls
            if '/changing/c/' in handler.path and handler.headers.get('Range'):
                calls += 1
                if calls == 2:
                    contents = bytearray(payload.read_bytes())
                    contents[-1] ^= 1
                    payload.write_bytes(contents)
            return False

        self.server.request_hook = change_after_header
        with ZarrReader.open(self.url+'/changing', memory_cache=8 << 20, threads=1) as reader:
            reader.request_channel_cache([4])
            with self.assertRaisesRegex(RuntimeError, '412|changed'):
                reader[4]

    @unittest.skipUnless('fork' in multiprocessing.get_all_start_methods(), 'fork is unavailable')
    def test_fork_preserves_shared_and_later_channel_requests(self):
        data = self.make_volume('fork-policy', 3)
        url = self.url+'/fork-policy'
        with ZarrReader.open(url, threads=1) as first, \
             ZarrReader.open(url, threads=1) as stale, \
             ZarrReader.open(url, threads=1) as passive:
            stale.request_channel_cache([4])
            first.request_channel_cache([5])
            # passive never requested channels; stale's own snapshot is only [4].
            for reader in (passive, stale):
                context = multiprocessing.get_context('fork')
                parent, child = context.Pipe()
                process = context.Process(target=fork_channel_registration, args=(reader, child))
                process.start()
                child.close()
                try:
                    self.assertTrue(parent.poll(20), 'forked channel reader did not return')
                    result = parent.recv()
                    if isinstance(result, BaseException):
                        raise result
                    self.assertEqual(result, ([4, 5], int(data[5, 0, 0, 0])))
                finally:
                    parent.close()
                    process.join(5)
                    if process.is_alive():
                        process.terminate()
                        process.join()
                self.assertEqual(process.exitcode, 0)

    def test_sharded_concurrent_channel_refresh_on_pre_read_replacement(self):
        # Sharded 4D Blosc array with 2 shards along axis 1 (each shard holds 3 chunks along axis 3).
        # Prime shard 0 (v1), visit shard 1 so shard 0 is retained, replace shard 0 v1 -> v2,
        # then read channel 4 from two chunks of shard 0 concurrently (threads=2) -> must share
        # the single pre-commit refresh and both return v2 without spurious HTTP 412.
        shape = (7, 16, 16, 48)
        chunks = (7, 8, 16, 16)
        shards = (7, 8, 16, 48)
        v1 = np.full(shape, 17, dtype=np.uint8)
        v2 = np.full(shape, 73, dtype=np.uint8)
        for name, arr in (('chan-shared-refresh', v1), ('chan-shared-refresh-v2', v2)):
            w = ZarrWriter.create(
                self.root / name, shape=shape, chunks=chunks, dtype='u1',
                compressor='blosc', cname='zstd', level=1, version=3, separator='/', shards=shards,
            )
            w[:] = arr
        shard0 = self.root / 'chan-shared-refresh' / 'c/0/0/0/0'
        v1_etag = '"' + hashlib.sha256(shard0.read_bytes()).hexdigest() + '"'
        v2_bytes = (self.root / 'chan-shared-refresh-v2' / 'c/0/0/0/0').read_bytes()

        barrier = threading.Barrier(2, timeout=5)
        v1_hits = 0
        v2_suffix_gets = 0
        lock = threading.Lock()

        def hook(handler):
            nonlocal v1_hits, v2_suffix_gets
            if handler.path == '/chan-shared-refresh/c/0/0/0/0':
                rng = handler.headers.get('Range') or ''
                if rng.startswith('bytes=-'):
                    with lock:
                        v2_suffix_gets += 1
                elif handler.headers.get('If-Match') == v1_etag:
                    with lock:
                        v1_hits += 1
                    try:
                        barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
            return False

        with ZarrReader.open(self.url + '/chan-shared-refresh', memory_cache=None, threads=2) as reader:
            reader.request_channel_cache([4])
            # Prime shard 0 (chunk 0) then visit shard 1 so shard 0 is retained in indexes_.
            self.assertEqual(int(reader[4, 0, 0, 0]), 17)
            self.assertEqual(int(reader[4, 8, 0, 0]), 17)
            # Replace shard 0 v1 -> v2 before concurrent read_many on chunks 1 & 2 of shard 0.
            shard0.write_bytes(v2_bytes)
            self.server.request_hook = hook
            try:
                out = reader.read_many([
                    (4, slice(0, 1), slice(0, 1), slice(16, 17)),
                    (4, slice(0, 1), slice(0, 1), slice(32, 33)),
                ])
            finally:
                self.server.request_hook = None
            self.assertEqual(v1_hits, 2)
            self.assertEqual(v2_suffix_gets, 1)
            self.assertEqual([int(x[0, 0, 0]) for x in out], [73, 73])

    def test_sharded_selective_channels_absent_etag_bounded_and_detects_change(self):
        # Multiple chunks in one shard without ETag on the selective-channel path must
        # avoid per-chunk redundant index fetches on a stable server while still detecting
        # Last-Modified changes on subsequent channel range reads.
        shape = (4, 8, 8, 64)
        chunks = (4, 8, 8, 8)
        shards = (4, 8, 8, 64)
        data = np.full(shape, 41, dtype=np.uint8)
        name = 'chan-absent-etag-b11'
        w = ZarrWriter.create(
            self.root / name, shape=shape, chunks=chunks, dtype='u1',
            compressor='blosc', cname='zstd', level=1, version=3, separator='/', shards=shards,
        )
        w[:] = data
        shard_blob = (self.root / name / 'c/0/0/0/0').read_bytes()
        sels = [(2, slice(0, 1), slice(0, 1), slice(i * 8, i * 8 + 1)) for i in range(8)]

        idx_reqs = 0
        mutate = False
        pay_reqs = 0
        lock = threading.Lock()

        def serve_chan(handler):
            nonlocal idx_reqs, pay_reqs
            if handler.path != f'/{name}/c/0/0/0/0':
                return False
            rng = handler.headers.get('Range') or ''
            is_idx = rng.startswith('bytes=-')
            with lock:
                if is_idx:
                    idx_reqs += 1
                else:
                    pay_reqs += 1
                cur_pay = pay_reqs
            spec = rng.removeprefix('bytes=')
            if spec.startswith('-'):
                n = int(spec[1:])
                s, e = len(shard_blob) - n, len(shard_blob) - 1
            else:
                a, b = spec.split('-')
                s, e = int(a), int(b)
            part = shard_blob[s:e + 1]
            handler.send_response(206)
            lm = 'Thu, 26 Nov 2026 00:00:02 GMT' if (mutate and not is_idx and cur_pay >= 2) else 'Thu, 26 Nov 2026 00:00:01 GMT'
            handler.send_header('Last-Modified', lm)
            handler.send_header('Content-Range', f'bytes {s}-{e}/{len(shard_blob)}')
            handler.send_header('Content-Length', str(len(part)))
            handler.end_headers()
            handler.wfile.write(part)
            return True

        self.server.request_hook = serve_chan
        try:
            with ZarrReader.open(self.url + '/' + name, memory_cache=None, threads=1) as reader:
                reader.request_channel_cache([2])
                out = reader.read_many(sels)
                self.assertEqual([int(x[0, 0, 0]) for x in out], [41] * 8)
                self.assertEqual(idx_reqs, 1)
                mutate = True
                pay_reqs = 0
                with self.assertRaisesRegex(RuntimeError, 'changed'):
                    reader.read_many(sels[:3])
        finally:
            self.server.request_hook = None

    def test_sharded_single_chunk_multichannel_join_enforces_revision_consistency(self):
        # Joining an in-flight channel 0 fetch (rev A) and then fetching channel 1 after the
        # shard switches to rev B must reject mixed-revision channels even for a single-chunk read,
        # while a compatible concurrent channel publication remains usable without extra HTTP fetches.
        shape = (2, 1, 1, 8)
        chunks = (2, 1, 1, 4)
        shards = (2, 1, 1, 8)
        v1 = np.zeros(shape, dtype=np.uint8)
        v1[0] = 10
        v1[1] = 11
        v2 = np.zeros(shape, dtype=np.uint8)
        v2[0] = 100
        v2[1] = 101
        for name, arr in (('chan-single-mix', v1), ('chan-single-mix-v2', v2)):
            w = ZarrWriter.create(
                self.root / name, shape=shape, chunks=chunks, dtype='u1',
                compressor=None, version=3, separator='/', shards=shards,
            )
            w[:] = arr
        shard_path = self.root / 'chan-single-mix' / 'c/0/0/0/0'
        v1_bytes = shard_path.read_bytes()
        v1_etag = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
        v2_bytes = (self.root / 'chan-single-mix-v2' / 'c/0/0/0/0').read_bytes()

        ch0_entered = threading.Event()
        release_ch0 = threading.Event()
        held_once = False

        def hook(handler):
            nonlocal held_once
            if handler.path == '/chan-single-mix/c/0/0/0/0':
                rng = handler.headers.get('Range') or ''
                if rng == 'bytes=0-3' and not held_once:
                    held_once = True
                    ch0_entered.set()
                    release_ch0.wait(timeout=10)
                    handler.send_response(206)
                    handler.send_header('ETag', v1_etag)
                    handler.send_header('Content-Range', f'bytes 0-3/{len(v1_bytes)}')
                    handler.send_header('Content-Length', '4')
                    handler.end_headers()
                    handler.wfile.write(v1_bytes[:4])
                    return True
            return False

        self.server.request_hook = hook
        try:
            mc = MemoryCache(2 << 20)
            with ZarrReader.open(self.url + '/chan-single-mix', memory_cache=mc, threads=1, connections=2) as owner, \
                 ZarrReader.open(self.url + '/chan-single-mix', memory_cache=mc, threads=1, connections=2) as reader:
                owner.request_channel_cache([0])
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_owner = pool.submit(lambda: int(owner[0, 0, 0, 0]))
                    self.assertTrue(ch0_entered.wait(timeout=10))
                    f_reader = pool.submit(lambda: reader[0:2, 0:1, 0:1, 0:1].reshape(-1).tolist())
                    threading.Event().wait(0.05)
                    shard_path.write_bytes(v2_bytes)
                    release_ch0.set()
                    self.assertEqual(f_owner.result(timeout=10), 10)
                    with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                        f_reader.result(timeout=10)
        finally:
            release_ch0.set()
            self.server.request_hook = None

    @unittest.skipUnless(hasattr(__import__('os'), 'mkfifo'), 'POSIX mkfifo required')
    def test_sharded_channel_prepass_rejects_post_snapshot_publications(self):
        # Channel-mode prepass must reject channel-cache or disk-cache entries published after
        # ReadSession's snapshot while keeping genuine pre-existing channel/disk entries trusted.
        import os
        from concurrent.futures import ThreadPoolExecutor

        shape = (2, 1, 1, 16)
        chunks = (2, 1, 1, 4)
        shards = (2, 1, 1, 16)
        v1 = np.zeros(shape, dtype=np.uint8)
        v2 = np.zeros(shape, dtype=np.uint8)
        for i in range(4):
            v1[0, 0, 0, i * 4:(i + 1) * 4] = 10 + i
            v1[1, 0, 0, i * 4:(i + 1) * 4] = 20 + i
            v2[0, 0, 0, i * 4:(i + 1) * 4] = 110 + i
            v2[1, 0, 0, i * 4:(i + 1) * 4] = 120 + i
        for name, arr in (('chan-prepass', v1), ('chan-prepass-v2', v2)):
            w = ZarrWriter.create(
                self.root / name, shape=shape, chunks=chunks, dtype='u1',
                compressor=None, version=3, separator='/', shards=shards,
            )
            w[:] = arr
        v1_bytes = (self.root / 'chan-prepass' / 'c/0/0/0/0').read_bytes()
        v2_bytes = (self.root / 'chan-prepass-v2' / 'c/0/0/0/0').read_bytes()
        etag_v1 = '"' + hashlib.sha256(v1_bytes).hexdigest() + '"'
        etag_v2 = '"' + hashlib.sha256(v2_bytes).hexdigest() + '"'
        url = self.url + '/chan-prepass'
        sels = [np.s_[0:1, 0:1, 0:1, i * 4:i * 4 + 1] for i in range(4)]

        probe_dir = self.cache / 'chan-prepass-probe'
        with ZarrReader.open(url, cache_dir=probe_dir, threads=1, memory_cache=None) as pr:
            self.assertEqual(int(pr[0, 0, 0, 0]), 10)
        chunk0_rel = next(p.relative_to(probe_dir) for p in probe_dir.rglob('*') if p.is_file() and p.name == '0')
        ns_rel = chunk0_rel.parent.parent.parent.parent  # <ns>/0/0/0/0 -> <ns>

        for mode in ('memory', 'disk'):
            for compatible in (False, True):
                with self.subTest(mode=mode, compatible=compatible):
                    state = {'v': 1 if compatible else 2}

                    def serve_chan_prepass(handler):
                        if handler.path != '/chan-prepass/c/0/0/0/0':
                            return False
                        rng = handler.headers.get('Range') or ''
                        blob, tag = (v1_bytes, etag_v1) if state['v'] == 1 else (v2_bytes, etag_v2)
                        im = handler.headers.get('If-Match')
                        if im and im != tag:
                            handler.send_error(412)
                            return True
                        spec = rng.removeprefix('bytes=')
                        if spec.startswith('-'):
                            n = int(spec[1:])
                            s, e = len(blob) - n, len(blob) - 1
                        else:
                            a, b = spec.split('-')
                            s, e = int(a), int(b)
                        part = blob[s:e + 1]
                        handler.send_response(206)
                        handler.send_header('ETag', tag)
                        handler.send_header('Content-Range', f'bytes {s}-{e}/{len(blob)}')
                        handler.send_header('Content-Length', str(len(part)))
                        handler.end_headers()
                        handler.wfile.write(part)
                        return True

                    cdir = self.cache / f'chan-prepass-{mode}-{int(compatible)}'
                    fifo0 = cdir / ns_rel / '0/0/0/0'
                    fifo1 = cdir / ns_rel / '0/0/0/1'
                    fifo0.parent.mkdir(parents=True, exist_ok=True)
                    os.mkfifo(fifo0)
                    os.mkfifo(fifo1)
                    mc = MemoryCache(2 << 20) if mode == 'memory' else None

                    self.server.request_hook = serve_chan_prepass
                    wfd0 = wfd1 = -1
                    try:
                        if compatible:
                            state['v'] = 2
                            if mode == 'memory':
                                with ZarrReader.open(url, threads=1, memory_cache=mc) as seed_r:
                                    seed_r.request_channel_cache([0])
                                    self.assertEqual(int(seed_r[0, 0, 0, 8]), 112)
                            else:
                                with ZarrReader.open(url, cache_dir=cdir, threads=1, memory_cache=None) as seed_r:
                                    self.assertEqual(seed_r[0:2, 0, 0, 8].tolist(), [112, 122])
                            state['v'] = 1

                        with ZarrReader.open(url, cache_dir=cdir, threads=1, connections=2, memory_cache=mc) as reader, \
                             ThreadPoolExecutor(max_workers=1) as ex:
                            reader.request_channel_cache([0])
                            fut = ex.submit(lambda: reader.read_many(sels))
                            threading.Event().wait(0.05)
                            self.assertFalse(fut.done())

                            if mode == 'memory':
                                with ZarrReader.open(url, threads=1, memory_cache=mc) as wr:
                                    wr.request_channel_cache([0])
                                    self.assertEqual(int(wr[0, 0, 0, 12]), 13 if compatible else 113)
                            else:
                                with ZarrReader.open(url, cache_dir=cdir, threads=1, memory_cache=None) as wr:
                                    self.assertEqual(
                                        wr[0:2, 0, 0, 12].tolist(),
                                        [13, 23] if compatible else [113, 123],
                                    )

                            state['v'] = 1
                            wfd0 = os.open(fifo0, os.O_WRONLY | os.O_NONBLOCK)
                            wfd1 = os.open(fifo1, os.O_WRONLY | os.O_NONBLOCK)
                            fifo0.unlink()
                            fifo1.unlink()
                            os.close(wfd0); wfd0 = -1
                            os.close(wfd1); wfd1 = -1

                            if compatible:
                                out = fut.result(timeout=15)
                                self.assertEqual([int(b[0, 0, 0, 0]) for b in out], [10, 11, 112, 13])
                            else:
                                with self.assertRaisesRegex(RuntimeError, 'changed|412'):
                                    fut.result(timeout=15)
                    finally:
                        for fp, fd in ((fifo0, wfd0), (fifo1, wfd1)):
                            if fp.exists():
                                try:
                                    if fd < 0:
                                        fd = os.open(fp, os.O_WRONLY | os.O_NONBLOCK)
                                except OSError:
                                    pass
                                try:
                                    fp.unlink()
                                except OSError:
                                    pass
                            if fd >= 0:
                                os.close(fd)
                        self.server.request_hook = None


if __name__ == '__main__':
    unittest.main()
