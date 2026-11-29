"""Ordered frame hashes with bounded, CPU-parallel checksum work.

Source adapters are read only by the calling thread. SHA-256 releases the GIL
for image-sized buffers; workers never share file handles or mutable frames.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct

import numpy as np

from planetrecon.memory import total_ram_bytes, virtual_bytes

HASH_METHOD = 'sha256-frames-v1'
LEGACY_HASH_METHOD = 'sha256-stream-v1'


def _cancel(should_cancel):
    if should_cancel and should_cancel():
        raise InterruptedError('preprocessing cache verification cancelled')


def _update(digest, frame):
    digest.update(frame.dtype.str.encode())
    digest.update(memoryview(frame).cast('B'))


def _hash_batch(frames, should_cancel):
    hashes = bytearray()
    for frame in frames:
        _cancel(should_cancel)
        digest = hashlib.sha256()
        _update(digest, frame)
        hashes.extend(digest.digest())
    return bytes(hashes)


class FrameHasher:
    """The HASH_METHOD digest of frames fed in capture order, hashed on worker threads.

    Lets a pass that already reads every frame (preprocessing) hash them as it goes, so
    the capture is not read again. Frames are copied before queued hashing: the caller
    may reuse or modify them after ``add``. Bounded by half of RAM (and the process
    allowance), like ``pixel_hash``, which uses this class.
    """

    def __init__(self, total, config, should_cancel=None, on_progress=None, *, include_legacy=False):
        self.total, self.config = int(total), config
        self.should_cancel, self.on_progress = should_cancel, on_progress
        self.root = hashlib.sha256(HASH_METHOD.encode() + b'\0' + struct.pack('<Q', self.total))
        self.legacy = hashlib.sha256() if include_legacy else None
        self.pending, self.frames, self.pool = deque(), [], None
        self.added = self.done = self.reported = 0
        self.stride = max(1, self.total // 100)
        self.window = max(1, min(config.threads, self.total))
        self.batch_frames = max(1, config.batch_frames)
        if on_progress:
            on_progress(0, self.total)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _setup(self, frame_bytes):
        # Keep all requested workers, reducing batch size before concurrency
        # when a memory ceiling constrains queued work.
        budget = (total_ram_bytes() or frame_bytes * self.window * 2) // 2
        if self.config.max_ram_bytes is not None:
            budget = min(budget, max(0, self.config.max_ram_bytes - virtual_bytes()) // 2)
        capacity = max(1, budget // max(1, frame_bytes))
        self.window = min(self.window, capacity)
        self.batch_frames = max(1, min(self.batch_frames, (4 * 1024**2) // max(1, frame_bytes),
                                       capacity // self.window))
        if self.window > 1:
            self.pool = ThreadPoolExecutor(max_workers=self.window, thread_name_prefix='planetrecon-hash')
        else:
            self.batch_frames = 1

    def _report(self):
        if self.on_progress and (self.done - self.reported >= self.stride or self.done == self.total):
            self.on_progress(self.done, self.total)
            self.reported = self.done

    def _finish(self):
        count, future = self.pending.popleft()
        self.root.update(future.result())
        self.done += count
        _cancel(self.should_cancel)
        self._report()

    def add(self, frame):
        """The next frame in capture order (as ``read_raw`` returns it)."""
        _cancel(self.should_cancel)
        if self.added >= self.total:
            raise ValueError('more frames hashed than the capture holds')
        if self.added == 0:
            frame = np.ascontiguousarray(frame)
            self._setup(frame.nbytes)
            if self.pool is not None:
                # Own worker input; serial hashing finishes before the caller continues.
                frame = frame.copy()
        elif self.pool is not None:
            frame = np.array(frame, copy=True, order='C')
        else:
            frame = np.ascontiguousarray(frame)
        if self.legacy is not None:
            _update(self.legacy, frame)
        self.frames.append(frame)
        self.added += 1
        if len(self.frames) == self.batch_frames or self.added == self.total:
            frames, self.frames = self.frames, []
            if self.pool is None:
                self.root.update(_hash_batch(frames, self.should_cancel))
                self.done += len(frames)
                self._report()
            else:
                self.pending.append((len(frames), self.pool.submit(_hash_batch, frames, self.should_cancel)))
            if len(self.pending) >= self.window:
                self._finish()

    def hexdigest(self):
        if self.added != self.total:
            raise ValueError(f'capture hash incomplete: {self.added} of {self.total} frames')
        while self.pending:
            self._finish()
        _cancel(self.should_cancel)
        return self.root.hexdigest()

    def close(self):
        for _, future in self.pending:
            future.cancel()
        self.pending.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def pixel_hash(source, config, should_cancel=None, on_progress=None, *,
               method=HASH_METHOD, include_legacy=False):
    """Return (pixel digest, optional legacy digest), independent of concurrency.

    Leaves hash dtype plus observed pixels; the root hashes a domain marker,
    frame count and every leaf in capture order. Batch size is scheduling only.
    A legacy digest can be computed during the same read pass for cache migration.
    """
    if method not in (HASH_METHOD, LEGACY_HASH_METHOD):
        raise ValueError(f'unknown capture checksum method: {method}')
    total = source.n_frames()
    if method == LEGACY_HASH_METHOD:
        stride = max(1, total // 100)
        if on_progress:
            on_progress(0, total)
        _cancel(should_cancel)
        legacy = hashlib.sha256()
        for i in range(total):
            _cancel(should_cancel)
            _update(legacy, np.ascontiguousarray(source.read_raw(i)))
            if on_progress and ((i + 1) % stride == 0 or i + 1 == total):
                on_progress(i + 1, total)
        _cancel(should_cancel)
        return legacy.hexdigest(), legacy.hexdigest()
    _cancel(should_cancel)
    with FrameHasher(total, config, should_cancel, on_progress, include_legacy=include_legacy) as hasher:
        for i in range(total):
            hasher.add(source.read_raw(i))
        digest = hasher.hexdigest()
    return digest, None if hasher.legacy is None else hasher.legacy.hexdigest()
