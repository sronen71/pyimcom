"""Bounded CPU preparation of the same sampled PSF correlations as the GPU."""

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache
from itertools import combinations_with_replacement, groupby, product
from threading import Event, Lock, Semaphore
from typing import NamedTuple

import numpy as np
from scipy.fft import ifft, irfft, rfft2


def correlation_indices(sizes, pair):
    """PSF indices for an anchor pair, in overlap-table order."""
    a, b = pair
    left = range(sizes[a])
    if b is None:
        return list(product(left, (0,)))
    if a == b:
        return list(combinations_with_replacement(left, 2))
    return list(product(left, range(sizes[b])))


class _HostSpectra(NamedTuple):
    period: int
    native: np.ndarray
    full: np.ndarray


def native_fft_period(raw, halfwidth, full_period):
    """Choose an alias-free period from the exact nonzero projected support."""
    occupied = np.any(raw, axis=0)
    radius = 0
    for axis in (0, 1):
        positions = np.flatnonzero(occupied.any(axis=1 - axis))
        if positions.size:
            center = occupied.shape[axis] // 2
            radius = max(radius, center - positions[0], positions[-1] - center)
    # Two PSFs within this radius have no correlation outside ±2*radius.
    # No periodic copy can reach the requested lags when N-halfwidth > 2*radius.
    need = max(*occupied.shape, 2 * radius + halfwidth + 1)
    return next((n for n in (384, 416, 448, 480, 512, 528, 560, 576) if need <= n < full_period), full_period)


def native_correlation_windows(tiles, pairs, halfwidth, scale):
    """Bounds in padded lag-table coordinates for every requested native PSF pair."""
    boxes = {}
    for xy, anchor, _ in tiles.values():
        if len(xy):
            low, high = xy.min(axis=0), xy.max(axis=0)
            if anchor in boxes:
                low, high = np.minimum(boxes[anchor][0], low), np.maximum(boxes[anchor][1], high)
            boxes[anchor] = low, high
    width = 2 * halfwidth + 13
    windows = {}
    for a, b in pairs:
        # A table is sampled at (position_a - position_b)/scale + halfwidth + 6.
        # D5512 reads floor(position)-4 through floor(position)+5. Keep one
        # extra tap on either side for the alternate origin used in a dense replay.
        low = (boxes[a][0] - boxes[b][1]) / scale + halfwidth + 6
        high = (boxes[a][1] - boxes[b][0]) / scale + halfwidth + 6
        x0, y0 = np.clip(np.floor(low) - 5, 0, width - 1).astype(int)
        x1, y1 = np.maximum(np.clip(np.ceil(high) + 7, 1, width), [x0 + 1, y0 + 1]).astype(int)
        windows[a, b] = y0, y1, x0, x1
    return windows


@cache
def _table_packer():
    from numba import njit

    @njit(nogil=True, cache=True)
    def pack(field, out, period, first_lag, columns, dest_y, dest_x):
        for y in range(field.shape[0]):
            for x in range(columns):
                lag = first_lag + x
                value = field[y, lag + period if lag < 0 else lag]
                high = np.float32(value)
                out[dest_y + y, dest_x + x, 0] = high
                out[dest_y + y, dest_x + x, 1] = np.float32(value - np.float64(high))

    return pack


def warmup_host_correlations():
    """Compile the packer with unrelated data."""
    _table_packer()(np.zeros((9, 16)), np.zeros((21, 21, 2), dtype=np.float32), 16, -4, 9, 6, 6)


def host_correlation_tables(left, right, pairs, period, halfwidth, allocate, window=None):
    """Return FP64 correlations as high/low pairs, with the usual zero margin.

    Input spectra are contiguous in the first inverse-transform direction.
    The second transform only needs rows at retained vertical lags.
    """
    pack = _table_packer()
    width = 2 * halfwidth + 13
    y0, y1, x0, x1 = (0, width, 0, width) if window is None else window
    out = allocate((len(pairs), y1 - y0, x1 - x0, 2), np.float32)
    out.fill(0)
    tables = out.view(np.uint64).reshape(out.shape[:3])
    center = halfwidth + 6
    first_y, last_y = max(6, y0) - center, min(width - 6, y1) - center
    first_x, last_x = max(6, x0) - center, min(width - 6, x1) - center
    if last_y <= first_y or last_x <= first_x:
        return tables
    spectrum = np.empty((period // 2 + 1, period), dtype=np.complex128)
    crop = np.empty((last_y - first_y, period // 2 + 1), dtype=np.complex128)
    negative = max(0, min(last_y, 0) - first_y)
    for k, (i, j) in enumerate(pairs):
        np.conjugate(right[j], out=spectrum)
        np.multiply(spectrum, left[i], out=spectrum)
        along_y = ifft(spectrum, axis=-1, overwrite_x=True)
        if negative:
            start = period + first_y
            crop[:negative] = along_y[:, start : start + negative].T
        if negative < len(crop):
            crop[negative:] = along_y[:, max(0, first_y) : last_y].T
        field = irfft(crop, n=period, axis=-1, overwrite_x=True)
        pack(field, out[k], period, first_x, last_x - first_x, first_y + center - y0, first_x + center - x0)
    return tables


class HostCorrelationPrep:
    """Look ahead in stamp order and offer tables without blocking the GPU."""

    def __init__(
        self, projection, stamp_anchors, sizes, target, period, halfwidth, allocate, workers, windows=None
    ):
        self.projection, self.sizes, self.allocate = projection, sizes, allocate
        self.period, self.halfwidth, self.workers = period, halfwidth, workers
        self.frames = tuple(keys for keys, _ in groupby(a for a in stamp_anchors if a))
        self.remaining = Counter(a for frame in self.frames for a in frame)
        self.target = Future()
        target_full = np.ascontiguousarray(target.T)[None]
        self.target.set_result((None, _HostSpectra(period, target_full, target_full)))
        self.projected = {key: Future() for key in self.remaining}
        self.pending, self.consumed = {}, set()
        self.lock, self.stop = Lock(), Event()
        self.lookahead = Semaphore(workers + 4)
        self.pending_bytes = 0
        self.max_pending_bytes = 2**31
        self.windows = {} if windows is None else windows
        self.full_window = (0, 2 * halfwidth + 13, 0, 2 * halfwidth + 13)
        self.used = self.missed = 0

    def __enter__(self):
        with ExitStack() as stack:
            self.forward_pool = ThreadPoolExecutor(max_workers=2)
            stack.callback(self.forward_pool.shutdown, cancel_futures=True)
            self.table_pool = ThreadPoolExecutor(max_workers=self.workers)
            stack.callback(self.table_pool.shutdown, cancel_futures=True)
            scheduler = ThreadPoolExecutor(max_workers=1)
            stack.callback(scheduler.shutdown, cancel_futures=True)
            self.controller = scheduler.submit(self._plan)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, error_type, *_):
        self.stop.set()
        self.lookahead.release()
        self.stack.close()
        if error_type is None:
            self.controller.result()

    def _forward(self, raw):
        frequency = rfft2(raw, s=(self.period,) * 2, axes=(-2, -1))
        pinned = self.allocate(frequency.shape, frequency.dtype)
        np.copyto(pinned, frequency)
        full = np.ascontiguousarray(frequency.swapaxes(-2, -1))
        period = native_fft_period(raw, self.halfwidth, self.period)
        native = (
            full
            if period == self.period
            else np.ascontiguousarray(rfft2(raw, s=(period, period), axes=(-2, -1)).swapaxes(-2, -1))
        )
        return pinned, _HostSpectra(period, native, full)

    def _make(self, left, right, indices, window):
        a, b = left.result()[1], right.result()[1]
        fa, fb, period = (
            (a.native, b.native, a.period) if a.period == b.period else (a.full, b.full, self.period)
        )
        return host_correlation_tables(fa, fb, indices, period, self.halfwidth, self.allocate, window)

    def _plan(self):
        spectra, seen = {}, set()
        try:
            for frame, anchors in enumerate(self.frames):
                self.lookahead.acquire()
                if self.stop.is_set():
                    break
                for anchor in anchors:
                    if anchor not in spectra:
                        raw = self.projection.get(anchor)
                        spectra[anchor] = self.forward_pool.submit(self._forward, raw)
                        self.projected[anchor].set_result((raw, spectra[anchor]))
                # Let the GPU start immediately. Later frames can overlap
                # CPU table assembly with the independent stamp solves.
                if frame >= 2:
                    for i, a in enumerate(anchors):
                        for b in (None, *anchors[i:]):
                            pair = a, b
                            if pair in seen:
                                continue
                            seen.add(pair)
                            indices = correlation_indices(self.sizes, pair)
                            window = self.windows.get(pair, self.full_window)
                            y0, y1, x0, x1 = window
                            size = len(indices) * 8 * (y1 - y0) * (x1 - x0)
                            with self.lock:
                                if (
                                    pair in self.consumed
                                    or self.pending_bytes + size > self.max_pending_bytes
                                ):
                                    continue
                                right = self.target if b is None else spectra[b]
                                job = self.table_pool.submit(self._make, spectra[a], right, indices, window)
                                self.pending[pair] = job, size, len(indices)
                                self.pending_bytes += size
                for anchor in anchors:
                    self.remaining[anchor] -= 1
                    if not self.remaining[anchor]:
                        del spectra[anchor]
        except BaseException as error:
            for future in self.projected.copy().values():
                if not future.done():
                    future.set_exception(error)
            raise

    def group(self, anchor):
        raw, job = self.projected[anchor].result()
        del self.projected[anchor]
        if job.done():
            return None, job.result()[0]
        return raw, None

    def advance(self):
        self.lookahead.release()

    def _release(self, size):
        with self.lock:
            self.pending_bytes -= size

    def take(self, pair):
        """Use a finished CPU job or leave the whole pair to the GPU."""
        with self.lock:
            self.consumed.add(pair)
            item = self.pending.pop(pair, None)
        if item is None:
            return None
        job, size, count = item
        if job.done():
            self._release(size)
            result = job.result()
            self.used += len(result)
            return result
        self.missed += count
        job.cancel()
        job.add_done_callback(lambda _: self._release(size))
        return None
