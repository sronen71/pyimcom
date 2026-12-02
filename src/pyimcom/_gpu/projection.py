"""Parallel PyImcom PSF projection with no inter-run coordinate cache."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from threading import local
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class PsfSource:
    wcs: object
    evaluate: Callable[[np.ndarray, object], np.ndarray]
    inverse_options: dict | None = None


@dataclass(frozen=True)
class PsfGroup:
    wcs: object
    center: np.ndarray
    sources: dict[int, PsfSource]  # PSF table order
    circular: bool = False
    normalize: bool = False


class OrderedPsfProjection:
    """Bound the lookahead in first-use order and keep WCSLIB state thread-local."""

    def __init__(self, specs, psfgrp, interpolate, allocate, workers, *, fast_wcs=False):
        self.specs, self.psfgrp = specs, psfgrp
        self.interpolate, self.allocate = interpolate, allocate
        self.workers = workers
        self.fast_wcs = fast_wcs
        self.no_sip = np.empty((0, 0))
        self.thread = local()
        self.pending = deque()
        self.remaining = iter(specs)
        self.wait_seconds = self.worker_seconds = 0.0
        self.offsets = np.flip(psfgrp.yxo, axis=0).reshape(2, -1).T * psfgrp.dscale

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        for _ in range(2 * self.workers):
            self._submit()
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)

    def extend(self, specs):
        """Complete the order after submitting the first stamp's groups."""
        queued = {key for key, _ in self.pending}
        self.specs = specs
        self.remaining = (key for key in specs if key not in queued)
        for _ in range(2 * self.workers - len(self.pending)):
            self._submit()

    def _submit(self):
        key = next(self.remaining, None)
        if key is not None:
            self.pending.append((key, self.pool.submit(self._project, self.specs[key])))

    def _wcs(self, wcs):
        if not hasattr(self.thread, "wcs"):
            self.thread.wcs = {}
            self.thread.transforms = {}
        cache = self.thread.wcs
        key = id(wcs)
        if key not in cache:
            cache[key] = deepcopy(wcs)
        return cache[key]

    def _direct_offsets(self, output, native, group, center, options):
        from .projection_wcs import detector_offsets, projection_matrix

        if options.keys() - {"maxiter", "tolerance"}:
            return None
        key = id(output), id(native)
        transforms = self.thread.transforms
        if key not in transforms:
            transforms[key] = projection_matrix(output, native)
        matrix = transforms[key]
        if matrix is None:
            return None
        origin = native.all_world2pix(center, 0, **options)[0] + 1 - native.wcs.crpix
        a, b = (native.sip.a, native.sip.b) if native.sip else (self.no_sip, self.no_sip)
        xy, ok = detector_offsets(
            matrix,
            group.center + 1 - output.wcs.crpix,
            self.offsets,
            a,
            b,
            options.get("maxiter", 20),
            options.get("tolerance", 1e-4),
            origin,
            self.psfgrp.oversamp,
        )
        return xy[::-1] if ok else None

    def _project(self, group):
        start = perf_counter()
        ps = self.psfgrp
        output_wcs = self._wcs(group.wcs)
        center = output_wcs.all_pix2world(group.center[None], 0)
        if ps.psfsplit:
            cardinal = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]) * ps.oversamp
            world = output_wcs.all_pix2world(cardinal + group.center, 0)
        else:
            world = None
        arr = self.allocate((len(group.sources), ps.nsamp, ps.nsamp), np.float64)
        for k, source in enumerate(group.sources.values()):
            native = self._wcs(source.wcs)
            model = source.evaluate(center[0], native)
            options = source.inverse_options or {}
            if ps.psfsplit:
                coords = native.all_world2pix(world, 0, **options)
                pos = coords[:, ::-1] / 2 * ps.dscale
                yx = np.tensordot(pos[0] - pos[2], ps.yxo[1], axes=0) + np.tensordot(
                    pos[1] - pos[3], ps.yxo[0], axes=0
                )
            else:
                yx = (
                    self._direct_offsets(output_wcs, native, group, center, options)
                    if self.fast_wcs
                    else None
                )
                if yx is None:
                    if world is None:
                        world = output_wcs.all_pix2world(self.offsets + group.center, 0)
                    coords = native.all_world2pix(world, 0, **options) - native.all_world2pix(
                        center, 0, **options
                    )
                    yx = (coords * ps.oversamp)[:, ::-1].T
            ny, nx = model.shape
            x = yx[1].ravel() + (nx - 1) / 2 + 6
            y = yx[0].ravel() + (ny - 1) / 2 + 6
            out = arr[k].reshape(1, -1)
            out.fill(0.0)
            self.interpolate(np.pad(model, 6)[None], x, y, out)
        if group.circular:
            arr *= np.hypot(*ps.yxo) < ps.nc + 0.5
        if group.normalize:
            arr /= arr.sum(axis=(-2, -1))[:, None, None]
        return arr, perf_counter() - start

    def get(self, key):
        actual, job = self.pending.popleft()
        assert key == actual
        start = perf_counter()
        values, seconds = job.result()
        self.wait_seconds += perf_counter() - start
        self.worker_seconds += seconds
        self._submit()
        return values
