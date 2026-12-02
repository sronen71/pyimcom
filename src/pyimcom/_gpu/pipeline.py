"""Overlapped CUDA assembly, Cholesky solves, and result transfers."""

import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import irfft2, rfft2

from .adjoint import (
    AdjointUnavailable,
    joint_rhs_kernel,
    solve_adjoint_products,
    stationarity_kernel,
)
from .encoded_overlap import OverlapEncoder
from .mode_cuda import PackedResidual
from .modes import GaussianImcomWeightSolver, PanelImcomWeightSolver
from .overlap_cuda import (
    NativePairCache,
    PackedOverlapTables,
    correlation_fft_size,
    native_table_descriptors,
    overlap_kernels,
)
from .overlap_host import (
    HostCorrelationPrep,
    correlation_indices,
    native_correlation_windows,
    warmup_host_correlations,
)
from .projection import OrderedPsfProjection, PsfGroup, PsfSource
from .refinement import RefinementInfo
from .regularization import solve_regularization_nodes, solve_single_node


def _overlap_cache_plan(stamp_anchors, group_sizes, nfft, table_width):
    """Count references and size the tables whose lifetimes overlap."""
    group_refs, pair_refs = Counter(), Counter()
    group_windows, pair_windows = {}, {}
    for i, anchors in enumerate(stamp_anchors):
        for a in anchors:
            group_refs[a] += 1
            group_windows[a] = group_windows.get(a, (i, i))[0], i
        for pair in combinations_with_replacement(anchors, 2):
            pair_refs[pair] += 1
            pair_windows[pair] = pair_windows.get(pair, (i, i))[0], i
    changes = np.zeros(len(stamp_anchors) + 1, dtype=np.int64)
    plane = 8 * table_width**2
    spectrum = 16 * nfft * (nfft // 2 + 1)
    for a, (first, last) in group_windows.items():
        size = (spectrum + plane) * group_sizes[a]  # FFTs and input-to-target planes
        changes[first] += size
        changes[last + 1] -= size
    for (a, b), (first, last) in pair_windows.items():
        na, nb = group_sizes[a], group_sizes[b]
        size = plane * (na * (na + 1) // 2 if a == b else na * nb)
        changes[first] += size
        changes[last + 1] -= size
    return group_refs, pair_refs, int(changes.cumsum().max())


def _choose_solve_streams(version, free, cache_bytes, largest, width, *, fast, compact, cap, n_nodes=1):
    if version != 131001:
        return 1
    supported = (4 if compact else 3) if fast else 2
    stamp_bytes = (16 if compact else 24) * largest**2 + (40 + 8 * (n_nodes - 1)) * largest * width**2
    # Budget for queued assemblies and stream-ordered allocations as well as
    # the working solve. Leave fixed space for FFTs and CUDA library scratch.
    per_stream = (5 * stamp_bytes + 1) // 2
    available = free - cache_bytes - 9 * 2**28
    fit = max(1, available // per_stream)
    return min(supported, fit, cap if cap is not None else supported)


def _host_fft_workers():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    # Projection and transfers have bounded queues. FFT workers can use the
    # same CPUs while those queues wait for the GPU.
    return min(8, max(0, cores - 1))


@cache
def _configure_cuda_waits():
    """Let waiting CUDA workers sleep when the runner owns a fresh context."""
    try:
        from cuda.bindings import driver
    except ImportError:
        return
    success = driver.CUresult.CUDA_SUCCESS
    if driver.cuInit(0)[0] != success:
        return
    status, current = driver.cuCtxGetCurrent()
    if status != success or int(current):
        return
    status, device = driver.cuDeviceGet(0)
    if status == success:
        status, flags, active = driver.cuDevicePrimaryCtxGetState(device)
        if status == success and not active:
            policy = driver.CUctx_flags
            driver.cuDevicePrimaryCtxSetFlags(
                device, (flags & ~int(policy.CU_CTX_SCHED_MASK)) | int(policy.CU_CTX_SCHED_BLOCKING_SYNC)
            )


class OverlapAtlas:
    """A rolling cache of projected groups, correlation planes and native Gram tiles."""

    def __init__(
        self,
        cp,
        ps,
        groups,
        tiles,
        geometry,
        projection,
        target,
        c,
        kappac,
        width,
        cache,
        *,
        leakage_limit,
        noise_limit,
        fft_grid=None,
        encode=False,
        host_workers=0,
    ):
        self.cp = cp
        local = {}
        for key, spec in groups.items():
            ids = list(spec.sources)
            mapping = np.full(max(ids) + 1, -1, dtype=np.int32)
            mapping[ids] = np.arange(len(ids), dtype=np.int32)
            local[key] = mapping
        self.tiles = {k: (xy, anchor, local[anchor][labels]) for k, (xy, anchor, labels) in tiles.items()}
        assert all(np.all(labels >= 0) for _, _, labels in self.tiles.values())
        self.projection, self.width = projection, width
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.groups, self.pairs, self.cross = {}, {}, {}
        self.pending_spectra = {}
        self.gpu_spectrum_groups = 0
        self.host_spectrum_uploads = 0
        self.active_key, self.active = None, None
        self.uploads = deque()
        self.projected_groups = self.correlation_planes = self.interpolated_entries = 0
        self.encoded_stamps = 0
        self.replays = []
        self.profile = bool(os.environ.get("IMCOM_PROFILE"))
        self.events = []
        self.adjoint_rejections = Counter()
        self.adjoint_refinements = Counter()
        self.assemble_host_seconds = self.gram_host_seconds = 0.0
        self.nc, self.scale = np.int32(ps.PSFOvl.nc), np.float64(ps.PSFGrp.dscale)
        self.c, self.kappac = c, kappac
        self.penalty = c * float(kappac[0])
        self.leakage_limit, self.noise_limit = leakage_limit, noise_limit
        if len(kappac) > 1:
            from ..lakernel import build_reduced_T_wrap

            self.select_weights = build_reduced_T_wrap
        routine_path = Path(ps.__file__).with_name("routine.py")
        self.gram_kernel, self.cached_gram, self.cross_kernel, pair_kernel = overlap_kernels(
            cp, routine_path, width, self.scale, windowed=True
        )
        self.encoder = (
            OverlapEncoder(cp, routine_path, windowed=True, mirror_factor=False) if encode else None
        )
        self.native = NativePairCache(cp, pair_kernel, self.tiles, (rows for rows, _ in geometry), cache)
        psf_width = ps.PSFGrp.nsamp
        nfft = correlation_fft_size(psf_width, int(self.nc)) if fft_grid is None else fft_grid
        if nfft % 2 or nfft < psf_width + int(self.nc):
            raise ValueError("correlation grid does not cover the required lags")
        self.pack = PackedOverlapTables(cp, nfft, int(self.nc))
        stamp_anchors = [self.anchors(selected) for selected, _ in geometry]
        self.group_sizes = {k: len(v.sources) for k, v in groups.items()}
        self.group_refs, self.pair_refs, rolling_bytes = _overlap_cache_plan(
            stamp_anchors, self.group_sizes, nfft, self.pack.width
        )
        self.windows = native_correlation_windows(self.tiles, self.pair_refs, int(self.nc), self.scale)
        self.full_window = (0, self.pack.width, 0, self.pack.width)
        self.cache_bytes = (
            rolling_bytes + 8 * self.native.arena_size + sum(20 * len(xy) for xy, _, _ in self.tiles.values())
        )
        # PyImcom retains only the target spectrum. Recover its original
        # sampled support before padding to the smaller correlation grid.
        target_psf = irfft2(target, s=(ps.PSFGrp.nfft,) * 2)[:psf_width, :psf_width]
        spectrum = rfft2(target_psf, s=(nfft, nfft))
        with self.stream:
            self.target = cp.asarray(spectrum)
        self.host = None
        if host_workers:
            from cupyx import empty_pinned

            self.host = HostCorrelationPrep(
                projection,
                stamp_anchors,
                self.group_sizes,
                spectrum,
                nfft,
                int(self.nc),
                empty_pinned,
                host_workers,
                self.windows,
            )

    def anchors(self, selections):
        return tuple(sorted({self.tiles[k][1] for k, _ in selections}))

    def _upload(self, host):
        device = self.cp.asarray(host)
        # Keep the pinned input alive through the asynchronous copy.
        self.uploads.append((self.stream.record(), host))
        while self.uploads and self.uploads[0][0].done:
            self.uploads.popleft()
        return device

    def spectrum(self, key):
        if key not in self.groups:
            raw, spectrum = self.pending_spectra.pop(key)
            if spectrum is None:
                nfft = self.pack.nfft
                self.groups[key] = self.cp.fft.rfft2(self._upload(raw), s=(nfft, nfft))
            else:
                self.groups[key] = self._upload(spectrum)
                self.host_spectrum_uploads += 1
            self.gpu_spectrum_groups += 1
        return self.groups[key]

    def _new_tables(self, planes, windows, key):
        if self.host:
            values = self.host.take(key)
            if values is not None:
                self.correlation_planes += len(values)
                return self._upload(values)
        a = self.spectrum(key[0])
        b = self.target if key[1] is None else self.spectrum(key[1])
        pairs = correlation_indices(self.group_sizes, key)
        window = self.windows.get(key, self.full_window)
        y0, y1, x0, x1 = window
        a_stride = a.strides[0]
        tables = self.cp.empty((len(pairs), y1 - y0, x1 - x0), dtype=self.cp.uint64)
        windows.extend([window] * len(pairs))
        for k, (i, j) in enumerate(pairs):
            planes.append(
                (
                    a.data.ptr + i * a_stride,
                    b.data.ptr + j * a_stride,
                    tables.data.ptr + k * tables.strides[0],
                )
            )
        return tables

    def _activate(self, anchors):
        if self.active_key == anchors:
            return self.active
        cp = self.cp
        # Consume projections in first-use order. A group whose tables all
        # arrive from the CPU never needs a spectrum in device memory.
        for a in anchors:
            if a not in self.groups and a not in self.pending_spectra:
                self.pending_spectra[a] = self.host.group(a) if self.host else (self.projection.get(a), None)
                self.projected_groups += 1
        if self.host:
            self.host.advance()
        ends = np.r_[0, np.cumsum([self.group_sizes[a] for a in anchors])]
        npsf = int(ends[-1])
        lookup = np.empty((npsf, npsf, 2), dtype=np.uint64)
        offsets = {}
        cross = np.empty(npsf, dtype=np.uint64)
        planes, windows = [], []
        for i, a in enumerate(anchors):
            offsets[a] = ends[i]
            if a not in self.cross:
                self.cross[a] = self._new_tables(planes, windows, (a, None))
            v = self.cross[a]
            cross[ends[i] : ends[i + 1]] = v.data.ptr + np.arange(len(v), dtype=np.uint64) * v.strides[0]
            for j, b in enumerate(anchors[i:], i):
                pair = a, b
                if pair not in self.pairs:
                    v = self._new_tables(planes, windows, pair)
                    y0, _, x0, _ = self.windows[pair]
                    self.pairs[pair] = v, native_table_descriptors(v, y0, x0)
                _, descriptors = self.pairs[pair]
                if i == j:
                    u, w = np.triu_indices(self.group_sizes[a])
                    lookup[ends[i] + u, ends[i] + w] = descriptors
                else:
                    lookup[ends[i] : ends[i + 1], ends[j] : ends[j + 1]] = descriptors.reshape(
                        self.group_sizes[a], self.group_sizes[b], 2
                    )
        self.pack(planes, windows)
        self.correlation_planes += len(planes)
        self.active_key = anchors
        self.active = cp.asarray(lookup[np.triu_indices(npsf)]), cp.asarray(cross), offsets, npsf
        return self.active

    def prepare(self, geometry, columns=None):
        start = perf_counter()
        cp = self.cp
        selections, target = geometry
        with self.stream:
            start_cuda = self.stream.record() if self.profile else None
            anchors = self.anchors(selections)
            planes, cross, offsets, npsf = self._activate(anchors)
            end_tables = self.stream.record() if self.profile else None
            center = (target[0] + target[-1]) / 2
            xy, labels = [], []
            for key, rows in selections:
                points, anchor, exposures = self.tiles[key]
                group = exposures + np.int32(offsets[anchor])
                xy.append(points if rows is None else points[rows])
                labels.append(group if rows is None else group[rows])
            xy = cp.asarray(np.concatenate(xy) - center)
            target_xy = cp.asarray((target if columns is None else target[columns.ravel()]) - center)
            g = cp.asarray(np.concatenate(labels))
            s, n, nc = np.int32(self.pack.width), len(xy), self.nc
            inv_ds = np.float64(1 / self.scale)
            start_gram = perf_counter()
            gathered = self.native.gather(selections, offsets, planes, npsf, s, nc, inv_ds)
            tiles = (n + 31) // 32
            if self.encoder is not None and PackedResidual.supports(n):
                # A replay after eviction needs the original planes, but not
                # the native tile arena, which can already be reused.
                retained = tuple(self.pairs[p] for p in combinations_with_replacement(anchors, 2))

                def replay(_retained=retained):
                    self.replays.append(None)
                    dense = cp.empty((n, n), dtype=cp.float64)
                    self.gram_kernel(
                        (tiles, tiles),
                        (32, 8),
                        (planes, xy, g, dense, s, np.int32(n), np.int32(npsf), nc, inv_ds),
                    )
                    return dense

                gram = self.encoder(planes, xy, g, s, npsf, nc, inv_ds, self.penalty, gathered, replay)
                self.encoded_stamps += 1
            else:
                gram = cp.empty((n, n), dtype=cp.float64)
                kernel = self.cached_gram if gathered else self.gram_kernel
                kernel(
                    (tiles, tiles),
                    (32, 8),
                    (planes, xy, g, gram, s, np.int32(n), np.int32(npsf), nc, inv_ds) + gathered,
                )
            self.native.release(selections)
            self.gram_host_seconds += perf_counter() - start_gram
            self.interpolated_entries += n * (n + 1) // 2
            end_gram = self.stream.record()
            rhs = self.cross_kernel(
                cross,
                xy / self.scale,
                target_xy / self.scale,
                g,
                s,
                np.int32(n),
                nc,
                size=n * len(target_xy),
                shape=None if columns is None else columns.shape,
            ).reshape(len(target_xy), n)
            for a in anchors:
                self.group_refs[a] -= 1
                if not self.group_refs[a]:
                    self.groups.pop(a, None)
                    self.pending_spectra.pop(a, None)
                    del self.cross[a]
            for pair in combinations_with_replacement(anchors, 2):
                self.pair_refs[pair] -= 1
                if not self.pair_refs[pair]:
                    del self.pairs[pair]
            ready = self.stream.record()
        if self.profile:
            self.events.append(("tables", start_cuda, end_tables))
            self.events.append(("native_gram", end_tables, end_gram))
            self.events.append(("rhs", end_gram, ready))
        self.assemble_host_seconds += perf_counter() - start
        return gram, rhs, ready, end_gram

    def weights(self, stamp, prepared, *, solver, adjoint_inputs=None):
        cp = self.cp
        gram, rhs, ready, gram_ready = prepared
        cp.cuda.get_current_stream().wait_event(gram_ready)
        e = cp.cuda.get_current_stream().record() if self.profile else None
        if len(self.kappac) > 1:
            cp.cuda.get_current_stream().wait_event(ready)
            if not len(rhs):
                values = (cp.zeros_like(rhs, dtype=cp.float32),) + tuple(
                    cp.empty(0, dtype=cp.float32) for _ in range(3)
                )
                return values, ()
            values = None
            if adjoint_inputs is not None and not getattr(solver, "adjoint_disabled", False):
                try:
                    data, n_exposures = adjoint_inputs(stamp)
                    values = solve_adjoint_products(
                        solver,
                        gram,
                        rhs.T,
                        data,
                        n_exposures,
                        c=self.c,
                        kappac=self.kappac,
                        leakage_limit=self.leakage_limit,
                        noise_limit=self.noise_limit,
                        select=self.select_weights,
                    )
                    self.adjoint_refinements.update(values.refined_nodes)
                    info = tuple(RefinementInfo(1, None, False, used_adjoint=True) for _ in self.kappac)
                except (
                    AdjointUnavailable,
                    cp.linalg.LinAlgError,
                    cp.cuda.memory.OutOfMemoryError,
                    solver.blas.CUBLASError,
                ) as exc:
                    # Repeated speculation is not useful after the numerical
                    # fast-path checks have failed. Keep the original solve.
                    solver.adjoint_disabled = True
                    reason = str(exc) if isinstance(exc, AdjointUnavailable) else type(exc).__name__
                    self.adjoint_rejections[reason] += 1
            if values is None:
                values, info = solve_regularization_nodes(
                    solver,
                    gram,
                    rhs.T,
                    c=self.c,
                    kappac=self.kappac,
                    leakage_limit=self.leakage_limit,
                    noise_limit=self.noise_limit,
                    select=self.select_weights,
                )
            if self.profile:
                self.events.append(("solve", e, cp.cuda.get_current_stream().record()))
            return values, info
        w, info = solve_single_node(
            solver,
            gram,
            rhs.T,
            self.penalty,
            overwrite_overlap=True,
            enforce_tolerance=self.certify,
            fp32_output=True,
            targets_ready=ready,
        )
        if self.profile:
            self.events.append(("solve", e, cp.cuda.get_current_stream().record()))
        if info.used_mode_basis:
            noise, dot = solver.weight_diagnostics
        else:
            noise, dot = cp.sum(w * w, axis=0), cp.sum(w * rhs.T, axis=0)
        return (
            w.T.astype(cp.float32, order="C", copy=False),
            (1 - (dot + self.penalty * noise) / self.c).astype(cp.float32),
            noise.astype(cp.float32),
            cp.full(len(rhs), self.penalty, dtype=cp.float32),
        ), (info,)

    def synchronize(self):
        self.stream.synchronize()
        self.uploads.clear()


def project_psfs(specs, ps, workers, *, fast_wcs=False):
    from cupyx import empty_pinned
    from numba import njit

    from pyimcom.routine import iD5512C

    _configure_cuda_waits()
    interpolate = njit(nogil=True, cache=True)(iD5512C.py_func)
    return OrderedPsfProjection(specs, ps.PSFGrp, interpolate, empty_pinned, workers, fast_wcs=fast_wcs)


def run_gpu(
    stamps,
    geometry,
    groups,
    tiles,
    *,
    ps,
    target,
    c,
    kappac,
    width,
    sigma,
    leakage_limit,
    noise_limit,
    widths,
    workers,
    certify,
    stationary,
    cache,
    render,
    collect,
    finish=None,
    fft_grid=None,
    projection=None,
    max_solve_streams=None,
    axis_scale=None,
    output_columns=None,
    adjoint_inputs=None,
):
    """Solve in stamp order, yielding (None, None, 0.) when no pixels are selected."""
    no_pixels = (None, None, 0.0)
    if not any(selections for selections, _ in geometry):
        # No PSF projection, overlap assembly or GPU context is needed.
        return collect(no_pixels for _ in geometry), dict(
            solve_streams=0,
            projected_groups=0,
            cached_correlation_planes=0,
            cached_native_pairs=0,
            correction_widths=widths,
        )

    import cupy as cp
    from cupy_backends.cuda.libs import cublas

    _configure_cuda_waits()
    device_id = cp.cuda.Device().id
    adaptive = len(kappac) > 1

    def finish_with_inputs(stamp, products, _prepared):
        # Gram and RHS allocations belong to the atlas stream. Retain them
        # until the dependent output download has finished.
        return finish(stamp, products)

    class Lane:
        def __enter__(self):
            self.thread = ThreadPoolExecutor(max_workers=1)
            try:
                self.thread.submit(self.open).result()
            except BaseException:
                self.thread.shutdown()
                raise
            return self

        def open(self):
            cp.cuda.Device(device_id).use()
            self.stream = cp.cuda.Stream(non_blocking=True)
            with self.stream, cp.cuda.using_allocator(pool.malloc):
                self.solver = make_solver()

        def close(self):
            with self.stream:
                self.solver.close()

        def __exit__(self, *_):
            try:
                self.thread.submit(self.close).result()
            finally:
                self.thread.shutdown()

        def products(self, stamp, prepared, columns):
            with self.stream, cp.cuda.using_allocator(pool.malloc):
                start = perf_counter()
                weights, info = atlas.weights(
                    stamp, prepared, solver=self.solver, adjoint_inputs=adjoint_inputs
                )
                e = self.stream.record() if atlas.profile else None
                if columns is None:
                    products = render(stamp, weights, cp)
                else:
                    products = render(stamp, weights, cp, columns=cp.asarray(columns.ravel()))
                if atlas.profile:
                    atlas.events.append(("apply", e, self.stream.record()))
                if finish is not None:
                    products = host.submit(finish_with_inputs, stamp, products, prepared)
                return products, info, perf_counter() - start

        def submit(self, stamp, prepared, columns):
            return self.thread.submit(self.products, stamp, prepared, columns)

    def make_solver():
        if adaptive:
            if stationary and not certify:
                # Keep a uniform FP64 residual check. The fast coadd is
                # qualified on the final images rather than node decisions.
                return PanelImcomWeightSolver(tolerance=1e-12, max_corrections=5, max_krylov_steps=6)
            return PanelImcomWeightSolver()
        return GaussianImcomWeightSolver(
            width,
            sigma,
            widths,
            exactly_symmetric=True,
            stationary_diagnostics=stationary,
            axis_scale=axis_scale if stationary and not certify else None,
        )

    # Prepare only group specifications here, not any projection or overlap.
    keys = dict.fromkeys(
        a for selections, _ in geometry for a in sorted({tiles[k][1] for k, _ in selections})
    )
    specs = {key: groups[key] for key in keys}
    version = cublas.getVersion(cp.cuda.device.get_cublas_handle())
    if version != 131001:
        adjoint_inputs = None
    memory = cp.cuda.Device().mem_info[0]
    encode = (
        len(kappac) == 1
        and stationary
        and not certify
        and version == 131001
        and int(cp.cuda.Device().compute_capability) >= 80
    )
    largest = max(
        sum(len(tiles[k][0]) if rows is None else len(rows) for k, rows in selections)
        for selections, _ in geometry
    )
    pool = cp.cuda.MemoryAsyncPool()
    with cp.cuda.using_allocator(pool.malloc), ExitStack() as stack:
        n_host = 3 if finish is not None else 0
        host = stack.enter_context(ThreadPoolExecutor(max_workers=n_host)) if n_host else None
        if projection is None:
            projection = stack.enter_context(
                project_psfs(specs, ps, workers, fast_wcs=stationary and not certify)
            )
        else:
            projection.extend(specs)
        fft_workers = _host_fft_workers()
        if adjoint_inputs is not None:
            fft_workers = max(0, fft_workers - 1)
        atlas = OverlapAtlas(
            cp,
            ps,
            groups,
            tiles,
            geometry,
            projection,
            target,
            c,
            kappac,
            width,
            cache,
            leakage_limit=leakage_limit,
            noise_limit=noise_limit,
            fft_grid=fft_grid,
            encode=encode,
            host_workers=fft_workers,
        )
        if atlas.host:
            stack.enter_context(atlas.host)
        atlas.certify = certify
        nlanes = _choose_solve_streams(
            version,
            memory,
            atlas.cache_bytes,
            largest,
            width,
            fast=stationary and not certify,
            compact=encode and PackedResidual.supports(largest),
            cap=max_solve_streams,
            n_nodes=len(kappac),
        )
        lanes = [stack.enter_context(Lane()) for _ in range(nlanes)]
        stack.callback(atlas.synchronize)
        pool_trims, pool_drains, pool_peak = 0, 0, 0
        reserve = 3 * 2**29

        def complete(item):
            products, info, seconds = item
            if finish is not None and products is not None:
                products = products.result()
            return products, info, seconds

        def resolve(work):
            return no_pixels if work is None else work.result()

        def solve():
            nonlocal pool_trims, pool_drains, pool_peak
            pending, downloading = deque(), deque()
            lane_index = 0

            def drain():
                while downloading:
                    yield complete(downloading.popleft())
                while pending:
                    yield complete(resolve(pending.popleft()))

            for stamp, request in zip(stamps, geometry, strict=True):
                if len(pending) > nlanes:
                    downloading.append(resolve(pending.popleft()))
                if len(downloading) > n_host:
                    yield complete(downloading.popleft())
                if request[0]:
                    reserved = pool.total_bytes()
                    pool_peak = max(pool_peak, reserved)
                    # The allocator can release unused pages while solves are
                    # still running. Drain only when reclaiming them isn't enough.
                    if reserved > memory - reserve and cp.cuda.Device().mem_info[0] < reserve:
                        pool.free_all_blocks()
                        pool_trims += 1
                        if cp.cuda.Device().mem_info[0] < max(
                            512 * 2**20, 10 * largest**2 + 8 * largest * width**2
                        ):
                            yield from drain()
                            atlas.synchronize()
                            for lane in lanes:
                                lane.stream.synchronize()
                            pool.free_all_blocks()
                            pool_drains += 1
                    columns = None if output_columns is None else output_columns(stamp)
                    prep = atlas.prepare(request, columns)
                    pending.append(lanes[lane_index % nlanes].submit(stamp, prep, columns))
                    lane_index += 1
                else:
                    pending.append(None)
            yield from drain()

        result = collect(solve())
        atlas.synchronize()
        basis = lanes[0].solver.basis if encode else None
        initial_fp32_modes = (
            max(widths[0], basis.full_precision_modes)
            if basis is not None and basis.transform is not None
            else width**2
        )
        stats = dict(
            cublas=version,
            solve_streams=nlanes,
            correction_widths=None if adaptive else widths,
            relative_residual_tolerance=(lanes[0].solver.tolerance if adaptive else None),
            initial_fp32_modes=int(initial_fp32_modes),
            gpu_solve_streams_cap=max_solve_streams,
            gpu_free_bytes=memory,
            planned_overlap_cache_bytes=atlas.cache_bytes,
            fft_grid=atlas.pack.nfft,
            encoded_stamps=atlas.encoded_stamps,
            dense_overlap_replays=len(atlas.replays),
            projected_groups=atlas.projected_groups,
            gpu_spectrum_groups=atlas.gpu_spectrum_groups,
            projection_workers=workers,
            projection_wait_seconds=projection.wait_seconds,
            projection_worker_seconds=projection.worker_seconds,
            cached_correlation_planes=atlas.correlation_planes,
            cached_native_pairs=atlas.native.fill_pairs,
            cached_native_entries=atlas.native.fill_entries,
            reused_native_entries=atlas.native.gather_entries,
            full_selected_entries=atlas.interpolated_entries,
            native_cache_peak_bytes=atlas.native.peak_bytes,
            native_cache_arena_bytes=atlas.native.arena_size * 8,
            assemble_host_seconds=atlas.assemble_host_seconds,
            gram_host_seconds=atlas.gram_host_seconds,
            gpu_pool_bytes=pool.total_bytes(),
            gpu_pool_peak_bytes=max(pool_peak, pool.total_bytes()),
            gpu_pool_trims=pool_trims,
            gpu_pool_drains=pool_drains,
        )
        if atlas.host:
            stats.update(
                host_correlation_workers=atlas.host.workers,
                host_correlation_planes=atlas.host.used,
                host_missed_planes=atlas.host.missed,
                host_fft_gpu_uploads=atlas.host_spectrum_uploads,
            )
        if atlas.profile:
            stages = Counter()
            for name, a, b in atlas.events:
                stages[name] += cp.cuda.get_elapsed_time(a, b) / 1000
            stats["cuda_event_stage_seconds"] = dict(stages)
        stats["adjoint_rejections"] = dict(atlas.adjoint_rejections)
        stats["adjoint_refinements_by_node"] = [atlas.adjoint_refinements[i] for i in range(len(kappac))]
    lanes.clear()
    atlas = None
    cp.fft.config.get_plan_cache().clear()
    cp.cuda.get_current_stream().synchronize()
    pool.free_all_blocks()
    return result, stats


def enqueue_download(cp, arrays):
    """Enqueue pinned copies and hold their device allocations until completion."""
    stream = cp.cuda.get_current_stream()
    host = {
        k: np.ndarray(a.shape, dtype=a.dtype, buffer=cp.cuda.alloc_pinned_memory(a.nbytes))
        for k, a in arrays.items()
    }
    for key, a in arrays.items():
        a.get(out=host[key], stream=stream, blocking=False)
    ready = cp.cuda.Event(block=True, disable_timing=True)
    ready.record(stream)
    return host, ready, arrays


def finish_download(download):
    host, ready, _device = download
    ready.synchronize()
    return host


def pinned_to_host(cp, arrays):
    return finish_download(enqueue_download(cp, arrays))


def warmup_gpu(
    ps,
    *,
    width,
    sigma,
    kappac,
    leakage_limit,
    noise_limit,
    widths,
    workers,
    certify,
    stationary,
    cache,
    input_layers=2,
    fft_grid=None,
    max_solve_streams=None,
):
    """Exercise the GPU pipeline on unrelated synthetic inputs, then discard them."""
    import cupy as cp
    from astropy.wcs import WCS

    from pyimcom.coadd import OutStamp

    from .coadd_cuda import exposure_products

    if fft_grid is None:
        fft_grid = correlation_fft_size(ps.PSFGrp.nsamp, int(ps.PSFOvl.nc))
    if _host_fft_workers():
        warmup_host_correlations()
    if stationary and not certify and len(kappac) > 1:
        stationarity_kernel(cp).compile()
        dummy = cp.zeros(1, dtype=cp.float64)
        joint_rhs_kernel(cp)(dummy, dummy, dummy, np.int64(1), size=1)

    out = WCS(naxis=2)
    out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    out.wcs.crpix, out.wcs.crval = [1.0, 1.0], [47.0, -12.0]
    out.wcs.cdelt = np.array([-0.04, 0.04]) / 3600
    native = out.deepcopy()
    native.wcs.cdelt *= ps.PSFGrp.oversamp * ps.PSFGrp.dscale
    native.wcs.pc = [[0.8, -0.6], [0.6, 0.8]]

    model_axis = np.arange(-4 * ps.PSFGrp.oversamp, 4 * ps.PSFGrp.oversamp + 1)
    model = np.exp(
        -0.5 * (model_axis[:, None] ** 2 + (model_axis[None, :] - 0.4) ** 2) / (1.2 * ps.PSFGrp.oversamp) ** 2
    )
    model /= model.sum()
    sources = {0: PsfSource(native, lambda _world, _wcs: model)}
    groups = {key: PsfGroup(out, np.array([float(key * width), 0.0]), sources) for key in range(2)}
    rng = np.random.default_rng(918755)
    tiles = {
        key: (rng.uniform(-width, width, size=(size, 2)), anchor, np.zeros(size, dtype=np.int32))
        for key, (size, anchor) in enumerate(((433, 0), (457, 1), (307, 0)))
    }
    axis = np.arange(width) - (width - 1) / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    positions = np.column_stack((x.ravel(), y.ravel()))
    shared = [(0, None), (1, None)]
    geometry = [(shared, positions), (shared, positions + 1.0), ([(2, None)], positions)]
    sample_sigma = sigma / ps.PSFGrp.dscale
    target = ps.OutPSF.psf_gaussian(ps.PSFGrp.nsamp, sample_sigma, sample_sigma)
    spectrum = np.fft.rfft2(target, s=(ps.PSFGrp.nfft,) * 2, axes=(-2, -1))
    c = float(np.square(target).sum())
    synthetic_taper = np.ones((width, 1), dtype=np.float64)
    OutStamp.trapezoid(synthetic_taper, int(width >= 4), do_sides="BT")

    def render(_stamp, arrays, cp):
        weights, leakage, noise, penalty = arrays
        if stationary:
            n = weights.shape[1]
            data = cp.zeros((input_layers, n), dtype=cp.float32)
            segments = cp.asarray([[0, n]], dtype=cp.int32)
            taper = cp.asarray(synthetic_taper.ravel())
            weights = exposure_products(cp, weights, data, segments, taper, width)
        pinned_to_host(cp, dict(T=weights, leakage=leakage, noise=noise, kappa=penalty))

    def drain(solved):
        for _ in solved:
            pass

    run_gpu(
        range(len(geometry)),
        geometry,
        groups,
        tiles,
        ps=ps,
        target=spectrum,
        c=c,
        kappac=kappac,
        leakage_limit=leakage_limit,
        noise_limit=noise_limit,
        width=width,
        sigma=sigma,
        widths=widths,
        workers=workers,
        certify=certify,
        stationary=stationary,
        cache=cache,
        render=render,
        collect=drain,
        fft_grid=fft_grid,
        max_solve_streams=max_solve_streams,
        axis_scale=np.sqrt(synthetic_taper.ravel()) if stationary else None,
    )
    return fft_grid
