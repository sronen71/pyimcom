"""Overlapped CUDA assembly, Cholesky solves, and result transfers."""

import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import numpy as np

from .modes import GaussianImcomWeightSolver, PanelImcomWeightSolver
from .overlap_atlas import OverlapAtlas
from .projection import OrderedPsfProjection
from .refinement import TUNED_CUBLAS_VERSION
from .regularization import nodes_are_separated, weak_regularization

_LIBRARY_HEADROOM = 9 * 2**28


def _solve_lane_bytes(largest, width, n_nodes):
    stamp_bytes = 24 * largest**2 + (40 + 8 * (n_nodes - 1)) * largest * width**2
    # Include queued assemblies.
    return (5 * stamp_bytes + 1) // 2


def _choose_solve_streams(version, free, cache_bytes, lane_bytes, *, fast, cap):
    """Limit the concurrent solves to the memory available after overlap caching."""
    if version != TUNED_CUBLAS_VERSION:
        return 1
    supported = 3 if fast else 2
    available = free - cache_bytes - _LIBRARY_HEADROOM
    fit = max(1, available // lane_bytes)
    return min(supported, fit, cap if cap is not None else supported)


def _host_fft_workers():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    # FFT workers reuse cores while the other queues wait for CUDA.
    return min(8, max(0, cores - 1))


def project_psfs(specs, ps, workers, *, fast_wcs=False):
    from cupyx import empty_pinned
    from numba import njit

    from pyimcom.routine import iD5512C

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
    node_options,
    mode_options,
    workers,
    fast,
    cache,
    render,
    finish,
    consume,
    projection=None,
    max_solve_streams=None,
    axis_scale=None,
    output_columns=None,
):
    """Pipeline overlap assembly, solves, and downloads in output-stamp order.

    ``render`` enqueues a download, ``finish`` completes it on a host worker,
    and ``consume`` receives the ordered results, with ``None`` for empty stamps.
    """
    width, _, widths = mode_options
    if not any(selections for selections, _ in geometry):
        for stamp in stamps:
            consume(stamp, None)
        return None, dict(
            solve_streams=0,
            gpu_solve_streams_cap=max_solve_streams,
            projected_groups=0,
            cached_correlation_planes=0,
            cached_native_pairs=0,
            correction_widths=widths,
        )

    import cupy as cp
    from cupy_backends.cuda.libs import cublas

    device_id = cp.cuda.Device().id
    kappac = node_options["kappac"]
    adaptive = len(kappac) > 1
    # Nearly parallel node weights need the tighter reduced-basis residual check.
    separated_nodes = adaptive and nodes_are_separated(kappac) and not weak_regularization(kappac)

    def finish_with_inputs(stamp, products, _prepared):
        # Keep allocations from the atlas stream alive until download.
        return finish(stamp, products)

    @contextmanager
    def solve_lane():
        """Keep a solve stream and its library handles on one worker."""

        def open_stream():
            cp.cuda.Device(device_id).use()
            stream = cp.cuda.Stream(non_blocking=True)
            with stream, cp.cuda.using_allocator(pool.malloc):
                return stream, make_solver()

        def close_stream():
            with stream:
                solver.close()

        with ThreadPoolExecutor(max_workers=1) as thread:
            stream, solver = thread.submit(open_stream).result()
            try:
                yield thread, stream, solver
            finally:
                thread.submit(close_stream).result()

    def render_stamp(stream, solver, stamp, prepared, columns):
        with stream, cp.cuda.using_allocator(pool.malloc):
            weights = atlas.weights(prepared, solver=solver)
            e = stream.record() if atlas.profile else None
            options = {} if columns is None else {"columns": cp.asarray(columns.ravel())}
            products = render(stamp, weights, cp, **options)
            if atlas.profile:
                atlas.events.append(("apply", e, stream.record()))
            return host.submit(finish_with_inputs, stamp, products, prepared)

    def make_solver():
        if adaptive:
            if fast and separated_nodes:
                # Qualify this gate on the final images, not exact node decisions.
                return PanelImcomWeightSolver(tolerance=1e-12, max_corrections=5, max_krylov_steps=6)
            return PanelImcomWeightSolver()
        return GaussianImcomWeightSolver(
            *mode_options,
            exactly_symmetric=True,
            fast_modes=fast,
            axis_scale=axis_scale if fast else None,
        )

    # Prepare only group specifications here, not any projection or overlap.
    keys = dict.fromkeys(
        a for selections, _ in geometry for a in sorted({tiles[k][1] for k, _ in selections})
    )
    specs = {key: groups[key] for key in keys}
    version = cublas.getVersion(cp.cuda.device.get_cublas_handle())
    memory = cp.cuda.Device().mem_info[0]
    largest = max(
        sum(len(tiles[k][0]) if rows is None else len(rows) for k, rows in selections)
        for selections, _ in geometry
    )
    pool = cp.cuda.MemoryAsyncPool()
    with cp.cuda.using_allocator(pool.malloc), ExitStack() as stack:
        n_host = 3
        host = stack.enter_context(ThreadPoolExecutor(max_workers=n_host))
        if projection is None:
            projection = stack.enter_context(project_psfs(specs, ps, workers, fast_wcs=fast))
        else:
            projection.extend(specs)
        fft_workers = _host_fft_workers()
        if fast and separated_nodes and version == TUNED_CUBLAS_VERSION:
            # Leave a core for node selection and feeding the solve lanes.
            fft_workers = max(0, fft_workers - 1)
        inputs = groups, tiles, geometry
        atlas = OverlapAtlas(cp, ps, inputs, projection, target, width, cache, node_options, fft_workers)
        if atlas.host:
            stack.enter_context(atlas.host)
        lane_bytes = _solve_lane_bytes(largest, width, len(kappac))
        if atlas.native.arena_size and atlas.cache_bytes + lane_bytes + _LIBRARY_HEADROOM > memory:
            atlas.cache_bytes -= 8 * atlas.native.arena_size
            atlas.native.disable()
        nlanes = _choose_solve_streams(
            version, memory, atlas.cache_bytes, lane_bytes, fast=fast, cap=max_solve_streams
        )
        lanes = [stack.enter_context(solve_lane()) for _ in range(nlanes)]
        stack.callback(atlas.synchronize)
        pool_trims, pool_drains, pool_peak = 0, 0, 0
        reserve = 3 * 2**29
        minimum = max(512 * 2**20, 10 * largest**2 + 8 * largest * width**2)

        def resolve(work):
            return None if work is None else work.result()

        def solve():
            nonlocal pool_trims, pool_drains, pool_peak
            pending_solves, pending_downloads = deque(), deque()
            lane_index = 0

            # Bound the two queues separately, but always yield in stamp order.
            def drain():
                while pending_downloads:
                    yield resolve(pending_downloads.popleft())
                while pending_solves:
                    yield resolve(resolve(pending_solves.popleft()))

            for stamp, stamp_geometry in zip(stamps, geometry, strict=True):
                if len(pending_solves) > nlanes:
                    pending_downloads.append(resolve(pending_solves.popleft()))
                if len(pending_downloads) > n_host:
                    yield resolve(pending_downloads.popleft())
                if stamp_geometry[0]:
                    reserved = pool.total_bytes()
                    pool_peak = max(pool_peak, reserved)
                    # Reclaim unused pages without draining unless necessary.
                    if reserved > memory - reserve and cp.cuda.Device().mem_info[0] < reserve:
                        pool.free_all_blocks()
                        pool_trims += 1
                        if cp.cuda.Device().mem_info[0] < minimum:
                            yield from drain()
                            atlas.synchronize()
                            for _, stream, _ in lanes:
                                stream.synchronize()
                            pool.free_all_blocks()
                            pool_drains += 1
                    columns = None if output_columns is None else output_columns(stamp)
                    prep = atlas.prepare(stamp_geometry, columns)
                    thread, stream, solver = lanes[lane_index % nlanes]
                    pending_solves.append(thread.submit(render_stamp, stream, solver, stamp, prep, columns))
                    lane_index += 1
                else:
                    pending_solves.append(None)
            yield from drain()

        for stamp, result in zip(stamps, solve(), strict=True):
            consume(stamp, result)
        atlas.synchronize()
        stats = dict(
            cublas=version,
            solve_streams=nlanes,
            correction_widths=None if adaptive else widths,
            relative_residual_tolerance=(lanes[0][2].tolerance if adaptive else None),
            gpu_solve_streams_cap=max_solve_streams,
            gpu_free_bytes=memory,
            planned_overlap_cache_bytes=atlas.cache_bytes,
            fft_grid=atlas.pack.nfft,
            projection_workers=workers,
            projection_wait_seconds=projection.wait_seconds,
            projection_worker_seconds=projection.worker_seconds,
            gpu_pool_bytes=pool.total_bytes(),
            gpu_pool_peak_bytes=max(pool_peak, pool.total_bytes()),
            gpu_pool_trims=pool_trims,
            gpu_pool_drains=pool_drains,
            **atlas.stats,
            **atlas.native.stats,
        )
        if atlas.host:
            stats.update(atlas.host.stats, host_fft_gpu_uploads=atlas.host_spectrum_uploads)
        if atlas.profile:
            stages = Counter()
            for name, a, b in atlas.events:
                stages[name] += cp.cuda.get_elapsed_time(a, b) / 1000
            stats["cuda_event_stage_seconds"] = dict(stages)
    lanes.clear()
    atlas = None
    cp.fft.config.get_plan_cache().clear()
    cp.cuda.get_current_stream().synchronize()
    pool.free_all_blocks()
    return None, stats


def enqueue_download(cp, *arrays):
    """Enqueue pinned copies and hold their device allocations until completion."""
    stream = cp.cuda.get_current_stream()
    allocate = cp.cuda.alloc_pinned_memory
    host = tuple(np.ndarray(a.shape, dtype=a.dtype, buffer=allocate(a.nbytes)) for a in arrays)
    for a, out in zip(arrays, host, strict=True):
        a.get(out=out, stream=stream, blocking=False)
    ready = cp.cuda.Event(block=True, disable_timing=True)
    ready.record(stream)
    return host, ready, arrays


def finish_download(download):
    host, ready, _device = download
    ready.synchronize()
    return host
