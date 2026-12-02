"""Adapt the CUDA pipeline to PyImcom's native stamps and output maps."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
from threading import Lock

import numpy as np


def require_cuda():
    """Initialize the selected device or explain why explicit opt-in cannot run."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("no CUDA devices found")
        cp.cuda.Device().use()
        cp.cuda.device.get_cublas_handle()
    except Exception as exc:
        raise RuntimeError(
            "LAKERNEL=GPUCholesky requires a working NVIDIA CUDA device and "
            "compatible CuPy/CUDA libraries. Install pyimcom[gpu] or select "
            f"LAKERNEL=Cholesky to run on the CPU. CUDA initialization failed: {exc}"
        ) from exc
    return cp


@contextmanager
def cuda_errors(cp):
    """Give runtime GPU failures an actionable message without changing backends."""
    from cupy.cuda.compiler import CompileException
    from cupy_backends.cuda.libs import cublas, cusolver, nvrtc

    try:
        yield
    except cp.cuda.memory.OutOfMemoryError as exc:
        raise RuntimeError(
            "LAKERNEL=GPUCholesky ran out of GPU memory. Free device memory or "
            "select LAKERNEL=Cholesky to run on the CPU."
        ) from exc
    except (
        cp.cuda.runtime.CUDARuntimeError,
        cublas.CUBLASError,
        cusolver.CUSOLVERError,
        nvrtc.NVRTCError,
        CompileException,
        cp.linalg.LinAlgError,
    ) as exc:
        raise RuntimeError(f"LAKERNEL=GPUCholesky could not finish the CUDA coadd: {exc}") from exc


def solve_stock_stamp(kernel):
    """Solve stock overlap matrices on CUDA, also producing explicit weights."""
    from ..lakernel import build_reduced_T_wrap
    from .modes import PanelImcomWeightSolver
    from .regularization import solve_regularization_nodes, solve_single_node

    cp = require_cuda()
    out = kernel.outst
    with cuda_errors(cp), PanelImcomWeightSolver() as solver:
        # Stock Cholesky and eigh both read the lower triangle.
        lower = cp.tril(cp.asarray(out.sysmata))
        matrix = lower + cp.tril(lower, -1).T
        del lower
        for j, c in enumerate(out.outovlc):
            b = cp.asarray(out.mhalfb[j].T)
            if kernel.nv > 1:
                (weights, leakage, noise, penalty), _ = solve_regularization_nodes(
                    solver,
                    matrix,
                    b,
                    c=c,
                    kappac=kernel.kappaC_arr,
                    leakage_limit=kernel.ucmin,
                    noise_limit=kernel.smax,
                    select=build_reduced_T_wrap,
                )
            else:
                shift = float(kernel.kappaC_arr[0] * c)
                w, _ = solve_single_node(solver, matrix, b, shift)
                variance = cp.sum(w * w, axis=0)
                weights = w.T
                leakage = 1 - (cp.sum(w * b, axis=0) + shift * variance) / c
                noise = variance
                penalty = cp.full(kernel.m, shift)
            for host, device in zip(
                (out.T[j], kernel.UC_[j], kernel.Sigma_[j], kernel.kappa_[j]),
                (weights, leakage, noise, penalty),
                strict=True,
            ):
                device.astype(np.float32, order="C", copy=False).get(out=host)


def _cpu_workers():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(4, cores)


def prepare_inputs(block, prepare):
    """Prepare exposures concurrently with independent WCSLIB state."""
    batches = {}
    for index, image in enumerate(block.inimages):
        # Stock mask processing updates the shared permanent-mask slice in
        # place in some configurations. Keep exposures on that SCA ordered.
        key = index if block.pmask is None else image.idsca[1]
        batches.setdefault(key, []).append(image)

    def run(images):
        private = copy(block)
        private.outwcs = deepcopy(block.outwcs)
        for image in images:
            image.blk = private
            try:
                prepare(image)
            finally:
                image.blk = block

    with ThreadPoolExecutor(max_workers=_cpu_workers()) as pool:
        for _ in pool.map(run, batches.values()):
            pass


def uses_fused_pipeline(block, visualize):
    """Whether stock overlap assembly needs to be retained for these features."""
    from .. import psfutil as ps

    cfg = block.cfg
    return (
        not visualize
        and cfg.n_out == 1
        and not cfg.psfsplit
        and not cfg.tempfile
        and 0.0 in cfg.amp_penalty
        and cfg.psf_interp.upper() == "D5512"
        and ps.PSFInterpolator.iC is ps.iD5512C
        and cfg.n2f > 1
    )


def _source(image):
    from .projection import PsfSource

    # Cache the model once per exposure. A worker's private WCS must never
    # be used by another worker, and some stock PSF models are mutable.
    private_image = copy(image)
    lock = Lock()

    def evaluate(world, wcs):
        with lock:
            private_image.inwcs = wcs
            return private_image.get_psf_pos(world, use_shortrange=True)

    return PsfSource(image.inwcs, evaluate)


def _geometry(block, stamps):
    from ..psfutil import SysMatA
    from .projection import PsfGroup

    sources = [_source(image) for image in block.inimages]
    ids = np.arange(block.n_inimage, dtype=np.int32)
    groups, tiles, requests = {}, {}, []
    for stamp in stamps:
        selected = []
        for key, inst, rows, count in zip(
            stamp.ji_st_in_s,
            stamp.instamps,
            stamp.selections,
            stamp.inpix_count,
            strict=True,
        ):
            if not count:
                continue
            if key not in tiles:
                anchor = SysMatA.ji_st2psf(key)
                if anchor not in groups:
                    j, i = anchor
                    active = np.any(
                        [
                            neighbor.pix_count
                            for dj in range(2)
                            for di in range(2)
                            if (neighbor := block.instamps[j + dj][i + di]) is not None
                        ],
                        axis=0,
                    )
                    groups[anchor] = PsfGroup(
                        block.outwcs,
                        np.asarray(block.instamps[j][i].psf_compute_point_pix),
                        {i: sources[i] for i in np.flatnonzero(active)},
                        block.cfg.psf_circ,
                        block.cfg.psf_norm,
                    )
                tiles[key] = (
                    np.column_stack((inst.x_val, inst.y_val)),
                    anchor,
                    np.repeat(ids, inst.pix_count),
                )
            selected.append((key, None if rows is None else rows.astype(np.int32, copy=False)))
        requests.append((selected, np.ascontiguousarray(stamp.yx_val[::-1].reshape(2, -1).T)))
    return requests, groups, tiles


def _input_segments(stamp):
    ends = (
        inst.pix_cumsum if rows is None else np.searchsorted(rows, inst.pix_cumsum)
        for inst, rows in zip(stamp.instamps, stamp.selections, strict=True)
    )
    return np.stack([row + start for row, start in zip(ends, stamp.inpix_cumsum[:-1], strict=True)])


def _input_layers(stamp):
    return np.ascontiguousarray(
        np.hstack(
            [
                inst.data if rows is None else inst.data[:, rows]
                for inst, rows in zip(stamp.instamps, stamp.selections, strict=True)
            ]
        ),
        dtype=np.float32,
    )


def _adjoint_inputs(stamp):
    n_exp = stamp.blk.n_inimage
    data = _input_layers(stamp)
    columns = np.zeros((data.shape[1], n_exp + len(data)), dtype=np.float64, order="F")
    columns[:, n_exp:] = data.T
    for row in _input_segments(stamp):
        for e, (lo, hi) in enumerate(zip(row[:-1], row[1:], strict=True)):
            columns[lo:hi, e] = 1
    return columns, n_exp


def _render(taper, stamp, values, cp, *, columns=None):
    from .adjoint import AdjointProducts
    from .coadd_cuda import exposure_products
    from .pipeline import enqueue_download

    side = stamp.blk.cfg.n2f
    fade = cp.asarray(taper)
    if isinstance(values, AdjointProducts):
        ids = cp.arange(side**2) if columns is None else columns
        products = cp.ascontiguousarray(values.values * (fade[ids // side] * fade[ids % side])[:, None])
        leakage, noise, penalty = values.leakage, values.noise, values.penalty
        name = "adjoint"
    else:
        weights, leakage, noise, penalty = values
        segments = cp.asarray(_input_segments(stamp), dtype=cp.int32)
        products = exposure_products(
            cp, weights, cp.asarray(_input_layers(stamp)), segments, fade, side, columns=columns
        )
        name = "products"
    if columns is not None:

        def expand(value):
            full = cp.zeros((side**2, *value.shape[1:]), dtype=value.dtype)
            full[columns] = value
            return full

        products, leakage, noise, penalty = map(expand, (products, leakage, noise, penalty))
    return enqueue_download(cp, {name: products, "UC": leakage, "Sigma": noise, "kappa": penalty})


def _finish(stamp, download):
    from ..coadd import OutStamp
    from .pipeline import finish_download

    side = stamp.blk.cfg.n2f
    n_exp = stamp.blk.n_inimage
    shape = (1, side, side)
    if download is None:
        stamp.UC = np.ones(shape, dtype=np.float32)
        stamp.Sigma = np.zeros(shape, dtype=np.float32)
        stamp.kappa = np.ones(shape, dtype=np.float32)
        stamp.Tsum_stamp = np.zeros((1, n_exp), dtype=np.float32)
        stamp.Tsum_inpix = np.zeros(shape, dtype=np.float32)
        stamp.Neff = np.zeros(shape, dtype=np.float32)
        stamp.outimage = np.zeros((1, stamp.blk.cfg.n_inframe, side, side), dtype=np.float32)
    else:
        maps = finish_download(download)
        if "adjoint" in maps:
            data = maps["adjoint"]
            weights, image = data[:, :n_exp], data[:, n_exp:]
        else:
            products = maps["products"]
            weights, image = products[:, :, 0], products[:, :, 1:].sum(axis=1)
        stamp.Tsum_stamp = weights.sum(axis=0, keepdims=True) / stamp.blk.cfg.n2**2
        stamp.Tsum_inpix = weights.sum(axis=1).reshape(shape)
        norm = np.abs(weights).sum(axis=1)
        square = np.einsum("ij,ij->i", weights, weights)
        stamp.Neff = np.divide(norm**2, square, out=np.zeros_like(norm), where=square > 0).reshape(shape)
        stamp.outimage = image.T.reshape(1, -1, side, side).astype(np.float32)
        stamp.UC, stamp.Sigma, stamp.kappa = (maps[name].reshape(shape) for name in ("UC", "Sigma", "kappa"))
    for arr in (stamp.UC, stamp.Sigma, stamp.kappa, stamp.Neff):
        OutStamp.trapezoid(arr, stamp.blk.cfg.fade_kernel)
    return stamp


def run_block(block, stamp_keys, consume, *, output_columns=None, projection=None, fft_grid=None):
    """Process a stamp sequence in the normal PyImcom accumulation order."""
    from .. import psfutil as ps
    from ..coadd import OutStamp
    from .pipeline import run_gpu

    cp = require_cuda()
    cfg = block.cfg
    stamps = [OutStamp(block, j, i, _geometry_only=True) for j, i in stamp_keys]
    requests, groups, tiles = _geometry(block, stamps)
    taper = np.ones((cfg.n2f, 1), dtype=np.float64)
    OutStamp.trapezoid(taper, cfg.fade_kernel, do_sides="BT")
    taper = taper.ravel()
    gaussian = cfg.outpsf == "GAUSSIAN" and cfg.sigmatarget > 0
    sigma = (
        (cfg.sigmatarget if gaussian else max(cfg.sigmatarget, 0.5)) * cfg.inpsf_oversamp * ps.PSFGrp.dscale
    )
    widths = tuple(min(n, cfg.n2f**2) for n in (544, 224))

    def render(stamp, values, cp, *, columns=None):
        return _render(taper, stamp, values, cp, columns=columns)

    def collect(results):
        for stamp, (result, _info, _seconds) in zip(stamps, results, strict=True):
            consume(_finish(stamp, None) if result is None else result)
            stamp.clear()

    with cuda_errors(cp):
        _, stats = run_gpu(
            stamps,
            requests,
            groups,
            tiles,
            ps=ps,
            target=block.outpsfgrp.psf_rft[0],
            c=float(block.outpsfovl.outovlc[0]),
            kappac=cfg.kappaC_arr,
            leakage_limit=cfg.uctarget,
            noise_limit=cfg.sigmamax,
            width=cfg.n2f,
            sigma=sigma,
            widths=widths,
            workers=_cpu_workers(),
            certify=not gaussian and len(cfg.kappaC_arr) == 1,
            stationary=gaussian or len(cfg.kappaC_arr) > 1,
            cache=True,
            render=render,
            finish=_finish,
            collect=collect,
            axis_scale=np.sqrt(taper) if gaussian else None,
            output_columns=output_columns,
            projection=projection,
            fft_grid=fft_grid,
            adjoint_inputs=_adjoint_inputs if len(cfg.kappaC_arr) > 1 else None,
        )
    return stats
