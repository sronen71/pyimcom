"""Adapt the CUDA pipeline to PyImcom's native stamps and output maps."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
from functools import partial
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
    from .regularization import (
        single_node_products,
        solve_regularization_nodes,
        solve_single_node,
        weak_regularization,
    )

    cp = require_cuda()
    out = kernel.outst
    fp64 = weak_regularization(kernel.kappaC_arr)
    if fp64:
        out.T = np.empty(out.T.shape, dtype=np.float64)
    limits = dict(kappac=kernel.kappaC_arr, leakage_limit=kernel.ucmin, noise_limit=kernel.smax)
    with cuda_errors(cp), PanelImcomWeightSolver() as solver:
        # Stock Cholesky and eigh both read the lower triangle.
        lower = cp.tril(cp.asarray(out.sysmata))
        matrix = lower + cp.tril(lower, -1).T
        del lower
        for j, c in enumerate(out.outovlc):
            b = cp.asarray(out.mhalfb[j].T)
            if kernel.nv > 1:
                products, _ = solve_regularization_nodes(
                    solver, matrix, b, c=c, select=build_reduced_T_wrap, **limits
                )
            else:
                shift = float(kernel.kappaC_arr[0] * c)
                result = solve_single_node(solver, matrix, b, shift)
                products = single_node_products(solver, result, b, shift, c, fp64_weights=fp64)
            outputs = out.T[j], kernel.UC_[j], kernel.Sigma_[j], kernel.kappa_[j]
            for host, device in zip(outputs, products, strict=True):
                device.get(out=host)


def _cpu_workers():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(4, cores)


def prepare_inputs(block, prepare):
    """Prepare exposures concurrently with independent WCSLIB state."""
    batches = {}
    for index, image in enumerate(block.inimages):
        # Keep in-place updates to the same detector mask ordered.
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
        list(pool.map(run, batches.values()))


def uses_fused_pipeline(block, visualize):
    """Whether the model supports the fused CUDA path."""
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

    # Serialize access to the private WCS and potentially mutable PSF model.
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

    def psf_group(j, i):
        neighbors = (block.instamps[j + dj][i + di] for dj in range(2) for di in range(2))
        active = np.any([inst.pix_count for inst in neighbors if inst is not None], axis=0)
        center = np.asarray(block.instamps[j][i].psf_compute_point_pix)
        seen = {k: sources[k] for k in np.flatnonzero(active)}
        return PsfGroup(block.outwcs, center, seen, block.cfg.psf_circ, block.cfg.psf_norm)

    for stamp in stamps:
        selected = []
        fields = stamp.ji_st_in_s, stamp.instamps, stamp.selections, stamp.inpix_count
        for key, inst, rows, count in zip(*fields, strict=True):
            if not count:
                continue
            if key not in tiles:
                anchor = SysMatA.ji_st2psf(key)
                if anchor not in groups:
                    groups[anchor] = psf_group(*anchor)
                xy = np.column_stack((inst.x_val, inst.y_val))
                tiles[key] = xy, anchor, np.repeat(ids, inst.pix_count)
            selected.append((key, None if rows is None else rows.astype(np.int32, copy=False)))
        requests.append((selected, np.ascontiguousarray(stamp.yx_val[::-1].reshape(2, -1).T)))
    return requests, groups, tiles


def _render(stamp, values, cp, *, taper, columns=None):
    from .coadd_cuda import exposure_products
    from .pipeline import enqueue_download

    side = stamp.blk.cfg.n2f
    fade = cp.asarray(taper)
    weights, leakage, noise, penalty = values
    selected = tuple(zip(stamp.instamps, stamp.selections, strict=True))
    boundaries = (
        np.searchsorted(rows, inst.pix_cumsum) if rows is not None else inst.pix_cumsum
        for inst, rows in selected
    )
    segments = np.stack([end + start for end, start in zip(boundaries, stamp.inpix_cumsum[:-1], strict=True)])
    segments = cp.asarray(segments, dtype=cp.int32)
    layers = [inst.data if rows is None else inst.data[:, rows] for inst, rows in selected]
    data = np.ascontiguousarray(np.hstack(layers), dtype=np.float32)
    products = exposure_products(cp, weights, cp.asarray(data), segments, fade, side, columns=columns)
    arrays = products, leakage, noise, penalty
    if columns is not None:

        def expand(value):
            full = cp.zeros((side**2, *value.shape[1:]), dtype=value.dtype)
            full[columns] = value
            return full

        arrays = tuple(map(expand, arrays))
    return enqueue_download(cp, *arrays)


def _finish(stamp, download):
    from ..coadd import OutStamp
    from .pipeline import finish_download

    side = stamp.blk.cfg.n2f
    n_exp = stamp.blk.n_inimage
    shape = (1, side, side)
    if download is None:
        stamp.UC, stamp.kappa = (np.ones(shape, dtype=np.float32) for _ in range(2))
        stamp.Sigma, stamp.Tsum_inpix, stamp.Neff = (np.zeros(shape, dtype=np.float32) for _ in range(3))
        stamp.Tsum_stamp = np.zeros((1, n_exp), dtype=np.float32)
        stamp.outimage = np.zeros((1, stamp.blk.cfg.n_inframe, side, side), dtype=np.float32)
    else:
        products, *maps = finish_download(download)
        weights, image = products[:, :, 0], products[:, :, 1:].sum(axis=1)
        stamp.Tsum_stamp = weights.sum(axis=0, keepdims=True) / stamp.blk.cfg.n2**2
        stamp.Tsum_inpix = weights.sum(axis=1).reshape(shape)
        norm = np.abs(weights).sum(axis=1)
        square = np.einsum("ij,ij->i", weights, weights)
        stamp.Neff = np.divide(norm**2, square, out=np.zeros_like(norm), where=square > 0).reshape(shape)
        stamp.outimage = image.T.reshape(1, -1, side, side).astype(np.float32)
        stamp.UC, stamp.Sigma, stamp.kappa = (value.reshape(shape) for value in maps)
    for arr in (stamp.UC, stamp.Sigma, stamp.kappa, stamp.Neff):
        OutStamp.trapezoid(arr, stamp.blk.cfg.fade_kernel)
    return stamp


def run_block(
    block,
    stamp_keys,
    consume,
    *,
    output_columns=None,
    projection=None,
    cache_native=True,
    max_solve_streams=None,
    workers=None,
    fast=None,
    correction_widths=(544, 224),
):
    """Process a stamp sequence in the normal PyImcom accumulation order."""
    from .. import psfutil as ps
    from ..coadd import OutStamp
    from .pipeline import run_gpu

    cfg = block.cfg
    cp = require_cuda()
    stamps = [OutStamp(block, j, i, _geometry_only=True) for j, i in stamp_keys]
    requests, groups, tiles = _geometry(block, stamps)
    taper = np.ones((cfg.n2f, 1), dtype=np.float64)
    OutStamp.trapezoid(taper, cfg.fade_kernel, do_sides="BT")
    taper = taper.ravel()
    gaussian = cfg.outpsf == "GAUSSIAN" and cfg.sigmatarget > 0
    sigma = (
        (cfg.sigmatarget if gaussian else max(cfg.sigmatarget, 0.5)) * cfg.inpsf_oversamp * ps.PSFGrp.dscale
    )
    modes = cfg.n2f, sigma, tuple(min(n, cfg.n2f**2) for n in correction_widths)
    if fast is None:
        fast = gaussian or len(cfg.kappaC_arr) > 1

    def consume_stamp(stamp, result):
        consume(_finish(stamp, None) if result is None else result)
        stamp.clear()

    nodes = dict(
        c=float(block.outpsfovl.outovlc[0]),
        kappac=cfg.kappaC_arr,
        leakage_limit=cfg.uctarget,
        noise_limit=cfg.sigmamax,
    )
    with cuda_errors(cp):
        return run_gpu(
            stamps,
            requests,
            groups,
            tiles,
            ps=ps,
            target=block.outpsfgrp.psf_rft[0],
            node_options=nodes,
            mode_options=modes,
            workers=_cpu_workers() if workers is None else workers,
            fast=fast,
            cache=cache_native,
            render=partial(_render, taper=taper),
            finish=_finish,
            consume=consume_stamp,
            axis_scale=np.sqrt(taper) if gaussian and fast else None,
            output_columns=output_columns,
            projection=projection,
            max_solve_streams=max_solve_streams,
        )[1]
