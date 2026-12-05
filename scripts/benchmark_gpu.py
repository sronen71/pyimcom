"""Run the shipped CUDA backend in the matched Roman IMCOM patch benchmark.

Put the spatial-transient-detection checkout on PYTHONPATH for its data
loader and CPU comparator. See docs/GPU_IMPLEMENTATION.rst for commands.
"""

from functools import partial
from time import perf_counter

import numpy as np

from pyimcom import psfutil as ps
from pyimcom._gpu import pipeline
from pyimcom._gpu.coadd_cuda import exposure_products
from pyimcom._gpu.driver import run_block
from pyimcom._gpu.overlap_cuda import correlation_fft_size
from pyimcom._gpu.overlap_host import _table_packer
from pyimcom._gpu.projection import PsfGroup, PsfSource
from pyimcom.coadd import OutStamp


def _automatic_grid(requested):
    grid = correlation_fft_size(ps.PSFGrp.nsamp, int(ps.PSFOvl.nc))
    if requested is not None and requested != grid:
        raise ValueError("The shipped PyImcom backend uses automatic FFT sizing.")
    return grid


def _warmup_gpu(_ps, *, input_layers=2, fft_grid=None, **options):
    """Warm the same pipeline on unrelated PSFs, without retaining any inputs."""
    from astropy.wcs import WCS
    from benchmarks.roman_imcom_gpu import _configure_cuda_waits

    _configure_cuda_waits()
    grid = _automatic_grid(fft_grid)
    if pipeline._host_fft_workers():
        _table_packer()(np.zeros((9, 16)), np.zeros((21, 21, 2), dtype=np.float32), 16, -4, 9, 6, 6)
    width, sigma, widths = (options.pop(k) for k in ("width", "sigma", "widths"))
    stationary, certify = options.pop("stationary"), options.pop("certify")
    fast = stationary and not certify
    nodes = {k: options.pop(k) for k in ("kappac", "leakage_limit", "noise_limit")}
    out = WCS(naxis=2)
    out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    out.wcs.crpix, out.wcs.crval = [1.0, 1.0], [47.0, -12.0]
    out.wcs.cdelt = np.array([-0.04, 0.04]) / 3600
    native = out.deepcopy()
    native.wcs.cdelt *= ps.PSFGrp.oversamp * ps.PSFGrp.dscale
    native.wcs.pc = [[0.8, -0.6], [0.6, 0.8]]

    axis = np.arange(-4 * ps.PSFGrp.oversamp, 4 * ps.PSFGrp.oversamp + 1)
    model = np.exp(-0.5 * (axis[:, None] ** 2 + (axis[None, :] - 0.4) ** 2) / (1.2 * ps.PSFGrp.oversamp) ** 2)
    model /= model.sum()
    sources = {0: PsfSource(native, lambda _world, _wcs: model)}
    groups = {key: PsfGroup(out, np.array([float(key * width), 0.0]), sources) for key in range(2)}
    rng = np.random.default_rng(918755)
    tiles = {
        key: (rng.uniform(-width, width, size=(size, 2)), anchor, np.zeros(size, dtype=np.int32))
        for key, (size, anchor) in enumerate(((433, 0), (457, 1), (307, 0)))
    }
    axis = np.arange(width) - (width - 1) / 2
    positions = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    shared = [(0, None), (1, None)]
    geometry = [(shared, positions), (shared, positions + 1.0), ([(2, None)], positions)]
    sample_sigma = sigma / ps.PSFGrp.dscale
    target = ps.OutPSF.psf_gaussian(ps.PSFGrp.nsamp, sample_sigma, sample_sigma)
    spectrum = np.fft.rfft2(target, s=(ps.PSFGrp.nfft,) * 2, axes=(-2, -1))
    taper = np.ones((width, 1), dtype=np.float64)
    OutStamp.trapezoid(taper, int(width >= 4), do_sides="BT")
    taper = taper.ravel()

    def render(_stamp, arrays, cp):
        weights, leakage, noise, penalty = arrays
        n = weights.shape[1]
        data = cp.zeros((input_layers, n), dtype=cp.float32)
        segments = cp.asarray([[0, n]], dtype=cp.int32)
        products = exposure_products(cp, weights, data, segments, cp.asarray(taper), width)
        return pipeline.enqueue_download(cp, products, leakage, noise, penalty)

    nodes["c"] = float(np.square(target).sum())
    pipeline.run_gpu(
        range(len(geometry)),
        geometry,
        groups,
        tiles,
        ps=ps,
        target=spectrum,
        node_options=nodes,
        mode_options=(width, sigma, widths),
        fast=fast,
        render=render,
        finish=lambda _, download: pipeline.finish_download(download),
        consume=lambda *_: None,
        axis_scale=np.sqrt(taper) if fast else None,
        **options,
    )
    return grid


def _run_gpu(
    benchmark,
    block,
    keys,
    *,
    certify=False,
    workers=6,
    cache=True,
    stationary=False,
    widths=(832, 624, 368),
    fft_grid=None,
    projection=None,
    max_solve_streams=None,
):
    _automatic_grid(fft_grid)
    rows = []
    trimmed = set()

    def consume(stamp):
        maps = dict(
            image=stamp.outimage[0].transpose(1, 2, 0),
            leakage=stamp.UC[0],
            noise=stamp.Sigma[0],
            kappa=stamp.kappa[0],
            total_weight=stamp.Tsum_inpix[0],
            effective_coverage=stamp.Neff[0],
        )
        counts = np.diff(benchmark._pieces(stamp), axis=-1).sum(axis=0)
        rows.append(((stamp.j_st, stamp.i_st), maps, stamp.Tsum_stamp[0], counts, 0.0))
        if len(rows) % 32 == 0:
            print(f"PyImcom CUDA backend: {len(rows)}/{len(keys)} stamps finished", flush=True)

    def retained_columns(stamp):
        key = stamp.j_st, stamp.i_st
        columns = benchmark._retained_stamp_columns(block.cfg, block.patch, key)
        if columns is not None:
            trimmed.add(key)
        return columns

    stats = run_block(
        block,
        keys,
        consume,
        output_columns=None if certify else retained_columns,
        projection=projection,
        cache_native=cache,
        max_solve_streams=max_solve_streams,
        workers=workers,
        fast=stationary and not certify,
        correction_widths=widths,
    )
    maps, records, _ = benchmark._blend(block.cfg, block.patch, keys, rows)
    for record in records:
        record["exposure_weight_scope"] = (
            "retained-output-columns" if tuple(record["stamp_yx"]) in trimmed else "full-stamp"
        )
    return maps, records, stats, perf_counter()


def main():
    """Delegate input preparation and comparison format to the Roman benchmark."""
    from benchmarks import roman_imcom, roman_imcom_gpu

    roman_imcom._run_gpu = partial(_run_gpu, roman_imcom)
    roman_imcom_gpu.warmup_gpu = _warmup_gpu

    def project_psfs(*args, **kwargs):
        roman_imcom_gpu._configure_cuda_waits()
        return pipeline.project_psfs(*args, **kwargs)

    roman_imcom_gpu.project_psfs = project_psfs
    roman_imcom.main()


if __name__ == "__main__":
    main()
