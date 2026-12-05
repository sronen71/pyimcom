"""Check the CUDA backend against stock Cholesky without a survey download."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS

from pyimcom import psfutil as ps
from pyimcom.coadd import Block, InStamp
from pyimcom.config import Config
from pyimcom.psfutil import PSFGrp, PSFOvl

from ._gpu_oracle import _weights, solve_reference_stamp


@pytest.fixture(autouse=True)
def _use_d5512(monkeypatch):
    """Other modules can leave the process-wide interpolator on G4460."""
    monkeypatch.setattr(ps.PSFInterpolator, "gridC", ps.gridD5512C)
    monkeypatch.setattr(ps.PSFInterpolator, "iC", ps.iD5512C)
    monkeypatch.setattr(ps.PSFInterpolator, "iC_sym", ps.iD5512C_sym)


def _config(backend, kappac, n_out=1, *, stamp_width=8, flat_penalty=0.0):
    return Config(
        json.dumps(
            {
                "OBSFILE": None,
                "INDATA": ["", "anlsim"],
                "INPSF": ["", "anlsim", 4],
                "FILTER": 2,
                "CTR": [21.0, -17.0],
                "BLOCK": 1,
                "OUTSIZE": [2, stamp_width, 0.04],
                "OUT": "",
                "EXTRAINPUT": ["whitenoise10"],
                "NPIXPSF": 16,
                "INPAD": 0.24,
                "FADE": 1,
                "FLATPEN": flat_penalty,
                "NOUT": n_out,
                "OUTPSF": "GAUSSIAN",
                "OUTPSF2": "GAUSSIAN",
                "EXTRASMOOTH2": 1.15,
                "LAKERNEL": backend,
                "KAPPAC": kappac,
            }
        )
    )


def test_cuda_opt_in_fails_clearly_without_cupy(monkeypatch):
    """CPU remains available without an importable CUDA backend."""
    monkeypatch.setitem(sys.modules, "cupy", None)
    Block(_config("Cholesky", [2e-4]), run_coadd=False)
    with pytest.raises(RuntimeError, match="LAKERNEL=GPUCholesky requires a working NVIDIA CUDA"):
        Block(_config("GPUCholesky", [2e-4]), run_coadd=False)


def test_d5512_config_resets_previous_interpolator(monkeypatch):
    """A preceding block's G4460 opt-in must not disable D5512 GPU fusion."""
    from pyimcom._gpu.driver import uses_fused_pipeline

    monkeypatch.setattr(ps.PSFInterpolator, "iC", lambda: None)
    block = Block(_config("Cholesky", [2e-4]), run_coadd=False)
    assert uses_fused_pipeline(block, False)


def _grid(block):
    out = WCS(naxis=2)
    out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    out.wcs.crpix = [8.0, 8.0]
    out.wcs.crval = [21.0, -17.0]
    out.wcs.cdelt = np.array([-0.04, 0.04]) / 3600
    block.outwcs = out


def _exposures(block, *, empty, dither):
    rng = np.random.default_rng(1344)
    axis = np.arange(-13, 14)
    kernel = np.exp(-0.5 * ((axis[:, None] / 2.2) ** 2 + ((axis[None, :] - 0.12) / 1.9) ** 2))
    kernel /= kernel.sum()

    def evaluate(_world, *, use_shortrange=False):
        return kernel

    width = block.cfg.n2
    angles = (0.0, 0.17, -0.19) if dither is None else (0.0, 0.0, 0.0)
    for j, angle in enumerate(angles):
        wcs = block.outwcs.deepcopy()
        wcs.wcs.cdelt *= 2.6
        if dither is None:
            wcs.wcs.crpix = [5.2 + 0.47 * j, 4.7 + 0.27 * j]
        else:
            wcs.wcs.crpix = [width / 2 + 0.27 + dither * j, width / 2 + 0.21 - 0.73 * dither * j]
        wcs.wcs.pc = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        yy, xx = np.mgrid[: width + 2, : width + 3]
        sky = wcs.all_pix2world(np.column_stack((xx.ravel(), yy.ravel())), 0)
        xy = block.outwcs.all_world2pix(sky, 0)
        fields = dict(
            x_val=np.zeros((4, 4, len(xy))),
            y_val=np.zeros((4, 4, len(xy))),
            data=np.zeros((2, 4, 4, len(xy)), np.float32),
            pix_count=np.zeros((4, 4), int),
        )
        for k, (x, y) in enumerate(xy):
            i, jj = np.floor_divide(np.asarray([x, y]) + 0.5, block.cfg.n2).astype(int) + 1
            # A deterministic permanent hole and clipped exposure edge.
            masked = dither is None and ((k + j) % 7 == 0 or (j == 2 and x > 7))
            if empty or not (0 <= i < 4 and 0 <= jj < 4) or masked:
                continue
            m = fields["pix_count"][jj, i]
            fields["pix_count"][jj, i] += 1
            fields["x_val"][jj, i, m] = x
            fields["y_val"][jj, i, m] = y
            fields["data"][:, jj, i, m] = [np.sin(0.06 * x) + 0.03 * y, rng.normal()]

        def inverse(points, wcs=wcs):
            return wcs.all_world2pix(block.outwcs.all_pix2world(points, 0), 0)

        yield SimpleNamespace(inwcs=wcs, get_psf_pos=evaluate, outpix2world2inpix=inverse, **fields)


def _prepared_block(
    backend,
    kappac,
    n_out,
    *,
    empty=False,
    stamp_width=8,
    flat_penalty=0.0,
    dither=None,
    limits=None,
    target_sigma=None,
    settings=None,
):
    cfg = _config(backend, kappac, n_out, stamp_width=stamp_width, flat_penalty=flat_penalty)
    for key, value in (settings or {}).items():
        setattr(cfg, key, value)
    if limits is not None:
        cfg.uctarget, cfg.sigmamax = limits
    if target_sigma is not None:
        cfg.sigmatarget = target_sigma
    block = Block(cfg, run_coadd=False)
    _grid(block)
    block.inimages = list(_exposures(block, empty=empty, dither=dither))
    block.n_inimage = len(block.inimages)
    block.j_st_min = block.i_st_min = 1
    block.j_st_max = block.i_st_max = 2
    block.nrun = 4
    block.outpsfgrp = PSFGrp(in_or_out=False, blk=block)
    block.outpsfovl = PSFOvl(block.outpsfgrp)
    block.instamps = [[InStamp(block, j, i) for i in range(4)] for j in range(4)]
    return block


def _block(backend, kappac, n_out, **options):
    block = _prepared_block(backend, kappac, n_out, **options)
    if backend == "GPUCholesky" and n_out == 1:
        from pyimcom._gpu.driver import uses_fused_pipeline

        assert uses_fused_pipeline(block, False)
    if backend != "GPUCholesky":
        block.coadd_output_stamps(sim_mode=True)
    block.coadd_output_stamps()
    return block


def _assert_image_layers_match(actual, expected):
    for a, b in zip(actual.astype(np.float64), expected.astype(np.float64), strict=True):
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-6


def _precision_reference(monkeypatch, kappac, options):
    from pyimcom.lakernel import CholKernel

    if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
        pytest.skip("reference requires extended-precision arithmetic")
    with monkeypatch.context() as host:
        host.setattr(CholKernel, "_call_single_kappa", solve_reference_stamp)
        host.setattr(CholKernel, "_call_multi_kappa", solve_reference_stamp)
        result = _block("Cholesky", kappac, 1, **options).out_map[0]

    def unexpected_cpu_solve(*_args):
        pytest.fail("GPUCholesky must solve the sensitive stamp on CUDA")

    monkeypatch.setattr(CholKernel, "_call_single_kappa", unexpected_cpu_solve)
    monkeypatch.setattr(CholKernel, "_call_multi_kappa", unexpected_cpu_solve)
    return result


def _check_sensitive_images(monkeypatch, kappac, options, explicit):
    expected = _precision_reference(monkeypatch, kappac, options)
    gpu = _prepared_block("GPUCholesky", kappac, 1, **options)
    if explicit:
        gpu.coadd_output_stamps(sim_mode=True)
    gpu.coadd_output_stamps()
    assert hasattr(gpu, "sysmata") == explicit
    _assert_image_layers_match(gpu.out_map[0], expected)


@pytest.mark.parametrize(
    ("kappac", "n_out"), [([5e-6], 1), ([2e-4], 1), ([2e-4, 2e-3, 2e-2], 1), ([2e-4, 2e-3, 2e-2], 2)]
)
def test_gpu_block_images_agree_with_stock(cuda, kappac, n_out):
    """Run both PyImcom paths with rotation, unequal overlap, two layers, and fade."""
    cpu = _block("Cholesky", kappac, n_out)
    gpu = _block("GPUCholesky", kappac, n_out)
    _assert_image_layers_match(gpu.out_map.reshape(n_out * 2, -1), cpu.out_map.reshape(n_out * 2, -1))
    assert gpu.T_weightmap.shape == cpu.T_weightmap.shape
    assert np.isfinite(gpu.Neff_map).all()
    if n_out == 1:
        assert not hasattr(gpu, "outstamps")  # No stock simulation on ordinary fused runs.


@pytest.mark.parametrize(
    ("settings", "fused"),
    [
        (dict(outpsf="AIRYOBSC", psf_circ=True, psf_norm=True), True),
        (dict(amp_penalty=(0.125, 0.25)), False),
        (dict(psf_interp="G4460"), False),
        (dict(psfsplit=(4.0, 9.0, 0.01)), False),
    ],
    ids=["airy-normalized", "fourier-penalty", "g4460", "split-psf"],
)
def test_gpu_coadds_additional_psf_settings(cuda, settings, fused):
    """Exercise both device overlap assembly and explicit CUDA weights."""
    from pyimcom._gpu.driver import uses_fused_pipeline

    if settings.get("psf_interp") == "G4460" and not ps._hasG4460:
        pytest.skip("G4460 interpolator is unavailable")
    cpu = _prepared_block("Cholesky", [2e-4], 1, settings=settings)
    cpu.coadd_output_stamps(sim_mode=True)
    cpu.coadd_output_stamps()
    gpu = _prepared_block("GPUCholesky", [2e-4], 1, settings=settings)
    assert uses_fused_pipeline(gpu, False) == fused
    gpu.coadd_output_stamps()
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])
    for name in ("UC", "Sigma", "Tsum", "Neff", "T_weightmap"):
        field = name if name == "T_weightmap" else name + "_map"
        np.testing.assert_allclose(getattr(gpu, field), getattr(cpu, field), rtol=1e-6, atol=5e-7)


@pytest.mark.parametrize("kappac", [[2e-4], [2e-4, 2e-3, 2e-2]], ids=["single", "multi"])
def test_gpu_native_fp64_without_fixed_point(cuda, kappac, monkeypatch):
    """Without fixed-point acceleration the solution must still run on the GPU."""
    from cupy_backends.cuda.libs import cublas

    from pyimcom.lakernel import CholKernel

    options = dict(stamp_width=15)
    cpu = _block("Cholesky", kappac, 1, **options)
    monkeypatch.setattr(cublas, "getVersion", lambda _handle: 130000)

    def no_cpu_solve(*_args):
        pytest.fail("native CUDA configuration unexpectedly dispatched to CPU Cholesky")

    monkeypatch.setattr(CholKernel, "_call_single_kappa", no_cpu_solve)
    monkeypatch.setattr(CholKernel, "_call_multi_kappa", no_cpu_solve)
    gpu = _block("GPUCholesky", kappac, 1, **options)
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])


@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit-stamps"])
@pytest.mark.parametrize(
    ("kappac", "options"),
    [
        ([1e-7], dict(dither=0.0007, target_sigma=0.55)),
        ([1e-8], dict(dither=0.0007, target_sigma=0.55)),
        ([1e-8], dict(dither=0.0007, target_sigma=1.05)),
        ([1e-6], dict(stamp_width=16, dither=0.005)),
        ([5e-6], dict(dither=0.0007, target_sigma=0.43)),
        ([1e-7, 1e-5, 1e-3], dict(dither=0.0007, target_sigma=0.55, limits=(0.0, 1000.0))),
        ([1e-6, 1e-5, 1e-4], dict(stamp_width=16, dither=0.02, limits=(0.0, 1000.0))),
    ],
    ids=[
        "science",
        "weaker-science",
        "white-noise",
        "nearly-aligned",
        "narrow-target",
        "multi-node",
        "multi-node-nearly-aligned",
    ],
)
def test_weak_regularization_matches_extended_precision(cuda, monkeypatch, kappac, options, explicit):
    """The GPU preserves the science and noise images without FP32 weight rounding."""
    _check_sensitive_images(monkeypatch, kappac, options, explicit)


def test_gpu_zero_shift_agrees_with_stock(cuda):
    """A single unshifted node remains supported on CUDA."""
    cpu = _block("Cholesky", [0.0], 1)
    gpu = _block("GPUCholesky", [0.0], 1)
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])
    np.testing.assert_allclose(gpu.Sigma_map, cpu.Sigma_map, rtol=1e-6, atol=1e-7)


def test_gpu_block_with_no_selected_inputs(cuda):
    """Empty stamps still blend zero signal and unit PSF leakage."""
    block = _block("GPUCholesky", [2e-4, 2e-3, 2e-2], 1, empty=True)
    assert np.count_nonzero(block.out_map) == 0
    assert np.count_nonzero(block.Sigma_map) == 0
    np.testing.assert_allclose(block.UC_map[:, 2:-2, 2:-2], 1.0)


def test_gpu_native_pair_cache_can_be_disabled(cuda):
    """Disabling native reuse leaves the overlapping stamps unchanged."""
    from pyimcom._gpu.driver import run_block

    keys = [(1, 1), (1, 2), (2, 1), (2, 2)]
    images = []
    for cache_native in (True, False):
        block = _prepared_block("GPUCholesky", [2e-4], 1)
        stamps = []
        stats = run_block(
            block, keys, lambda stamp, images=stamps: images.append(stamp.outimage), cache_native=cache_native
        )
        assert (stats["cached_native_pairs"] > 0) == cache_native
        assert (stats["reused_native_entries"] > 0) == cache_native
        images.append(stamps)
    for cached, uncached in zip(*images, strict=True):
        _assert_image_layers_match(cached[0], uncached[0])


def test_gpu_native_pair_cache_is_optional_under_memory_pressure(cuda, monkeypatch):
    """A cache allocation failure must not discard the GPU coadd."""
    from pyimcom._gpu.overlap_cuda import NativePairCache

    tiles = {0: (np.zeros((7, 2)), 0, np.zeros(7, dtype=np.int32))}
    cache = NativePairCache(cuda, None, tiles, [[(0, None)], [(0, None)]])
    size = cache.arena_size
    assert size == 49

    def memory_exhausted(*_args, **_kwargs):
        raise cuda.cuda.memory.OutOfMemoryError(size * 8, 0)

    with monkeypatch.context() as patch:
        patch.setattr(cuda, "empty", memory_exhausted)
        assert cache.gather([(0, None)], None, None, 1, 1, 1, 1) == ()
    assert cache.stats["native_cache_arena_bytes"] == 0
    assert cache.gather([(0, None)], None, None, 1, 1, 1, 1) == ()


@pytest.mark.parametrize("kappac", [[2e-4], [2e-4, 2e-3, 2e-2]], ids=["single", "multi"])
def test_gpu_handles_halo_with_no_retained_columns(cuda, kappac):
    """An input-bearing halo can contribute nothing to an offset crop."""
    from pyimcom._gpu.driver import run_block

    block = _prepared_block("GPUCholesky", kappac, 1)
    keys = [(1, 1), (1, 2)]
    side = block.cfg.n2f
    whole = []
    run_block(block, keys, lambda stamp: whole.append(stamp.outimage))
    assert all(np.count_nonzero(image) for image in whole)

    columns = np.arange(side**2, dtype=np.int32).reshape(side, side)[:, 2:5]
    cropped_columns = np.ascontiguousarray(columns)

    def retained(stamp):
        return np.empty((side, 0), dtype=np.int32) if stamp.i_st == 1 else cropped_columns

    cropped = []
    stats = run_block(
        block,
        keys,
        lambda stamp: cropped.append(stamp.outimage),
        output_columns=retained,
        max_solve_streams=1,
    )
    assert stats["solve_streams"] == stats["gpu_solve_streams_cap"] == 1
    for i, image in enumerate(cropped):
        expected = np.zeros_like(image)
        if i == 1:
            expected[..., :, 2:5] = whole[i][..., :, 2:5]
        np.testing.assert_allclose(image, expected, rtol=1e-6, atol=1e-7)


def test_gpu_gaussian_weights_converge_with_nearly_aligned_exposures(cuda):
    """A successful FP32 factor is not sufficient at small regularization."""
    options = dict(stamp_width=16, dither=0.005)
    cpu = _block("Cholesky", [5e-6], 1, **options)
    gpu = _block("GPUCholesky", [5e-6], 1, **options)
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])
    np.testing.assert_allclose(gpu.Sigma_map, cpu.Sigma_map, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    ("kappac", "options"),
    [
        ([5e-6, 1e-5, 1e-4], dict(stamp_width=16, dither=0.02, limits=(0.0, 1000.0))),
        ([2e-4, 2e-3, 2e-2], dict(target_sigma=1.05)),
    ],
    ids=["weak-nearly-aligned", "narrow-target"],
)
def test_gpu_multi_node_coadd_matches_stock(cuda, kappac, options):
    """Preserve image accuracy on scenes sensitive to approximate weights."""
    cpu = _block("Cholesky", kappac, 1, **options)
    gpu = _block("GPUCholesky", kappac, 1, **options)
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])


@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit-stamps"])
@pytest.mark.parametrize(
    ("kappac", "dither"),
    [([5e-6, 5.5e-6, 6.5e-6], 0.009), ([1e-5, 1.1e-5, 1.3e-5], 5e-5)],
    ids=["below-cutoff", "at-cutoff"],
)
def test_gpu_close_regularization_nodes_keep_image_accuracy(cuda, monkeypatch, kappac, dither, explicit):
    """Close nodes magnify solve and reduction roundoff even above the weak-shift floor."""
    options = dict(stamp_width=16, dither=dither, target_sigma=1.05, limits=(0.0, 20.0))
    _check_sensitive_images(monkeypatch, kappac, options, explicit)


@pytest.mark.parametrize("eigenvalue", [0.5, -1e-3], ids=["positive", "repaired"])
def test_gpu_dependent_node_weights_are_finite(cuda, eigenvalue):
    """Exactly dependent candidates and zero targets need no artificial extra modes."""
    from pyimcom._gpu.modes import PanelImcomWeightSolver
    from pyimcom._gpu.regularization import solve_regularization_nodes
    from pyimcom.lakernel import build_reduced_T_wrap

    cp = cuda
    a = cp.diag(cp.asarray([eigenvalue, 1.0, 2.0]))
    rhs = cp.asarray([[0.25, 0.0], [0.0, 0.0], [0.0, 0.0]])
    kappac = np.array([1e-5, 1.0001e-5, 1.0003e-5])
    with PanelImcomWeightSolver() as solver:
        result, _ = solve_regularization_nodes(
            solver,
            a,
            rhs,
            c=1.0,
            kappac=kappac,
            leakage_limit=2.0,
            noise_limit=1e8,
            select=build_reduced_T_wrap,
        )
    weights, _, _, selected = (value.get() for value in result)
    expected = np.zeros_like(weights)
    expected[0, 0] = 0.25 / (max(eigenvalue, 0.0) + selected[0])
    np.testing.assert_allclose(weights, expected, rtol=1e-7, atol=0)


def test_gpu_orthogonal_nodes_share_diagonal_repair(cuda):
    """The reduced model must use the same operator that formed its basis."""
    from pyimcom._gpu.modes import PanelImcomWeightSolver
    from pyimcom._gpu.regularization import solve_regularization_nodes
    from pyimcom.lakernel import build_reduced_T_wrap

    a = np.diag([-1e-4, 0.0, 1e-5, 4e-5, 2e-4, 5e-4, 1e-3, 2e-3])
    b = np.column_stack((np.linspace(0.002, 0.013, len(a)), np.linspace(0.01, 0.002, len(a))))
    nodes = np.array([1e-5, 1.2e-4, 2.2e-4])
    repair = abs(a[0, 0]) + 1e-16
    repaired = a.astype(np.longdouble) + repair * np.eye(len(a), dtype=np.longdouble)
    expected = _weights(repaired, b.astype(np.longdouble), 1.0, nodes, 2.0, 1e8)
    with PanelImcomWeightSolver() as solver:
        products, status = solve_regularization_nodes(
            solver,
            cuda.asarray(a),
            cuda.asarray(b),
            c=1.0,
            kappac=nodes,
            leakage_limit=2.0,
            noise_limit=1e8,
            select=build_reduced_T_wrap,
        )
    assert [info.diagonal_repair for info in status] == pytest.approx([repair] * len(nodes))
    np.testing.assert_allclose(products[0].get().T, expected, rtol=1e-7, atol=0.0)


def test_gpu_node_selection_accounts_for_refinement_residual(cuda):
    """The reduced matrix must describe the basis that was actually computed."""
    from pyimcom._gpu.refinement import RefinementInfo
    from pyimcom._gpu.regularization import solve_regularization_nodes
    from pyimcom.lakernel import build_reduced_T_wrap

    diagonal = np.array([0.003, 0.04, 0.1, 0.23])
    nodes = np.array([1e-5, 1e-4, 1e-3])
    target = cuda.arange(1.0, 9.0).reshape(4, 2) / 100
    candidates = []

    class InexactSolver:
        cp = cuda

        def solve(self, overlap, targets, penalty, *, accept_residual=None, **_options):
            shifted = overlap.diagonal()[:, None] + penalty
            weights = targets / shifted * (1.0 + 5e-13)
            candidates.append(weights.get())
            if accept_residual is not None:
                accept_residual(weights, targets - shifted * weights)
            return weights, RefinementInfo(0, 5e-13, False)

    def select(noise, cross, projected, *args):
        w = np.asarray(candidates)
        expected = np.einsum("pij,i,qij->jpq", w, diagonal, w)
        np.testing.assert_allclose(projected.reshape(expected.shape), expected, rtol=2e-15, atol=0)
        build_reduced_T_wrap(noise, cross, projected, *args)

    solve_regularization_nodes(
        InexactSolver(),
        cuda.diag(cuda.asarray(diagonal)),
        target,
        c=1.0,
        kappac=nodes,
        leakage_limit=2.0,
        noise_limit=1e8,
        select=select,
    )


def test_gpu_save_full_stamp_weights_without_visualization(cuda):
    """Manual simulation must prepare explicit stamps even on a fused GPU config."""
    weights = []
    for backend in ("Cholesky", "GPUCholesky"):
        block = _prepared_block(backend, [2e-4], 1)
        block.coadd_output_stamps(sim_mode=True)
        stamp = block.outstamps[1][1]
        stamp(save_t=True)
        weights.append(stamp.T)
    np.testing.assert_allclose(weights[1], weights[0], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("tempfile", [False, True], ids=["memory", "disk"])
def test_gpu_rebuild_discards_old_output_stamp_plan(cuda, tmp_path, tempfile):
    """Rebuilding inputs must not apply a prepared stamp to its old data."""
    reference = _block("Cholesky", [2e-4], 1).out_map.copy()
    block = _prepared_block("GPUCholesky", [2e-4], 1)
    if tempfile:
        block.cfg.tempfile = str(tmp_path)
        block.cache_dir = tmp_path
    block.coadd_output_stamps(sim_mode=True)
    if tempfile:
        block.outstamps[2][1](save_t=True)
        assert list(tmp_path.glob("iisubmat_*.npy"))

    block.inimages = list(_exposures(block, empty=False, dither=None))
    for inimage in block.inimages:
        inimage.data[0] *= 2.0
        inimage.clear = lambda: None
    block.use_instamps = np.ones((4, 4), dtype=bool)
    block.build_input_stamps()
    assert not hasattr(block, "outstamps")
    assert not list(tmp_path.glob("iisubmat_*.npy"))
    block.coadd_output_stamps()

    reference[:, 0] *= 2.0
    np.testing.assert_allclose(block.out_map, reference, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("kappac", [[2e-4], [2e-4, 2e-3, 2e-2]], ids=["single", "multi"])
def test_gpu_fused_overlap_includes_flat_penalty(cuda, kappac):
    """Preserve the exposure penalty for both the single- and multi-node solve."""
    unpenalized = _block("Cholesky", kappac, 1)
    cpu = _block("Cholesky", kappac, 1, flat_penalty=2e-7)
    gpu = _block("GPUCholesky", kappac, 1, flat_penalty=2e-7)
    assert not np.allclose(unpenalized.out_map, cpu.out_map)
    _assert_image_layers_match(gpu.out_map[0], cpu.out_map[0])


def test_gpu_fp64_blocked_solve_with_partial_panel(cuda, monkeypatch):
    """Check the direct fast path, including a partial final Cholesky panel."""
    from pyimcom._gpu.direct import FP64_PANEL
    from pyimcom._gpu.modes import GaussianImcomWeightSolver

    cp = cuda
    n = 2 * FP64_PANEL + 7
    rng = np.random.default_rng(612)
    basis = cp.asarray(rng.normal(0, 0.03, (n, 12)))
    overlap = basis @ basis.T
    diagonal = cp.arange(n)
    overlap[diagonal, diagonal] += 0.03
    original = overlap.copy()
    expected = cp.asarray(rng.normal(size=(n, 9)))
    shift = 1e-8
    targets = overlap @ expected + shift * expected

    def forbidden_fallback(*args):
        pytest.fail("the blocked FP64 solve fell back to native Cholesky")

    with GaussianImcomWeightSolver(3, 1.2, (9, 9), fast_modes=True) as solver:
        if not solver._blocked_direct or solver._early_handle is None:
            pytest.skip("requires the tuned cuBLAS FP64 panel path")
        monkeypatch.setattr(solver, "_direct", forbidden_fallback)
        actual, info = solver.solve(overlap, targets, shift, overwrite_overlap=True)
    assert info.used_direct
    np.testing.assert_allclose(actual.get(), expected.get(), rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(overlap.get(), original.get())


@pytest.mark.parametrize("large", [False, True], ids=["ordinary", "blocked-eligible-size"])
def test_gpu_rejected_gaussian_modes_use_native_cholesky_once(cuda, monkeypatch, large):
    """A rejected mode solve must not try another fast solver."""
    from pyimcom._gpu import modes
    from pyimcom._gpu.direct import FP64_PANEL
    from pyimcom._gpu.modes import GaussianImcomWeightSolver
    from pyimcom._gpu.refinement import ImcomWeightSolver

    cp = cuda
    penalty = 1e-3
    n = 2 * FP64_PANEL if large else 32
    overlap = cp.eye(n)
    targets = cp.ones((n, 9), order="F")

    def unexpected_fast_solve(*args, **kwargs):
        pytest.fail("a rejected mode solve attempted another fast path")

    with GaussianImcomWeightSolver(3, 1.2, (9, 9), fast_modes=True) as solver:
        if solver._early_handle is None:
            pytest.skip("requires fixed-point cuBLAS")
        monkeypatch.setattr(solver, "_mode_solve", lambda *a, **kw: (None, None))
        monkeypatch.setattr(modes, "blocked_cholesky_solve", unexpected_fast_solve)
        monkeypatch.setattr(ImcomWeightSolver, "solve", unexpected_fast_solve)
        calls = []
        direct = solver._direct

        def native(matrix, rhs):
            calls.append(1)
            return direct(matrix, rhs)

        monkeypatch.setattr(solver, "_direct", native)
        actual, info = solver.solve(overlap, targets, penalty, overwrite_overlap=True)

    assert len(calls) == 1
    assert info.used_direct
    np.testing.assert_allclose(actual.get(), 1 / (1 + penalty), atol=3e-15)
    np.testing.assert_array_equal(overlap.get(), np.eye(n))


def test_gpu_blocked_solve_retries_small_pivots(cuda, monkeypatch):
    """A positive factorization can have inaccurate weights for nearly redundant inputs."""
    from scipy.linalg import cho_factor, cho_solve

    from pyimcom._gpu.direct import FP64_PANEL
    from pyimcom._gpu.modes import GaussianImcomWeightSolver

    cp = cuda
    n, width = 2 * FP64_PANEL + 14, 8
    rng = np.random.default_rng(31)
    basis = 0.03 * np.abs(rng.normal(size=(n, 120)))
    overlap = basis @ basis.T
    penalty = 2e-7 * overlap.diagonal().mean()
    targets = basis @ np.abs(rng.normal(size=(basis.shape[1], width**2)))
    layers = rng.normal(size=(n, 3)).astype(np.float32)
    shifted = overlap + penalty * np.eye(n)
    reference = (cho_solve(cho_factor(shifted, lower=True), targets).T.astype(np.float32) @ layers).astype(
        np.float64
    )
    used_native = False
    with GaussianImcomWeightSolver(width, 1.2, (width**2, width**2), fast_modes=True) as solver:
        if not solver._blocked_direct or solver._early_handle is None:
            pytest.skip("requires the tuned cuBLAS FP64 panel path")
        native = solver._direct

        def record_native(matrix, rhs):
            nonlocal used_native
            used_native = True
            return native(matrix, rhs)

        monkeypatch.setattr(solver, "_direct", record_native)
        device_overlap = cp.asarray(overlap)
        weights, _ = solver.solve(
            device_overlap, cp.asarray(targets, order="F"), penalty, overwrite_overlap=True
        )
    actual = weights.get().astype(np.float32).astype(np.float64).T @ layers
    assert np.all(np.linalg.norm(actual - reference, axis=0) <= 1e-6 * np.linalg.norm(reference, axis=0))
    assert used_native
    np.testing.assert_array_equal(device_overlap.get(), overlap)
