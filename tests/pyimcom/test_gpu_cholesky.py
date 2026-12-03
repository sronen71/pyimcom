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
):
    cfg = _config(backend, kappac, n_out, stamp_width=stamp_width, flat_penalty=flat_penalty)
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


@pytest.mark.parametrize(
    ("kappac", "n_out"), [([0.0], 1), ([2e-4], 1), ([2e-4, 2e-3, 2e-2], 1), ([2e-4, 2e-3, 2e-2], 2)]
)
def test_gpu_block_images_agree_with_stock(cuda, kappac, n_out):
    """Run both PyImcom paths with rotation, unequal overlap, two layers, and fade."""
    cpu = _block("Cholesky", kappac, n_out)
    gpu = _block("GPUCholesky", kappac, n_out)
    for actual, expected in zip(
        gpu.out_map.reshape(n_out * 2, -1), cpu.out_map.reshape(n_out * 2, -1), strict=True
    ):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6
    assert gpu.T_weightmap.shape == cpu.T_weightmap.shape
    assert np.isfinite(gpu.Neff_map).all()
    if n_out == 1:
        assert not hasattr(gpu, "outstamps")  # No stock simulation on ordinary fused runs.


def test_gpu_block_with_no_selected_inputs(cuda):
    """Empty stamps still blend zero signal and unit PSF leakage."""
    block = _block("GPUCholesky", [2e-4, 2e-3, 2e-2], 1, empty=True)
    assert np.count_nonzero(block.out_map) == 0
    assert np.count_nonzero(block.Sigma_map) == 0
    np.testing.assert_allclose(block.UC_map[:, 2:-2, 2:-2], 1.0)


def test_gpu_gaussian_weights_converge_with_nearly_aligned_exposures(cuda):
    """A successful FP32 factor is not sufficient at small regularization."""
    options = dict(stamp_width=16, dither=0.005)
    cpu = _block("Cholesky", [1e-6], 1, **options)
    gpu = _block("GPUCholesky", [1e-6], 1, **options)
    for actual, expected in zip(gpu.out_map[0], cpu.out_map[0], strict=True):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6
    np.testing.assert_allclose(gpu.Sigma_map, cpu.Sigma_map, rtol=1e-6, atol=1e-7)


def test_gpu_multi_node_checks_adjoint_convergence(cuda):
    """The multi-node shortcut must not accept an unconverged layer solve."""
    options = dict(stamp_width=16, dither=0.02, limits=(0.0, 1000.0))
    kappac = [1e-6, 1e-5, 1e-4]
    cpu = _block("Cholesky", kappac, 1, **options)
    gpu = _block("GPUCholesky", kappac, 1, **options)
    for actual, expected in zip(gpu.out_map[0], cpu.out_map[0], strict=True):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


def test_gpu_adjoint_checks_contributions_with_small_estimated_changes(cuda):
    """The old skip heuristic missed real error with standard noise and leakage limits."""
    kappac = [2e-4, 2e-3, 2e-2]
    cpu = _block("Cholesky", kappac, 1, target_sigma=1.05)
    gpu = _block("GPUCholesky", kappac, 1, target_sigma=1.05)
    for actual, expected in zip(gpu.out_map[0], cpu.out_map[0], strict=True):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


def test_gpu_close_regularization_nodes_keep_image_accuracy(cuda):
    """Nearly aligned dithers can magnify errors when the nodes are close."""
    kappac = [5e-6, 5.5e-6, 6.5e-6]
    options = dict(stamp_width=16, dither=0.009, target_sigma=1.05, limits=(0.0, 20.0))
    cpu = _block("Cholesky", kappac, 1, **options).out_map[0].astype(np.float64)
    gpu = _block("GPUCholesky", kappac, 1, **options).out_map[0].astype(np.float64)
    assert np.all(np.linalg.norm(gpu - cpu, axis=(1, 2)) <= 1e-6 * np.linalg.norm(cpu, axis=(1, 2)))


def test_unconverged_adjoint_layer_solve_is_rejected():
    """Check the residual of the returned iterate, including the last correction."""
    from pyimcom._gpu.adjoint import AdjointUnavailable, _checked_layer_solve

    solver = SimpleNamespace(
        cp=np,
        _early_handle=object(),
        _residual_handle=object(),
        _set_early_bits=lambda *_: 0,
        max_corrections=5,
        tolerance=1e-12,
    )
    data = np.array([[1.0, 0.0], [2.0, 0.0]])
    norm2 = np.array([5.0, 1.0])

    def residual(q, _handle):
        return data - 2 * q

    good = _checked_layer_solve(solver, lambda r: r / 2, residual, data.astype(np.float32), norm2)
    np.testing.assert_array_equal(good, data / 2)
    with pytest.raises(AdjointUnavailable, match="FP64 residual tolerance"):
        _checked_layer_solve(solver, lambda r: r / 10, residual, data.astype(np.float32), norm2)


def test_gpu_adjoint_solves_every_nonzero_node(cuda, monkeypatch):
    """A small nonzero coefficient contributes checked products, unlike a zero one."""
    from pyimcom._gpu import adjoint
    from pyimcom._gpu.modes import PanelImcomWeightSolver

    cp = cuda
    n, m = 32, 9
    rng = np.random.default_rng(531)
    targets = rng.uniform(0.1, 1.0, (n, m))
    data = rng.normal(size=(n, 3))
    kappac = np.array([1e-4, 1e-3, 1e-2])
    coefficients = np.tile([0.998, 0.002, 0.0], (m, 1))
    monkeypatch.setattr(
        adjoint, "select_reduced_nodes", lambda *_: (coefficients, np.ones(m), np.ones(m), np.ones(m))
    )

    with PanelImcomWeightSolver(tolerance=1e-12, max_corrections=5) as solver:
        if solver._early_handle is None:
            pytest.skip("requires fixed-point cuBLAS")
        result = adjoint.solve_adjoint_products(
            solver,
            cp.eye(n),
            cp.asarray(targets),
            data,
            c=1.0,
            kappac=kappac,
            leakage_limit=1e-6,
            noise_limit=0.5,
            select=None,
        )
    assert result.refined_nodes == (0, 1)
    expected = (targets.T @ data) * (coefficients @ (1.0 / (1.0 + kappac)))[:, None]
    np.testing.assert_allclose(result.values.get(), expected, rtol=1e-10, atol=1e-10)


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
    for actual, expected in zip(gpu.out_map[0], cpu.out_map[0], strict=True):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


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
