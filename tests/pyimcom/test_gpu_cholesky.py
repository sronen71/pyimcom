"""Check the CUDA backend against stock Cholesky without a survey download."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS

from pyimcom.coadd import Block, InStamp
from pyimcom.config import Config
from pyimcom.psfutil import PSFGrp, PSFOvl


def _config(backend, kappac, n_out=1):
    return Config(
        json.dumps(
            {
                "OBSFILE": None,
                "INDATA": ["", "anlsim"],
                "INPSF": ["", "anlsim", 4],
                "FILTER": 2,
                "CTR": [21.0, -17.0],
                "BLOCK": 1,
                "OUTSIZE": [2, 8, 0.04],
                "OUT": "",
                "EXTRAINPUT": ["whitenoise10"],
                "NPIXPSF": 16,
                "INPAD": 0.24,
                "FADE": 1,
                "NOUT": n_out,
                "OUTPSF": "GAUSSIAN",
                "OUTPSF2": "GAUSSIAN",
                "EXTRASMOOTH2": 1.15,
                "LAKERNEL": backend,
                "KAPPAC": kappac,
            }
        )
    )


def _cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA runtime unavailable")
    return cp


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


def _exposures(block, *, empty):
    rng = np.random.default_rng(1344)
    axis = np.arange(-13, 14)
    kernel = np.exp(-0.5 * ((axis[:, None] / 2.2) ** 2 + ((axis[None, :] - 0.12) / 1.9) ** 2))
    kernel /= kernel.sum()

    def evaluate(_world, *, use_shortrange=False):
        return kernel

    for j, angle in enumerate([0.0, 0.17, -0.19]):
        wcs = block.outwcs.deepcopy()
        wcs.wcs.cdelt *= 2.6
        wcs.wcs.crpix = [5.2 + 0.47 * j, 4.7 + 0.27 * j]
        wcs.wcs.pc = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        yy, xx = np.mgrid[:10, :11]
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
            if empty or not (0 <= i < 4 and 0 <= jj < 4) or (k + j) % 7 == 0 or (j == 2 and x > 7):
                continue
            m = fields["pix_count"][jj, i]
            fields["pix_count"][jj, i] += 1
            fields["x_val"][jj, i, m] = x
            fields["y_val"][jj, i, m] = y
            fields["data"][:, jj, i, m] = [np.sin(0.06 * x) + 0.03 * y, rng.normal()]

        def inverse(points, wcs=wcs):
            return wcs.all_world2pix(block.outwcs.all_pix2world(points, 0), 0)

        yield SimpleNamespace(inwcs=wcs, get_psf_pos=evaluate, outpix2world2inpix=inverse, **fields)


def _block(backend, kappac, n_out, *, empty=False):
    block = Block(_config(backend, kappac, n_out), run_coadd=False)
    _grid(block)
    block.inimages = list(_exposures(block, empty=empty))
    block.n_inimage = len(block.inimages)
    block.j_st_min = block.i_st_min = 1
    block.j_st_max = block.i_st_max = 2
    block.nrun = 4
    block.outpsfgrp = PSFGrp(in_or_out=False, blk=block)
    block.outpsfovl = PSFOvl(block.outpsfgrp)
    block.instamps = [[InStamp(block, j, i) for i in range(4)] for j in range(4)]
    block.coadd_output_stamps(sim_mode=True)
    block.coadd_output_stamps()
    return block


@pytest.mark.parametrize(
    ("kappac", "n_out"), [([0.0], 1), ([2e-4], 1), ([2e-4, 2e-3, 2e-2], 1), ([2e-4, 2e-3, 2e-2], 2)]
)
def test_gpu_block_images_agree_with_stock(kappac, n_out):
    """Run both PyImcom paths with rotation, unequal overlap, two layers, and fade."""
    _cuda()
    cpu = _block("Cholesky", kappac, n_out)
    gpu = _block("GPUCholesky", kappac, n_out)
    for actual, expected in zip(
        gpu.out_map.reshape(n_out * 2, -1), cpu.out_map.reshape(n_out * 2, -1), strict=True
    ):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6
    assert gpu.T_weightmap.shape == cpu.T_weightmap.shape
    assert np.isfinite(gpu.Neff_map).all()


def test_gpu_block_with_no_selected_inputs():
    """Empty stamps still blend zero signal and unit PSF leakage."""
    _cuda()
    block = _block("GPUCholesky", [2e-4, 2e-3, 2e-2], 1, empty=True)
    assert np.count_nonzero(block.out_map) == 0
    assert np.count_nonzero(block.Sigma_map) == 0
    np.testing.assert_allclose(block.UC_map[:, 2:-2, 2:-2], 1.0)
