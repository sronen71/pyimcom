"""GPU integration contracts that can also run on CPU-only CI."""

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS, Sip

from pyimcom._gpu.projection_wcs import detector_offsets, projection_matrix


@pytest.mark.parametrize("projection", ["TAN", "STG"])
@pytest.mark.parametrize("sip", [False, True])
def test_composed_projection_matches_wcslib(projection, sip):
    """Check the direct transform against Astropy's general WCS path."""

    def wcs(kind, crval, crpix, scale, angle):
        model = WCS(naxis=2)
        model.wcs.ctype = [f"RA---{kind}", f"DEC--{kind}"]
        model.wcs.crval, model.wcs.crpix = crval, crpix
        model.wcs.cdelt = np.array([-scale, scale]) / 3600
        c, s = np.cos(angle), np.sin(angle)
        model.wcs.pc = [[c, -s], [s, c]]
        model.wcs.set()
        return model

    out = wcs(projection, [19.8, -25.3], [301.5, 405.5], 0.04, 0.07)
    native = wcs("TAN-SIP" if sip else "TAN", [19.81, -25.31], [2044.5, 2044.5], 0.11, -0.34)
    a, b = (np.zeros((3, 3)) for _ in range(2)) if sip else (np.empty((0, 0)),) * 2
    if sip:
        a[2, 0], a[1, 1], b[0, 2] = 1e-7, -1.8e-7, 1.6e-7
        native.sip = Sip(a, b, np.zeros_like(a), np.zeros_like(b), native.wcs.crpix)

    xy = np.array([383.5, 357.5])
    offsets = np.random.default_rng(19).uniform(-40.0, 40.0, size=(70, 2))
    world = out.all_pix2world(xy + offsets, 0)
    center = out.all_pix2world([xy], 0)
    options = dict(maxiter=50, tolerance=1e-10)
    native_origin = native.all_world2pix(center, 0, **options)[0]
    expected = (native.all_world2pix(world, 0, **options) - native_origin) * 8
    transform = projection_matrix(out, native)
    assert transform is not None
    actual, ok = detector_offsets(
        transform,
        xy + 1 - out.wcs.crpix,
        offsets,
        a,
        b,
        options["maxiter"],
        options["tolerance"],
        native_origin + 1 - native.wcs.crpix,
        8,
    )
    assert ok
    np.testing.assert_allclose(actual.T, expected, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("certify", [False, True])
def test_benchmark_passes_timed_cuda_controls(monkeypatch, certify):
    """The timed adapter must honor the same controls as warm-up."""
    from scripts import benchmark_gpu

    key = (1, 2)
    stamp = SimpleNamespace(j_st=key[0], i_st=key[1])
    block = SimpleNamespace(cfg=object(), patch=object())
    benchmark = SimpleNamespace(
        _retained_stamp_columns=lambda *_: np.empty((4, 0), dtype=np.int32),
        _blend=lambda *_: ({}, [{"stamp_yx": key}], 0.0),
    )
    projection = object()
    monkeypatch.setattr(benchmark_gpu, "_automatic_grid", lambda _: None)

    def run_block(actual_block, keys, _consume, **options):
        assert actual_block is block
        assert keys == [key]
        assert options["max_solve_streams"] == 1
        assert options["workers"] == 2
        assert options["cache_native"] is False
        assert options["projection"] is projection
        assert options["fast"] is not certify
        assert options["correction_widths"] == (76, 48)
        if certify:
            assert options["output_columns"] is None
        else:
            assert options["output_columns"](stamp).size == 0
        return {"solve_streams": 1}

    monkeypatch.setattr(benchmark_gpu, "run_block", run_block)
    _, records, stats, _ = benchmark_gpu._run_gpu(
        benchmark,
        block,
        [key],
        certify=certify,
        workers=2,
        stationary=True,
        widths=(76, 48),
        cache=False,
        projection=projection,
        max_solve_streams=1,
    )
    assert stats["solve_streams"] == 1
    assert records[0]["exposure_weight_scope"] == ("full-stamp" if certify else "retained-output-columns")
