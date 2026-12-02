"""Direct composition of zenithal output WCS with a TAN or TAN-SIP detector."""

import numpy as np
from astropy.wcs import WCS
from numba import njit


def _tangent_frame(wcs):
    ra, dec = np.radians(wcs.wcs.crval)
    sa, ca, sd, cd = np.sin(ra), np.cos(ra), np.sin(dec), np.cos(dec)
    return np.array([[-sa, ca, 0.0], [-ca * sd, -sa * sd, cd], [ca * cd, sa * cd, sd]])


def projection_matrix(output, detector):
    """Return the sky-plane transform, or None for WCSs requiring WCSLIB."""
    for wcs in (output, detector):
        if (
            not isinstance(wcs, WCS)
            or wcs.pixel_n_dim != 2
            or tuple(map(str, wcs.wcs.cunit)) != ("deg", "deg")
            or wcs.wcs.lonpole != 180.0
            or wcs.wcs.get_pv()
            or wcs.wcs.get_ps()
            or any(getattr(wcs, k) is not None for k in ("cpdis1", "cpdis2", "det2im1", "det2im2"))
        ):
            return None
    ctype = tuple(output.wcs.ctype)
    if (
        output.has_distortion
        or ctype not in (("RA---TAN", "DEC--TAN"), ("RA---STG", "DEC--STG"))
        or tuple(detector.wcs.ctype) not in (("RA---TAN", "DEC--TAN"), ("RA---TAN-SIP", "DEC--TAN-SIP"))
    ):
        return None
    if detector.sip is not None and not np.array_equal(detector.sip.crpix, detector.wcs.crpix):
        return None
    source, target = np.eye(3), np.eye(3)
    cd = np.radians(output.pixel_scale_matrix)
    source[:2, :2] = cd
    target[:2, :2] = np.linalg.inv(np.radians(detector.pixel_scale_matrix))
    transform = target @ _tangent_frame(detector) @ _tangent_frame(output).T @ source
    # The STG sky ray is proportional to (xi, eta, 1-rho²/4). Its
    # normalization cancels when projecting onto the detector tangent plane.
    metric = cd.T @ cd / 4 if ctype[0] == "RA---STG" else np.zeros((2, 2))
    return np.vstack((transform, [metric[0, 0], 2 * metric[0, 1], metric[1, 1]]))


@njit(nogil=True, cache=True)
def _sip_polynomial(coefficients, x, y):
    order = len(coefficients) - 1
    value = 0.0
    for i in range(order, -1, -1):
        row = 0.0
        for j in range(order - i, -1, -1):
            row = row * y + coefficients[i, j]
        value = value * x + row
    return value


@njit(nogil=True, cache=True)
def detector_offsets(matrix, center, offsets, a, b, maxiter, tolerance, native_center, oversample):
    """Evaluate every detector position, including its iterative SIP inverse."""
    n = len(offsets)
    ideal = np.empty((2, n))
    xy = np.empty_like(ideal)
    for k in range(n):
        x, y = center[0] + offsets[k, 0], center[1] + offsets[k, 1]
        z = 1.0 - (matrix[3, 0] * x * x + matrix[3, 1] * x * y + matrix[3, 2] * y * y)
        denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2] * z
        if not denominator > 0.0:
            return xy, False
        ideal[0, k] = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2] * z) / denominator
        ideal[1, k] = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2] * z) / denominator
        xy[0, k], xy[1, k] = ideal[0, k], ideal[1, k]
    if a.size:
        previous = np.inf
        for _ in range(maxiter):
            peak = 0.0
            for k in range(n):
                x, y = xy[0, k], xy[1, k]
                u = ideal[0, k] - _sip_polynomial(a, x, y)
                v = ideal[1, k] - _sip_polynomial(b, x, y)
                step = (u - x) ** 2 + (v - y) ** 2
                if not np.isfinite(step):
                    return xy, False
                peak = max(peak, step)
                xy[0, k], xy[1, k] = u, v
            if peak < tolerance**2:
                break
            if peak >= previous:
                return xy, False
            previous = peak
        else:
            return xy, False
    for k in range(n):
        xy[0, k] = (xy[0, k] - native_center[0]) * oversample
        xy[1, k] = (xy[1, k] - native_center[1]) * oversample
    return xy, True
