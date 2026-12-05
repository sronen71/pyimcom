"""Extended-precision reference for the small numerical CUDA test stamps."""

import numpy as np


def _factor(matrix):
    lower = np.zeros_like(matrix)
    for row in range(matrix.shape[-1]):
        squared = np.sum(lower[..., row, :row] ** 2, axis=-1)
        lower[..., row, row] = np.sqrt(matrix[..., row, row] - squared)
        projected = np.sum(lower[..., row + 1 :, :row] * lower[..., row : row + 1, :row], axis=-1)
        lower[..., row + 1 :, row] = (matrix[..., row + 1 :, row] - projected) / lower[..., row, row][
            ..., None
        ]
    return lower


def _solve(lower, targets):
    result = targets.copy()
    n = lower.shape[-1]
    for i in range(n):
        result[..., i, :] -= np.sum(lower[..., i, :i][..., None] * result[..., :i, :], axis=-2)
        result[..., i, :] /= lower[..., i, i][..., None]
    for i in range(n - 1, -1, -1):
        result[..., i, :] -= np.sum(lower[..., i + 1 :, i][..., None] * result[..., i + 1 :, :], axis=-2)
        result[..., i, :] /= lower[..., i, i][..., None]
    return result


def _weights(a, b, c, nodes, leakage_limit, noise_limit):
    diag = np.diag_indices(len(a))
    shifts = np.asarray(nodes, dtype=np.longdouble) * c
    candidates = []
    for shift in shifts:
        shifted = a.copy()
        shifted[diag] += shift
        w = _solve(_factor(shifted), b)
        assert np.all(np.linalg.norm(shifted @ w - b, axis=0) <= 2e-13 * np.linalg.norm(b, axis=0))
        candidates.append(w)
    if len(shifts) == 1:
        return candidates[0]

    basis = np.stack(candidates, axis=-1).transpose(1, 0, 2)
    transpose = basis.swapaxes(-1, -2)
    noise = transpose @ basis
    cross = (transpose @ b.T[..., None])[..., 0]
    gram = transpose @ (a @ basis)
    diag_noise = np.diagonal(noise, axis1=-1, axis2=-2)
    leakage = 1 - (cross + shifts * diag_noise) / c
    index = np.full(b.shape[1], len(shifts) - 2)
    for i in range(len(shifts) - 2, 0, -1):
        index -= (index == i) & (leakage[:, i] > leakage_limit) & (diag_noise[:, i] < noise_limit)
    low, high = shifts[index], shifts[index + 1]
    trial = np.sqrt(low * high)
    factor = (high / low) ** np.longdouble(".25")
    for _ in range(12):
        coeff = _solve(_factor(gram + trial[:, None, None] * noise), cross[..., None])
        result = (basis @ coeff)[..., 0].T
        var = np.sum(result**2, axis=0)
        leak = 1 - (np.sum(b * result, axis=0) + trial * var) / c
        trial *= np.where((leak > leakage_limit) & (var < noise_limit), 1 / factor, factor)
        factor = np.sqrt(factor)
    return result


def solve_reference_stamp(kernel):
    """Solve the stock overlap matrices in extended precision, retaining unrounded weights."""
    out = kernel.outst
    low = np.tril(out.sysmata.astype(np.longdouble))
    gram = low + np.tril(low, -1).T
    weights = []
    for targets, c in zip(out.mhalfb, out.outovlc, strict=True):
        b = targets.T.astype(np.longdouble)
        with np.errstate(invalid="raise", divide="raise"):
            w = _weights(gram, b, np.longdouble(c), kernel.kappaC_arr, kernel.ucmin, kernel.smax)
        weights.append(w.T)
    out.T = np.ascontiguousarray(np.stack(weights))
