"""Stock IMCOM reduced-basis regularization from device-resident node solves."""

from dataclasses import replace
from functools import cache

import numpy as np

from .encoded_overlap import EncodedOverlap

_OUTPUT_UNIT_ROUNDOFF = np.finfo(np.float32).eps / 2


@cache
def _weight_kernels(cp):
    dot = cp.ReductionKernel(
        "float64 x, float64 y", "float64 out", "x*y", "a+b", "out=a", "0", "imcom_node_dot"
    )
    add = cp.ElementwiseKernel(
        "float64 w, float64 a", "float64 result", "result += a*w", "imcom_add_node_weights"
    )
    return dot, add


def _select_weights(cp, weights, targets, c, kappac, leakage_limit, noise_limit, select):
    """Send only the small weight dot-product tables to the stock selector."""
    n_nodes, n_out = len(weights), targets.shape[1]
    dot, add = _weight_kernels(cp)
    table = cp.empty((n_nodes + n_nodes**2, n_out), dtype=cp.float64)
    d = table[:n_nodes]
    noise = table[n_nodes:].reshape(n_nodes, n_nodes, n_out)
    for p, w in enumerate(weights):
        dot(w, targets, axis=0, out=d[p])
        for q in range(p + 1):
            dot(w, weights[q], axis=0, out=noise[p, q])
            if p != q:
                noise[q, p] = noise[p, q]

    host = table.get()
    d = host[:n_nodes].T
    noise = host[n_nodes:].reshape(n_nodes, n_nodes, n_out).transpose(2, 0, 1)
    coefficients, uc, sigma, selected = select_reduced_nodes(
        d, noise, c, kappac, leakage_limit, noise_limit, select
    )
    coefficients = cp.asarray(coefficients.T.copy())
    combined = weights[0]
    cp.multiply(combined, coefficients[0], out=combined)
    for w, a in zip(weights[1:], coefficients[1:], strict=True):
        add(w, a, combined)
    return (
        combined.T.astype(cp.float32, order="C", copy=False),
        cp.asarray(uc, dtype=cp.float32),
        cp.asarray(sigma, dtype=cp.float32),
        cp.asarray(selected, dtype=cp.float32),
    )


def select_reduced_nodes(d, noise, c, kappac, leakage_limit, noise_limit, select):
    """Apply the same stock small system to either explicit or adjoint data."""
    n_out, n_nodes = d.shape
    e = np.empty_like(noise)
    # Match CholKernel._call_multi_kappa, including its unshifted node
    # penalties in this formula when a Cholesky factor needed repair.
    penalties = kappac * c
    for p, penalty in enumerate(penalties):
        for q in range(p + 1):
            e[:, q, p] = e[:, p, q] = d[:, q] - penalty * noise[:, p, q]
    selected, sigma, uc = (np.empty(n_out) for _ in range(3))
    coefficients = np.empty((n_out, n_nodes))
    select(
        noise.ravel(),
        d.ravel() / c,
        e.ravel() / c,
        kappac,
        leakage_limit,
        noise_limit,
        selected,
        sigma,
        uc,
        coefficients.ravel(),
    )

    return coefficients, uc, sigma, selected * c


def _smallest_eigenvalue(cp, overlap, diagonal, original, shifts, penalty):
    """Return the minimum and the shifted FP32 factor used to find it."""
    from cupyx import errstate
    from cupyx.scipy.linalg import solve_triangular
    from cupyx.scipy.sparse.linalg import LinearOperator, eigsh, lobpcg

    n = len(overlap)
    anchor = None
    if n > 20 and len(shifts):
        candidate = overlap.astype(cp.float32)
        factor, failed = None, penalty
        for high in shifts:
            # A closer positive shift separates the low eigenvalues much
            # better when an intermediate configured node also failed.
            trial = (failed * (high / failed) ** 0.25, high) if failed > penalty else (high,)
            for shift in trial:
                candidate[diagonal, diagonal] = original + shift
                try:
                    with errstate(linalg="raise"):
                        factor = cp.asfortranarray(cp.linalg.cholesky(candidate))
                    break
                except cp.linalg.LinAlgError:
                    failed = shift
            if factor is not None:
                break
        del candidate
        if factor is not None:
            anchor = float(shift), factor

            def inverse(x):
                y = solve_triangular(factor, x.astype(cp.float32), lower=True, check_finite=False)
                return solve_triangular(
                    factor, y, lower=True, trans="T", check_finite=False, overwrite_b=True
                ).astype(x.dtype, copy=False)

            def shifted(x):
                return overlap @ x + shift * x

            preconditioner = LinearOperator(overlap.shape, inverse, matmat=inverse, dtype=overlap.dtype)
            operator = LinearOperator(overlap.shape, shifted, matmat=shifted, dtype=overlap.dtype)
            scale = float(cp.max(cp.abs(original)))
            rounding = 64 * np.finfo(np.float64).eps * scale
            shift_accuracy = max(rounding, _OUTPUT_UNIT_ROUNDOFF * penalty)
            tolerance = max(rounding, np.sqrt(shift_accuracy * penalty) / 4)
            try:
                # Find approximate low modes with the cheap FP32 inverse,
                # then improve them on the original FP64 overlap.
                scaled_inverse = LinearOperator(
                    overlap.shape, lambda x: np.float32(shift) * inverse(x), dtype=cp.dtype(cp.float32)
                )
                start = cp.asarray(np.random.default_rng(71).standard_normal(n, dtype=np.float32))
                inverse_ritz, modes = eigsh(
                    scaled_inverse,
                    k=2,
                    which="LA",
                    ncv=24,
                    maxiter=64,
                    tol=np.sqrt(_OUTPUT_UNIT_ROUNDOFF),
                    v0=start,
                )
                # Only two Ritz pairs enter the final test. Use the gap of
                # the inverse Ritz estimates to budget their polishing, but
                # verify against the original FP64 operator below.
                theta = inverse_ritz.get().astype(np.float64)
                if np.all(theta > 0):
                    estimated_gap = shift * (1 / theta[0] - 1 / theta[1])
                    if estimated_gap > 0:
                        tolerance = max(
                            rounding, min(estimated_gap / 8, np.sqrt(shift_accuracy * estimated_gap) / 2)
                        )
                start = modes.astype(cp.float64)
                values, vectors = lobpcg(
                    operator, start, M=preconditioner, tol=tolerance, maxiter=32, largest=False
                )
                # Recheck the low Ritz pairs against the original FP64
                # operator. Fall back for unresolved or nearly tied modes.
                v = vectors[:, :2]
                error = cp.linalg.norm(shifted(v) - v * values[:2], axis=0).get()
                low, next_value = values[:2].get()
                gap = next_value - low
                uncertainty = error.sum()
                if uncertainty < gap / 2 and error[0] ** 2 / (gap - uncertainty) <= shift_accuracy:
                    return float(low - shift), True, anchor
            except cp.linalg.LinAlgError:
                pass
    return _dense_minimum(cp, overlap), False, anchor


def _dense_minimum(cp, overlap):
    from cupyx import errstate

    with errstate(linalg="raise"):
        return float(cp.linalg.eigvalsh(overlap, UPLO="U")[0])


def solve_single_node(solver, overlap, targets, penalty, **options):
    """Use the original overlap for the stock repair on a failed factorization."""
    try:
        return solver.solve(overlap, targets, penalty, **options)
    except solver.cp.linalg.LinAlgError:
        if isinstance(overlap, EncodedOverlap):
            overlap = overlap.materialize()
        repair = abs(_dense_minimum(solver.cp, overlap)) + 1e-16
        weights, info = solver.solve(overlap, targets, penalty + repair)
        return weights, replace(info, diagonal_repair=repair)


def solve_regularization_nodes(solver, overlap, targets, *, c, kappac, leakage_limit, noise_limit, select):
    """Solve each shifted system, then apply the stock reduced-basis selector.

    Failed factorizations use the stock diagonal repair, based on the
    minimum eigenvalue of the original Gram matrix. Subsequent nodes reuse
    the eigenvalue, not a diagonal that has already been repaired.
    """
    cp = solver.cp
    diagonal = cp.arange(len(overlap))
    original = overlap[diagonal, diagonal]
    weights, status = [], []
    minimum_eigenvalue = None
    minimum_is_iterative = False
    anchor = None
    penalties = kappac * c
    targets = cp.asfortranarray(targets, dtype=cp.float64)
    norm2 = cp.sum(targets * targets, axis=0)

    def solve(penalty, *, stop_on_failed_factor=False):
        nonlocal anchor
        factor = None
        if anchor is not None and penalty == anchor[0]:
            _, factor = anchor
            anchor = None
        try:
            return solver.solve(
                overlap,
                targets,
                penalty,
                overwrite_overlap=True,
                target_norm2=norm2,
                stop_on_failed_factor=stop_on_failed_factor,
                fp32_factor=factor,
            )
        finally:
            overlap[diagonal, diagonal] = original

    for node, penalty in enumerate(penalties):
        penalty = float(penalty)
        near_zero = -_OUTPUT_UNIT_ROUNDOFF * penalty
        w = None
        if minimum_eigenvalue is None or minimum_eigenvalue + penalty >= near_zero:
            try:
                w, info = solve(penalty, stop_on_failed_factor=node == 0)
            except cp.linalg.LinAlgError:
                if minimum_eigenvalue is None:
                    minimum_eigenvalue, minimum_is_iterative, anchor = _smallest_eigenvalue(
                        cp, overlap, diagonal, original, penalties[node + 1 :], penalty
                    )
                    if anchor is not None and anchor[0] not in penalties[node + 1 :]:
                        # A between-node factor is useful only to the search.
                        anchor = None
                if minimum_eigenvalue + penalty >= near_zero and node == 0:
                    # A marginal FP32 failure does not imply stock FP64 fails.
                    try:
                        w, info = solve(penalty)
                    except cp.linalg.LinAlgError:
                        if minimum_is_iterative:
                            minimum_eigenvalue = _dense_minimum(cp, overlap)
                            minimum_is_iterative = False
        if w is None:
            repair = abs(minimum_eigenvalue) + 1e-16
            try:
                w, info = solve(penalty + repair)
            except cp.linalg.LinAlgError:
                if not minimum_is_iterative:
                    raise
                minimum_eigenvalue, minimum_is_iterative = _dense_minimum(cp, overlap), False
                repair = abs(minimum_eigenvalue) + 1e-16
                w, info = solve(penalty + repair)
            info = replace(info, diagonal_repair=repair, iterative_repair=minimum_is_iterative)
        weights.append(w)
        status.append(info)
    return _select_weights(cp, weights, targets, c, kappac, leakage_limit, noise_limit, select), tuple(status)
