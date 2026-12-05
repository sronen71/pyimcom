"""Stock IMCOM reduced-basis regularization from device-resident node solves."""

from dataclasses import replace
from functools import cache, partial

import numpy as np

from .refinement import solve_triangular_pair

_OUTPUT_UNIT_ROUNDOFF = np.finfo(np.float32).eps / 2


def weak_regularization(nodes):
    """Use FP64 overlaps and application when small shifts amplify rounding."""
    return bool(np.any(np.asarray(nodes) < 1e-5))


def nodes_are_separated(nodes):
    """Check that successive regularization nodes are at least a factor of two apart."""
    nodes = np.asarray(nodes)
    return bool(np.all(nodes[:-1] > 0) and np.all(nodes[1:] >= 2.0 * nodes[:-1]))


@cache
def _weight_kernels(cp):
    dot = cp.ReductionKernel(
        "float64 x, float64 y", "float64 out", "x*y", "a+b", "out=a", "0", "imcom_node_dot"
    )
    add = cp.ElementwiseKernel(
        "float64 w, float64 a", "float64 result", "result += a*w", "imcom_add_node_weights"
    )
    return dot, add


def _select_weights(cp, weights, targets, c, kappac, leakage_limit, noise_limit, select, residual_dots):
    """Send only the small weight dot-product tables to the stock selector."""
    n_nodes, n_out = len(weights), targets.shape[1]
    dot, add = _weight_kernels(cp)
    split = n_nodes + n_nodes**2
    table = cp.empty((split + len(residual_dots), n_out), dtype=cp.float64)
    d = table[:n_nodes]
    noise = table[n_nodes:split].reshape(n_nodes, n_nodes, n_out)
    table[split:] = residual_dots
    for p, w in enumerate(weights):
        dot(w, targets, axis=0, out=d[p])
        for q in range(p + 1):
            dot(w, weights[q], axis=0, out=noise[p, q])
            if p != q:
                noise[q, p] = noise[p, q]

    host = table.get()
    d = host[:n_nodes].T
    noise = host[n_nodes:split].reshape(n_nodes, n_nodes, n_out).transpose(2, 0, 1)
    coefficients, uc, sigma, selected = _select_reduced_nodes(
        d, noise, c, kappac, leakage_limit, noise_limit, select, host[split:]
    )
    coefficients = cp.asarray(coefficients.T.copy())
    combined = weights[0]
    cp.multiply(combined, coefficients[0], out=combined)
    for w, a in zip(weights[1:], coefficients[1:], strict=True):
        add(w, a, combined)
    combined = combined.T.astype(cp.float32, order="C", copy=False)
    products = (cp.asarray(value, dtype=cp.float32) for value in (uc, sigma, selected))
    return combined, *products


def _select_reduced_nodes(d, noise, c, kappac, leakage_limit, noise_limit, select, residual_dots):
    """Apply the stock reduced-basis selector to the weight dot products."""
    n_out, n_nodes = d.shape
    e = np.empty_like(noise)
    # Stock selection uses unrepaired penalties even if a factor needed repair.
    penalties = kappac * c
    for p, penalty in enumerate(penalties):
        for q in range(p + 1):
            correction = residual_dots[p * (p + 1) // 2 + q]
            e[:, q, p] = e[:, p, q] = d[:, q] - penalty * noise[:, p, q] - correction
    selected, sigma, uc = (np.empty(n_out) for _ in range(3))
    coefficients = np.empty((n_out, n_nodes))
    tables = noise.ravel(), d.ravel() / c, e.ravel() / c
    outputs = selected, sigma, uc, coefficients.ravel()
    select(*tables, kappac, leakage_limit, noise_limit, *outputs)
    return coefficients, uc, sigma, selected * c


def _select_orthogonal_weights(
    solver, overlap, weights, targets, shifts, c, leakage_limit, noise_limit, repair, *, fp64_weights
):
    """Solve in an orthonormal basis before forming the nearly dependent Gram."""
    from cupyx import errstate

    cp = solver.cp
    dot, add = _weight_kernels(cp)
    count, m = len(weights), targets.shape[1]
    projected = cp.empty((m, count, count), dtype=cp.float64)
    rhs = cp.empty((m, count, 1), dtype=cp.float64)
    product = cp.empty_like(targets, order="F")
    relative_cutoff = 64 * np.finfo(np.float64).eps
    handle = solver._residual_handle
    for i, direction in enumerate(weights):
        previous = weights[:i]
        cutoff = relative_cutoff * cp.sqrt(dot(direction, direction, axis=0))
        # Reorthogonalize rather than letting the original basis square its condition number.
        for _ in range(2):
            for q in previous:
                add(q, -dot(q, direction, axis=0), direction)
        norm = cp.sqrt(dot(direction, direction, axis=0))
        direction /= cp.where(norm > cutoff, norm, cp.inf)
        if handle is None:
            cp.matmul(overlap, direction, out=product)
        else:
            solver._matrix_product(handle, overlap, direction, product)
        rhs[:, i, 0] = dot(direction, targets, axis=0)
        for j, q in enumerate(weights[: i + 1]):
            value = dot(q, product, axis=0)
            projected[:, i, j] = projected[:, j, i] = value

    with errstate(linalg="raise"):
        spectrum, modes = cp.linalg.eigh(projected)
    rhs = (modes.swapaxes(-1, -2) @ rhs)[..., 0]

    def evaluate(shift):
        # Use one consistent repaired operator across all the trial shifts.
        scale = spectrum + (shift + repair)[..., None]
        coeff = rhs / cp.where((rhs == 0) & (scale == 0), cp.inf, scale)
        noise = cp.sum(coeff**2, axis=1)
        return coeff, noise, 1 - (cp.sum(rhs * coeff, axis=1) + shift * noise) / c

    index = cp.full(m, count - 2, dtype=cp.int32)
    for i in range(count - 2, 0, -1):
        _, noise, leakage = evaluate(shifts[i])
        index -= (index == i) & (leakage > leakage_limit) & (noise < noise_limit)
    low, high = shifts[index], shifts[index + 1]

    def midpoint():
        return cp.where(low > 0, cp.sqrt(low * high), (low + high) / 2)

    for _ in range(12):
        mid = midpoint()
        coeff, noise, leakage = evaluate(mid)
        smaller = (leakage > leakage_limit) & (noise < noise_limit)
        low, high = cp.where(smaller, low, mid), cp.where(smaller, mid, high)

    coeff = (modes @ coeff[..., None])[..., 0].T
    combined = weights[0]
    combined *= coeff[0]
    for w, a in zip(weights[1:], coeff[1:], strict=True):
        add(w, a, combined)
    dtype = cp.float64 if fp64_weights else cp.float32
    weights = combined.T.astype(dtype, order="C", copy=False)
    return weights, leakage.astype(cp.float32), noise.astype(cp.float32), midpoint().astype(cp.float32)


def _smallest_eigenvalue(cp, overlap, diagonal, original, shifts, penalty):
    """Return the minimum and the shifted FP32 factor used to find it."""
    from cupyx import errstate
    from cupyx.scipy.sparse.linalg import LinearOperator, eigsh, lobpcg

    n = len(overlap)
    anchor = None
    if n > 20 and len(shifts):
        candidate = overlap.astype(cp.float32)
        factor, failed = None, penalty
        for high in shifts:
            # A closer positive shift better separates the low eigenvalues.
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
                return solve_triangular_pair(factor, x.astype(cp.float32)).astype(x.dtype, copy=False)

            def shifted(x):
                return overlap @ x + shift * x

            preconditioner = LinearOperator(overlap.shape, inverse, matmat=inverse, dtype=overlap.dtype)
            operator = LinearOperator(overlap.shape, shifted, matmat=shifted, dtype=overlap.dtype)
            scale = float(cp.max(cp.abs(original)))
            rounding = 64 * np.finfo(np.float64).eps * scale
            shift_accuracy = max(rounding, _OUTPUT_UNIT_ROUNDOFF * penalty)
            tolerance = max(rounding, np.sqrt(shift_accuracy * penalty) / 4)
            try:
                # Find modes with the cheap FP32 inverse before FP64 polishing.
                dtype = cp.dtype(cp.float32)
                scaled = LinearOperator(overlap.shape, lambda x: np.float32(shift) * inverse(x), dtype=dtype)
                start = cp.asarray(np.random.default_rng(71).standard_normal(n, dtype=np.float32))
                tol32 = np.sqrt(_OUTPUT_UNIT_ROUNDOFF)
                inverse_ritz, modes = eigsh(scaled, k=2, which="LA", ncv=24, maxiter=64, tol=tol32, v0=start)
                # Budget polishing from the gap between the two Ritz estimates.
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
                # Check the two low modes against the original FP64 operator.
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
        repair = abs(_dense_minimum(solver.cp, overlap)) + 1e-16
        weights, info = solver.solve(overlap, targets, penalty + repair)
        return weights, replace(info, diagonal_repair=repair)


def single_node_products(solver, result, targets, penalty, c, *, fp64_weights=False):
    """Use the same leakage and noise definitions for either overlap assembly."""
    cp = solver.cp
    w, info = result
    if info.used_mode_basis:
        noise, dot = solver.weight_diagnostics
    else:
        noise, dot = cp.sum(w * w, axis=0), cp.sum(w * targets, axis=0)
    leakage = 1 - (dot + penalty * noise) / c
    weights = w.T.astype(cp.float64 if fp64_weights else cp.float32, order="C", copy=False)
    return (
        weights,
        leakage.astype(cp.float32),
        noise.astype(cp.float32),
        cp.full(targets.shape[1], penalty, dtype=cp.float32),
    )


def solve_regularization_nodes(solver, overlap, targets, *, c, kappac, leakage_limit, noise_limit, select):
    """Solve the nodes and combine them on a stable basis when needed."""
    cp = solver.cp
    diagonal = cp.arange(len(overlap))
    original = overlap[diagonal, diagonal]
    weights, status = [], []
    minimum_eigenvalue = anchor = None
    minimum_is_iterative = False
    penalties = kappac * c
    fp64 = weak_regularization(kappac)
    orthogonal = fp64 or not nodes_are_separated(kappac)
    targets = cp.asfortranarray(targets, dtype=cp.float64)
    norm2 = cp.sum(targets * targets, axis=0)
    residual_dots = None
    if not orthogonal:
        count = len(kappac)
        residual_dots = cp.zeros((count * (count + 1) // 2, targets.shape[1]), dtype=cp.float64)
        dot, _ = _weight_kernels(cp)

    def accept_residual(weight, residual):
        # Undo the error from treating an approximate shifted solve as exact.
        p = len(weights)
        for q, direction in enumerate((*weights, weight)):
            dot(direction, residual, axis=0, out=residual_dots[p * (p + 1) // 2 + q])

    run = partial(
        solver.solve,
        overlap,
        targets,
        overwrite_overlap=True,
        target_norm2=norm2,
        accept_residual=None if orthogonal else accept_residual,
    )

    def solve(penalty, *, stop_on_failed_factor=False):
        nonlocal anchor
        factor = None
        if anchor is not None and penalty == anchor[0]:
            _, factor = anchor
            anchor = None
        try:
            return run(penalty, stop_on_failed_factor=stop_on_failed_factor, fp32_factor=factor)
        finally:
            overlap[diagonal, diagonal] = original

    def use_dense_minimum():
        nonlocal minimum_eigenvalue, minimum_is_iterative
        minimum_eigenvalue, minimum_is_iterative = _dense_minimum(cp, overlap), False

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
                            use_dense_minimum()
        if w is None:
            repair = abs(minimum_eigenvalue) + 1e-16
            try:
                w, info = solve(penalty + repair)
            except cp.linalg.LinAlgError:
                if not minimum_is_iterative:
                    raise
                use_dense_minimum()
                repair = abs(minimum_eigenvalue) + 1e-16
                w, info = solve(penalty + repair)
            info = replace(info, diagonal_repair=repair, iterative_repair=minimum_is_iterative)
        weights.append(w)
        status.append(info)
    if orthogonal:
        shifts = cp.asarray(penalties)
        repaired = max(status, key=lambda info: info.diagonal_repair)
        repair = repaired.diagonal_repair
        if repair:
            # The trial operator and every candidate must use the same diagonal.
            for node, info in enumerate(status):
                if info.diagonal_repair != repair:
                    weights[node], info = solve(float(penalties[node]) + repair)
                    status[node] = replace(
                        info, diagonal_repair=repair, iterative_repair=repaired.iterative_repair
                    )
        products = _select_orthogonal_weights(
            solver,
            overlap,
            weights,
            targets,
            shifts,
            c,
            leakage_limit,
            noise_limit,
            repair,
            fp64_weights=fp64,
        )
    else:
        products = _select_weights(
            cp, weights, targets, c, kappac, leakage_limit, noise_limit, select, residual_dots
        )
    return products, tuple(status)
