"""FP64 panel Cholesky using the same CUDA double-precision math as refinement."""

import numpy as np

FP64_PANEL = 768


def panel_factorization(cp, blas, factor, tile):
    """Prepare cuSOLVER's two panel sizes, shared by the FP32 and FP64 factors."""
    from cupy_backends.cuda.libs import cusolver

    n, p, a = len(factor), factor.itemsize, factor.data.ptr
    stream = cp.cuda.get_current_stream().ptr
    chol = cp.cuda.device.get_cusolver_handle()
    triangular = cp.cuda.device.get_cublas_handle()
    cusolver.setStream(chol, stream)
    blas.setStream(triangular, stream)
    name = "spotrf" if p == 4 else "dpotrf"
    potrf, buffer = getattr(cusolver, name), getattr(cusolver, name + "_bufferSize")
    tail = n % tile
    size = buffer(chol, 0, tile, a, n)
    final_size = buffer(chol, 0, tail, a + p * (n - tail) * (n + 1), n) if tail else size
    workspace = cp.empty(max(size, final_size), dtype=factor.dtype)
    panels = [(j, min(n - j, tile), a + p * j * (n + 1)) for j in range(0, n, tile)]
    status = cp.empty(len(panels), dtype=cp.int32)

    def decompose(k, width, panel):
        size_needed = size if width == tile else final_size
        potrf(chol, 0, width, panel, n, workspace.data.ptr, size_needed, status.data.ptr + 4 * k)

    return triangular, panels, decompose, status


def blocked_cholesky_solve(solver, matrix, targets, *, diagonal_scale, targets_ready=None):
    """Keep the narrow triangular work in FP64 and use fast GEMMs for panel updates."""
    cp, blas = solver.cp, solver.blas
    n, m = targets.shape
    tile, p = min(n, FP64_PANEL), matrix.itemsize
    # Preserve the original overlap for native Cholesky or diagonal repair.
    factor = cp.array(matrix, order="F", copy=True)
    a = factor.data.ptr
    triangular, panels, decompose, status = panel_factorization(cp, blas, factor, tile)
    stream, update = cp.cuda.get_current_stream(), solver._residual_handle
    blas.setStream(update, stream.ptr)
    one, minus, zero = (x.ctypes.data for x in (solver._one64, solver._minus64, solver._zero64))

    for k, (j, t, panel) in enumerate(panels):
        if j:
            # Update only this block column using the previously factored columns.
            previous = a + p * j
            blas.dgemm(update, 0, 1, n - j, t, j, minus, previous, n, previous, n, one, panel, n)
        decompose(k, t, panel)
        height = n - j - t
        if height:
            blas.dtrsm(triangular, 1, 0, 1, 0, height, t, one, panel, n, panel + p * t, n)

    # A successful factor can still have tiny Schur pivots. Screen out
    # pivots that could amplify n terms of FP64 roundoff at the Gram scale
    # past FP32 weight precision. This is a guard, not a condition bound.
    pivot_floor = np.sqrt(n * diagonal_scale * (np.finfo(np.float64).eps / np.finfo(np.float32).eps))
    pivot = cp.min(factor.diagonal())
    if bool(cp.any(status != 0) | ~(cp.isfinite(pivot) & (pivot > pivot_floor))):
        raise cp.linalg.LinAlgError("FP64 panel factorization failed or has small pivots")

    inverses = cp.empty((len(panels), tile, tile), dtype=cp.float64)
    identity = cp.eye(tile, dtype=cp.float64)
    for k, (_, t, panel) in enumerate(panels):
        inverses[k] = identity
        blas.dtrsm(triangular, 0, 0, 0, 0, t, t, one, panel, n, inverses[k].data.ptr, tile)

    if targets_ready is not None:
        stream.wait_event(targets_ready)
    weights = targets.copy(order="F")
    work = cp.empty((tile, m), dtype=cp.float64, order="F")
    b, scratch = weights.data.ptr, work.data.ptr
    # Reuse the small triangular inverses in the forward and backward solves.
    indices = range(len(panels))
    for transpose, order in ((0, indices), (1, reversed(indices))):
        for k in order:
            j, t, panel = panels[k]
            row = b + p * j
            inv = inverses[k].data.ptr
            blas.dgemm(update, transpose, 0, t, m, t, one, inv, tile, row, n, zero, scratch, tile)
            weights[j : j + t] = work[:t]
            if transpose and j:
                blas.dgemm(update, 1, 0, j, m, t, minus, a + p * j, n, row, n, one, b, n)
            elif not transpose and (height := n - j - t):
                blas.dgemm(update, 0, 0, height, m, t, minus, panel + p * t, n, row, n, one, row + p * t, n)
    return weights
