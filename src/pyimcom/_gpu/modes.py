"""Certified refinement in a full separable basis for Gaussian Imcom targets."""

import math
from contextlib import suppress
from functools import cache

import numpy as np

from .encoded_overlap import EncodedOverlap
from .mode_cuda import (
    ModeTransform,
    PackedResidual,
    factor_panel_mirror,
    inverse_panel_inputs,
    refinement_kernels,
    stationary_products,
)
from .refinement import (
    _EARLY_MANTISSA_BITS,
    TUNED_CUBLAS_VERSION,
    ImcomWeightSolver,
    RefinementInfo,
    _cublas_library,
)

# The fixed-correction coadd is accepted by output checks, not a residual
# certificate. Leave the residual-checked schedule at higher precision.
_STATIONARY_MANTISSA_BITS = (31, 39, 55)


class _GaussianModes:
    """A separable basis on the full grid, optionally scaled by the blending taper."""

    def __init__(self, cp, width, sigma, axis_scale=None):
        self.cp = cp
        self.width = width
        sample = np.arange(-12 * sigma, width - 1 + 12 * sigma, 0.35)
        gaussian = np.exp(-0.5 * ((sample[:, None] - np.arange(width)) / sigma) ** 2)
        if axis_scale is not None:
            axis_scale = np.asarray(axis_scale, dtype=np.float64)
            if (
                axis_scale.shape != (width,)
                or not np.all(np.isfinite(axis_scale) & (axis_scale > 0))
                or not np.array_equal(axis_scale, axis_scale[::-1])
            ):
                raise ValueError("target axis scales must be positive, finite and symmetric")
            gaussian *= axis_scale
        # The continuous Gaussian overlap is symmetric under grid reflection.
        # Fit separate orthonormal even and odd axes so every reflected pair
        # can share its products without dropping any target mode.
        half = width // 2
        if half:
            left, right = gaussian[:, :half], gaussian[:, -half:][:, ::-1]
            scale = 2.0**-0.5
            even_input = (left + right) * scale
            if width % 2:
                even_input = np.column_stack((even_input, gaussian[:, half]))
            _, even_strength, even = np.linalg.svd(even_input, full_matrices=False)
            _, odd_strength, odd = np.linalg.svd((left - right) * scale, full_matrices=False)
            neven = width - half
            q = np.zeros((width, width))
            q[:half, :neven], q[:half, neven:] = scale * even.T[:half], scale * odd.T
            q[-half:, :neven] = q[:half, :neven][::-1]
            q[-half:, neven:] = -q[:half, neven:][::-1]
            if width % 2:
                q[half, :neven] = even.T[half]
            strength = np.r_[even_strength, odd_strength]
        else:
            q, strength = np.ones((1, 1)), np.ones(1)
        strengths = np.outer(strength, strength).ravel()
        order = np.argsort(-strengths)
        self.full_precision_modes = width**2
        if axis_scale is not None:
            # Only the faint tail of the fixed-correction initial solve uses TF32.
            significant = np.count_nonzero(strengths >= strengths.max() * 2.0**-31)
            self.full_precision_modes = min(width**2, (significant + 31) // 32 * 32)
        # For each axis the forward matrix is Q.T D and its inverse is D^-1 Q.
        self.analysis = cp.asarray(q.T if axis_scale is None else q.T * axis_scale)
        self.synthesis = self.analysis.T if axis_scale is None else cp.asarray(q / axis_scale[:, None])
        self.order = cp.asarray(order)
        self.restore = cp.asarray(np.argsort(order))
        self.transform = (
            ModeTransform(cp, self.analysis.T, self.restore, synthesis=self.synthesis)
            if 16 <= width <= 192
            else None
        )

    def _transform(self, columns, q):
        n, w = columns.shape[0], self.width
        tile = q @ columns.T.reshape(w, w * n)
        tile = self.cp.ascontiguousarray(tile.reshape(w, w, n).transpose(1, 0, 2))
        return (q @ tile.reshape(w, w * n)).reshape(w * w, n)

    def forward(self, columns):
        if self.transform is not None:
            return self.transform(self.cp.asfortranarray(columns), inverse=False)
        return self._transform(columns, self.analysis)[self.order].T

    def inverse(self, coefficients):
        if self.transform is not None:
            return self.transform(self.cp.asfortranarray(coefficients), inverse=True)
        return self._transform(coefficients.T[self.restore].T, self.synthesis).T


@cache
def _panel_sweeps():
    """Submit both triangular sweeps to the current cuBLAS stream."""
    import ctypes

    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib = _cublas_library()
    gemm, trmm = lib.cublasSgemm_v2, lib.cublasStrmm_v2
    gemm.argtypes = (
        pointer,
        integer,
        integer,
        integer,
        integer,
        integer,
        pointer,
        pointer,
        integer,
        pointer,
        integer,
        pointer,
        pointer,
        integer,
    )
    trmm.argtypes = (
        pointer,
        integer,
        integer,
        integer,
        integer,
        integer,
        integer,
        pointer,
        pointer,
        integer,
        pointer,
        integer,
        pointer,
        integer,
    )
    gemm.restype = trmm.restype = integer

    def sweep(handle, factor, inverse, rhs, work, n, columns, tile, one, minus):
        # Matrices use cuBLAS column-major indexing. Each pointer offset is
        # in bytes, and both orientations of the Cholesky factor are available.
        for start in range(0, n, tile):
            width = min(tile, n - start)
            diagonal = inverse + 4 * (start // tile) * tile * tile
            target, result = rhs + 4 * start, work + 4 * start
            if start:
                status = gemm(
                    handle, 0, 0, width, columns, start, minus, factor + 4 * start, n, work, n, one, target, n
                )
                if status:
                    return status
            status = trmm(handle, 0, 0, 0, 0, width, columns, one, diagonal, tile, target, n, result, n)
            if status:
                return status
        for start in range(((n - 1) // tile) * tile, -1, -tile):
            width = min(tile, n - start)
            end = start + width
            diagonal = inverse + 4 * (start // tile) * tile * tile
            target, result = work + 4 * start, rhs + 4 * start
            if end < n:
                status = gemm(
                    handle,
                    0,
                    0,
                    width,
                    columns,
                    n - end,
                    minus,
                    factor + 4 * (end * n + start),
                    n,
                    rhs + 4 * end,
                    n,
                    one,
                    target,
                    n,
                )
                if status:
                    return status
            status = trmm(handle, 0, 0, 1, 0, width, columns, one, diagonal, tile, target, n, result, n)
            if status:
                return status
        return 0

    # PyImcom supplies Numba. Release the GIL for the whole submission loop
    # so other lanes can prepare their stamps while cuBLAS accepts these calls.
    try:
        from numba import njit
    except ImportError:
        return sweep
    return njit(nogil=True)(sweep)


class _InversePanels:
    """Reuse diagonal-block inverses in the FP32 triangular preconditioner."""

    def __init__(self, solver, factor, tile, *, inverse=None):
        cp, blas = solver.cp, solver.blas
        self.cp, self.blas = cp, blas
        self.factor = factor
        n = len(factor)
        self.tile = tile = min(tile, n)
        self.one = solver._one32.ctypes.data
        self.neg32 = np.array(-1.0, dtype=np.float32)
        self.sweep = _panel_sweeps()
        self.handle = cp.cuda.device.get_cublas_handle()
        blas.setStream(self.handle, cp.cuda.get_current_stream().ptr)
        self.work = None
        if inverse is not None:
            self.inverse = inverse
            return
        count = (n + tile - 1) // tile
        diagonal = cp.empty((count, tile, tile), dtype=cp.float32)
        self.inverse = cp.empty_like(diagonal)
        ptrs = cp.empty((2, count), dtype=np.uintp)
        inverse_panel_inputs(cp)(
            ((tile + 31) // 32, (tile + 7) // 8, count),
            (32, 8),
            (factor, diagonal, self.inverse, ptrs, np.int32(n), np.int32(tile), np.int32(count)),
        )
        blas.strsmBatched(
            self.handle,
            0,
            0,
            0,
            0,
            tile,
            tile,
            self.one,
            ptrs.data.ptr,
            tile,
            ptrs.data.ptr + ptrs.strides[0],
            tile,
            count,
        )

    def initial(self, rhs, full_precision):
        if full_precision >= rhs.shape[1]:
            return self.apply(rhs)
        self.work = self.cp.empty_like(rhs, order="F")
        previous = self.blas.getMathMode(self.handle)
        try:
            self.blas.setMathMode(self.handle, 3)  # CUBLAS_TF32_TENSOR_OP_MATH
            self.apply(rhs[:, full_precision:])
        finally:
            self.blas.setMathMode(self.handle, previous)
        self.apply(rhs[:, :full_precision])
        return rhs

    def apply(self, rhs):
        n, m = rhs.shape
        if self.work is None or self.work.shape[1] < m:
            self.work = self.cp.empty_like(rhs, order="F")
        status = self.sweep(
            self.handle,
            self.factor.data.ptr,
            self.inverse.data.ptr,
            rhs.data.ptr,
            self.work.data.ptr,
            n,
            m,
            self.tile,
            self.one,
            self.neg32.ctypes.data,
        )
        if status:
            raise self.blas.CUBLASError(status)
        return rhs


def _block_cholesky(solver, f, *, inverse=None):
    """Factor the matrix and optionally retain each inverse diagonal block."""
    from cupy_backends.cuda.libs import cusolver

    cp, blas = solver.cp, solver.blas
    n = len(f)
    tile = min(n, 384) if inverse is None else inverse.shape[1]
    stream = cp.cuda.get_current_stream().ptr
    h = cp.cuda.device.get_cusolver_handle()
    g = cp.cuda.device.get_cublas_handle()
    cusolver.setStream(h, stream)
    blas.setStream(g, stream)
    # Factor the lower triangle in cuBLAS's column-major view.
    a = f.data.ptr
    size = cusolver.spotrf_bufferSize(h, 0, tile, a, n)
    tail = n % tile
    last_size = cusolver.spotrf_bufferSize(h, 0, tail, a + 4 * (n - tail) * (n + 1), n) if tail else size
    workspace = cp.empty(max(size, last_size), dtype=cp.float32)
    status = cp.empty((n + tile - 1) // tile, dtype=cp.int32)
    neg = np.array(-1.0, dtype=np.float32)
    one = solver._one32.ctypes.data
    mirror = factor_panel_mirror(cp)
    if inverse is not None:
        identity = cp.eye(tile, dtype=cp.float32)
        subpanel = min(128, tile)
        product = cp.empty((subpanel, n), dtype=cp.float32)
        zero = np.array(0.0, dtype=np.float32)
    for k, i in enumerate(range(0, n, tile)):
        width = min(tile, n - i)
        diag = a + 4 * (i * n + i)
        if i:
            off = a + 4 * i * n
            blas.sgemm(g, 0, 0, n - i, width, i, neg.ctypes.data, a + 4 * i, n, off, n, one, diag, n)
        needed = size if width == tile else last_size
        cusolver.spotrf(h, 0, width, diag, n, workspace.data.ptr, needed, status.data.ptr + 4 * k)
        height = n - i - width
        below = diag + 4 * width
        if inverse is not None:
            inverse[k] = identity
            block = inverse.data.ptr + 4 * k * tile * tile
            blas.strsm(g, 0, 0, 0, 0, width, width, one, diag, n, block, tile)
            # Solve L21 @ L11.T = A21 in short triangular subpanels.
            # A diagonal subblock of inv(L11) is the inverse of the
            # corresponding diagonal subblock of L11.
            if height:
                for j in range(0, width, subpanel):
                    cols = min(subpanel, width - j)
                    rhs = below + 4 * j * n
                    if j:
                        blas.sgemm(
                            g, 0, 1, height, cols, j, neg.ctypes.data, below, n, diag + 4 * j, n, one, rhs, n
                        )
                    blas.sgemm(
                        g,
                        0,
                        1,
                        height,
                        cols,
                        cols,
                        one,
                        rhs,
                        n,
                        block + 4 * j * (tile + 1),
                        tile,
                        zero.ctypes.data,
                        product.data.ptr,
                        n,
                    )
                    f[i + j : i + j + cols, i + width :] = product[:cols, :height]
        elif height:
            blas.strsm(g, 1, 0, 1, 0, height, width, one, diag, n, below, n)
        mirror(
            ((width + 31) // 32, (n - i + 31) // 32), (32, 8), (f, np.int32(n), np.int32(i), np.int32(width))
        )
    return cp.max(cp.abs(status))


_PANEL_TOLERANCE = 8 * np.finfo(np.float64).eps


class PanelImcomWeightSolver(ImcomWeightSolver):
    """Use the same full residual test with reusable triangular panels."""

    def __init__(self, *, tolerance=_PANEL_TOLERANCE, max_corrections=8, max_krylov_steps=0):
        # A reduced-basis threshold can magnify a small shift in the node
        # statistics into a different discrete kappa. Use a uniform FP64
        # residual target rather than a tuned correction budget per node.
        super().__init__(
            tolerance=tolerance, max_corrections=max_corrections, max_krylov_steps=max_krylov_steps
        )

    def _make_preconditioner(self, matrix):
        cp = self.cp
        n = len(matrix)
        tile = min(n, 512)
        factor = matrix.astype(cp.float32)
        inverse = cp.empty(((n + tile - 1) // tile, tile, tile), dtype=cp.float32)
        if int(_block_cholesky(self, factor, inverse=inverse)):
            raise cp.linalg.LinAlgError("FP32 panel factorization failed")
        return _InversePanels(self, factor, tile, inverse=inverse).apply

    def _reuse_preconditioner(self, factor):
        # The eigenvalue search uses a lower-triangular Fortran-order
        # factor. Storing both triangles avoids a transposed panel sweep.
        cp = self.cp
        n = len(factor)
        factor_panel_mirror(cp)(
            ((n + 31) // 32, (n + 31) // 32), (32, 8), (factor, np.int32(n), np.int32(0), np.int32(n))
        )
        return _InversePanels(self, factor.T, 512).apply


class GaussianImcomWeightSolver(ImcomWeightSolver):
    """Try shorter corrections in target modes, then check every original RHS.

    All modes receive the initial solve and the complete inverse transform.
    The Gaussian basis only schedules corrections. It does not truncate the
    target PSF, input geometry, or system. On failure, use the ordinary
    refinement path on the original matrices.
    """

    def __init__(
        self,
        width,
        sigma,
        correction_widths,
        *,
        exactly_symmetric=False,
        stationary_diagnostics=False,
        axis_scale=None,
        **kwargs,
    ):
        if (
            width < 1
            or not math.isfinite(sigma)
            or sigma <= 0
            or not 1 <= len(correction_widths) <= len(_EARLY_MANTISSA_BITS)
            or any(not 0 < m <= width**2 for m in correction_widths)
            or any(a < b for a, b in zip(correction_widths, correction_widths[1:], strict=False))
        ):
            raise ValueError("invalid Gaussian mode basis or correction sizes")
        super().__init__(**kwargs)
        self.basis = _GaussianModes(self.cp, width, sigma, axis_scale)
        self.correction_widths = tuple(correction_widths)
        self.stationary_diagnostics = stationary_diagnostics
        self._integer_dots = int(self.cp.cuda.Device().compute_capability) >= 80
        # An exactly symmetric dense overlap is also its column-major view.
        self.transpose = 0 if exactly_symmetric else 1
        self._factor_stats, self._result_stats = refinement_kernels(self.cp)
        self.weight_diagnostics = None
        version = self.blas.getVersion(self.cp.cuda.device.get_cublas_handle())
        self._check_bits = 63 if version == TUNED_CUBLAS_VERSION and exactly_symmetric else 0

    def _cholesky(self, f, *, inverse=None):
        return _block_cholesky(self, f, inverse=inverse)

    def _mode_solve(self, matrix, targets, *, enforce_tolerance=True, fp32_output=False, targets_ready=None):
        cp, blas = self.cp, self.blas
        n, nrhs = targets.shape
        stream = cp.cuda.get_current_stream().ptr
        stationary = self.stationary_diagnostics and not enforce_tolerance
        packed = None
        encoded = isinstance(matrix, EncodedOverlap)
        if stationary and self._integer_dots and PackedResidual.supports(n):
            with suppress(cp.cuda.memory.OutOfMemoryError):
                packed = PackedResidual(cp, blas, matrix, self.correction_widths[0])
        if encoded and packed is None:
            return None, math.inf, False
        if stationary:
            factor = matrix.astype(cp.float32) if packed is None else packed.factor
        else:
            factor = cp.empty((n, n), dtype=cp.float32)
            row_stats = cp.empty((n, 2), dtype=cp.float64)
            self._factor_stats((n,), (256,), (matrix, np.int32(n), factor, row_stats))
            matrix_norms = cp.max(row_stats, axis=0)
        tile = min(n, 512 if stationary else 768)
        inverse = cp.empty(((n + tile - 1) // tile, tile, tile), dtype=cp.float32) if stationary else None
        info = self._cholesky(factor, inverse=inverse)
        if encoded:
            info = cp.maximum(info, matrix.overflow[0])
        if stationary:
            if not hasattr(self, "_factor_host"):
                self._factor_host = np.ndarray((), dtype=np.int32, buffer=cp.cuda.alloc_pinned_memory(4))
                self._factor_ready = cp.cuda.Event(block=True, disable_timing=True)
            info.get(out=self._factor_host, blocking=False)
            self._factor_ready.record()
        panels = _InversePanels(self, factor, tile, inverse=inverse)

        early, check = self._early_handle, self._residual_handle
        blas.setStream(early, stream)
        blas.setStream(check, stream)
        if targets_ready is not None:
            cp.cuda.get_current_stream().wait_event(targets_ready)
        transform = self.basis.transform
        split = packed is not None and transform is not None and len(self.correction_widths) == 2
        updates = []
        if split:
            # Every column enters the initial solve. Only the corrected columns
            # also need a separate FP64 copy of their original right-hand sides.
            modes, initial = transform(
                targets, inverse=False, round_forward=True, correction_columns=self.correction_widths[0]
            )
            weights = panels.initial(initial, max(self.correction_widths[0], self.basis.full_precision_modes))
        else:
            modes = self.basis.forward(targets)
            weights = panels.apply(modes.astype(cp.float32, order="F")).astype(cp.float64, order="F")
        minus, one = self._minus64.ctypes.data, self._one64.ctypes.data
        precisions = _STATIONARY_MANTISSA_BITS if stationary else _EARLY_MANTISSA_BITS
        for step, (m, bits) in enumerate(zip(self.correction_widths, precisions, strict=False)):
            if packed is not None:
                # A mode refined again can use one fewer product diagonal
                # on its first pass. Modes refined only once keep five.
                prefix = self.correction_widths[1] if step == 0 and len(self.correction_widths) > 1 else 0
                try:
                    residual = packed(
                        modes[:, :m],
                        weights[:, :m],
                        5 if step == 0 else 6,
                        prefix,
                        correction=updates[0] if updates else None,
                        last_product_columns=128 if split and step == 1 else None,
                    )
                except blas.CUBLASError as exc:
                    if exc.status != 15:  # CUBLAS_STATUS_NOT_SUPPORTED
                        raise
                    self._integer_dots = False
                    packed = None
                    if encoded:
                        return None, math.inf, False
                    if split:
                        weights = weights.astype(cp.float64, order="F")
                        for update in updates:
                            weights[:, : update.shape[1]] += update
                        split = False
            if packed is None:
                if self._set_early_bits(early, bits) != 0:
                    return None, math.inf, False
                residual = modes[:, :m].copy(order="F")
                blas.dgemm(
                    early,
                    self.transpose,
                    0,
                    n,
                    m,
                    n,
                    minus,
                    matrix.data.ptr,
                    n,
                    weights.data.ptr,
                    n,
                    one,
                    residual.data.ptr,
                    n,
                )
            update = panels.apply(residual.astype(cp.float32, order="F", copy=False))
            if split:
                updates.append(update)
            else:
                weights[:, :m] += update

        weights = (
            transform(weights, inverse=True, corrections=updates) if split else self.basis.inverse(weights)
        )
        if stationary:
            # PyImcom's stationary expression omits -w.T @ (b - A @ w)/C.
            # Use only for the externally validated fixed-correction experiment.
            weights, noise, cross = stationary_products(cp, weights, targets, fp32_output=fp32_output)
            self.weight_diagnostics = noise, cross
            # The factor status precedes the solves and output transfers on
            # this stream. Checking it need not synchronize those operations.
            self._factor_ready.synchronize()
            return (None, math.inf, False) if int(self._factor_host) else (weights, None, False)
        residual = cp.empty_like(targets, order="F")
        norms = cp.empty(nrhs, dtype=cp.float64)
        noise, cross = cp.empty_like(norms), cp.empty_like(norms)

        def verify(handle, quantization=0.0, gamma=0.0):
            residual[...] = targets
            blas.dgemm(
                handle,
                self.transpose,
                0,
                n,
                nrhs,
                n,
                minus,
                matrix.data.ptr,
                n,
                weights.data.ptr,
                n,
                one,
                residual.data.ptr,
                n,
            )
            self._result_stats(
                (nrhs,),
                (256,),
                (
                    residual,
                    targets,
                    weights,
                    matrix_norms,
                    info,
                    norms,
                    noise,
                    cross,
                    np.int32(n),
                    np.float64(quantization),
                    np.float64(gamma),
                    np.int32(not enforce_tolerance),
                ),
            )
            return float(cp.max(norms))

        # Bound fixed-point truncation (including omitted slice products) and
        # roundoff before accepting the residual. An inconclusive bound invokes
        # the original automatic-precision FP64 product, not a looser test.
        p = self._check_bits
        if p and self._set_early_bits(early, p) == 0:
            slices = (p + 8) // 8
            u = 2.0**-53
            steps = slices * (slices + 1) // 2 + 8
            gamma = steps * u / (1 - steps * u)
            quantization = 4 * (slices + 2) * 2.0**-p * n * math.sqrt(n)
            upper = 1.001 * verify(early, quantization, gamma)
            if math.isfinite(upper) and (not enforce_tolerance or upper <= self.tolerance):
                self.weight_diagnostics = noise, cross
                return weights, upper, True
        error = verify(check)
        self.weight_diagnostics = noise, cross
        return weights, error, False

    def solve(
        self,
        overlap,
        targets,
        penalty,
        *,
        overwrite_overlap=False,
        enforce_tolerance=True,
        fp32_output=False,
        targets_ready=None,
    ):
        """Solve with the usual residual gate unless the caller validates the maps.

        With a fixed correction budget the residual is still measured, and
        its contribution is included in the leakage diagnostic unless the
        externally checked stationary expression is explicitly requested.
        That path can also return FP32 weights for host application while
        still computing its diagnostics from the unrounded FP64 weights.
        """
        from cupy_backends.cuda.libs import cusolver

        cp = self.cp
        self.weight_diagnostics = None
        if targets_ready is not None and (
            not isinstance(targets, cp.ndarray)
            or targets.dtype != cp.float64
            or not targets.flags.f_contiguous
        ):
            cp.cuda.get_current_stream().wait_event(targets_ready)
            targets_ready = None
        if isinstance(overlap, EncodedOverlap):
            if (
                not enforce_tolerance
                and self.stationary_diagnostics
                and self._early_handle is not None
                and self.max_corrections >= len(self.correction_widths)
                and targets.shape == (len(overlap), self.basis.width**2)
            ):
                try:
                    weights, error, bounded = self._mode_solve(
                        overlap,
                        cp.asfortranarray(targets, dtype=cp.float64),
                        enforce_tolerance=False,
                        fp32_output=fp32_output,
                        targets_ready=targets_ready,
                    )
                    if weights is not None:
                        return weights, RefinementInfo(
                            len(self.correction_widths), error, False, True, bounded
                        )
                except (self.blas.CUBLASError, cusolver.CUSOLVERError):
                    pass
            # A packing range or backend failure never substitutes a different
            # matrix. Replay the untouched FP64 overlaps and use the usual path.
            overlap = overlap.materialize()
            overwrite_overlap = True
            self.weight_diagnostics = None
        if (
            self._early_handle is None
            or self.max_corrections < len(self.correction_widths)
            or overlap.ndim != 2
            or overlap.shape[0] != overlap.shape[1]
            or targets.shape != (len(overlap), self.basis.width**2)
            or len(overlap) == 0
            or not math.isfinite(penalty)
            or penalty <= 0
        ):
            if targets_ready is not None:
                cp.cuda.get_current_stream().wait_event(targets_ready)
            return super().solve(overlap, targets, penalty)
        overwrite = (
            overwrite_overlap
            and isinstance(overlap, cp.ndarray)
            and overlap.dtype == cp.float64
            and overlap.flags.c_contiguous
        )
        matrix = overlap if overwrite else cp.array(overlap, dtype=cp.float64, order="C", copy=True)
        diagonal = cp.arange(len(matrix))
        original_diagonal = matrix[diagonal, diagonal] if overwrite else None
        matrix[diagonal, diagonal] += penalty
        try:
            weights, error, bounded = self._mode_solve(
                matrix,
                cp.asfortranarray(targets, dtype=cp.float64),
                enforce_tolerance=enforce_tolerance,
                fp32_output=fp32_output,
                targets_ready=targets_ready,
            )
            accepted = (
                not enforce_tolerance
                if error is None
                else math.isfinite(error) and (not enforce_tolerance or error <= self.tolerance)
            )
            if weights is not None and accepted:
                return weights, RefinementInfo(len(self.correction_widths), error, False, True, bounded)
        except (self.blas.CUBLASError, cusolver.CUSOLVERError):
            pass
        if overwrite:
            matrix[diagonal, diagonal] = original_diagonal
        self.weight_diagnostics = None
        if targets_ready is not None:
            cp.cuda.get_current_stream().wait_event(targets_ready)
        return super().solve(overlap, targets, penalty)
