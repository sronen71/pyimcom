"""Solve all Imcom target-weight systems with checked FP64 residuals.

The FP32 factor is only a preconditioner. Early corrections can use cheaper
fixed-point products. The original matrix, accumulated solution, and
residual-based stopping test remain in FP64. Without FP64 tensor emulation
or convergence, use direct FP64 Cholesky on the same matrix.
"""

import math
from dataclasses import dataclass
from functools import cache, partial

import numpy as np

# cuBLAS's integer version for the fixed-point path tuned in the benchmarks.
TUNED_CUBLAS_VERSION = 131001


# cublasMath_t value in CUDA 13.0 Update 2 and later. Older CuPy wrappers do
# not expose the constant even when the loaded cuBLAS supports it.
_FP64_EMULATED_FIXEDPOINT_MATH = 8
# Use more integer slices as the residual shrinks. These products propose
# corrections only. A separate dynamic-precision product certifies the result.
_EARLY_MANTISSA_BITS = (39, 47, 55)


@cache
def _cublas_library():
    import ctypes

    from cuda.pathfinder import load_nvidia_dynamic_lib

    return ctypes.CDLL(load_nvidia_dynamic_lib("cublas").abs_path)


def _fixed_point_controls():
    """Access cuBLAS controls not yet exposed by the CuPy backend."""
    import ctypes

    lib = _cublas_library()
    mode = lib.cublasSetFixedPointEmulationMantissaControl
    bits = lib.cublasSetFixedPointEmulationMaxMantissaBitCount
    for func in (mode, bits):
        func.argtypes = (ctypes.c_void_p, ctypes.c_int)
        func.restype = ctypes.c_int
    return mode, bits


@dataclass(frozen=True)
class RefinementInfo:
    corrections: int
    relative_residual: float | None
    used_direct: bool
    used_mode_basis: bool = False
    used_bounded_check: bool = False
    diagonal_repair: float = 0.0
    iterative_repair: bool = False
    krylov_steps: int = 0
    used_adjoint: bool = False


class ImcomWeightSolver:
    """Reusable single-stream solver for a symmetric penalized overlap matrix.

    Each column of ``targets`` is the overlap of one target PSF with the
    native input PSFs. For scalar ``penalty``, solve
    ``(overlap + penalty * I) @ weights = targets`` for every column.
    An optional ``fp32_factor`` is a Fortran-order lower Cholesky factor
    of the same shifted system, used only as a preconditioner.
    Use within a context manager to release the dedicated cuBLAS handle.
    """

    def __init__(self, *, tolerance=2e-13, max_corrections=5, max_krylov_steps=0):
        import cupy as cp
        from cupy_backends.cuda.libs import cublas

        if not math.isfinite(tolerance) or tolerance <= 0 or max_corrections < 0 or max_krylov_steps < 0:
            raise ValueError("invalid refinement controls")
        self.cp = cp
        self.blas = cublas
        self.tolerance = tolerance
        self.max_corrections = max_corrections
        self.max_krylov_steps = max_krylov_steps
        self._one32 = np.array(1.0, dtype=np.float32)
        self._one64 = np.array(1.0, dtype=np.float64)
        self._zero64 = np.array(0.0, dtype=np.float64)
        self._minus64 = np.array(-1.0, dtype=np.float64)
        self._residual_handle = None
        self._early_handle = None
        handle = cublas.create()
        try:
            if cublas.getVersion(handle) >= 130100 and int(cp.cuda.Device().compute_capability) >= 80:
                cublas.setMathMode(handle, _FP64_EMULATED_FIXEDPOINT_MATH)
                self._residual_handle = handle
        except cublas.CUBLASError:
            pass
        if self._residual_handle is None:
            cublas.destroy(handle)
        else:
            early = None
            try:
                mode, self._set_early_bits = _fixed_point_controls()
                early = cublas.create()
                cublas.setMathMode(early, _FP64_EMULATED_FIXEDPOINT_MATH)
                if mode(early, 1) == 0:  # CUDA_EMULATION_MANTISSA_CONTROL_FIXED
                    self._early_handle = early
            except (ImportError, AttributeError, OSError, RuntimeError, cublas.CUBLASError):
                pass
            if early is not None and self._early_handle is None:
                cublas.destroy(early)

    def close(self):
        if self._residual_handle is not None:
            self.cp.cuda.get_current_stream().synchronize()
            if self._early_handle is not None:
                self.blas.destroy(self._early_handle)
                self._early_handle = None
            self.blas.destroy(self._residual_handle)
            self._residual_handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _precondition(self, factor, rhs):
        # Left-side lower-triangular non-unit solve, first L then L.T.
        handle = self.cp.cuda.device.get_cublas_handle()
        self.blas.setStream(handle, self.cp.cuda.get_current_stream().ptr)
        n, m = rhs.shape
        for transpose in (0, 1):
            self.blas.strsm(
                handle, 0, 0, transpose, 0, n, m, self._one32.ctypes.data, factor.data.ptr, n, rhs.data.ptr, n
            )
        return rhs

    def _make_preconditioner(self, matrix):
        from cupyx import errstate

        cp = self.cp
        with errstate(linalg="raise"):
            factor = cp.asfortranarray(cp.linalg.cholesky(matrix.astype(cp.float32)))
        return self._reuse_preconditioner(factor)

    def _reuse_preconditioner(self, factor):
        return partial(self._precondition, factor)

    def _direct(self, matrix, targets):
        from cupyx import errstate
        from cupyx.scipy.linalg import solve_triangular

        with errstate(linalg="raise"):
            factor = self.cp.linalg.cholesky(matrix)
        intermediate = solve_triangular(factor, targets, lower=True, check_finite=False)
        return solve_triangular(
            factor, intermediate, lower=True, trans="T", check_finite=False, overwrite_b=True
        )

    def _krylov_retry(self, matrix, targets, weights, residual, norm2, precondition):
        """Keep the FP32 factor and certify the retry against the original system."""
        cp = self.cp
        n, m = targets.shape
        handle = self._residual_handle
        one, minus, zero = (a.ctypes.data for a in (self._one64, self._minus64, self._zero64))
        product = cp.empty_like(residual, order="F")
        previous = None
        direction = None
        for step in range(1, self.max_krylov_steps + 1):
            z = precondition(residual.astype(cp.float32, order="F")).astype(cp.float64, order="F")
            rz = cp.sum(residual * z, axis=0)
            if previous is None:
                direction = z
            else:
                direction *= rz / cp.where(previous > 0, previous, 1.0)
                direction += z
            self.blas.dgemm(
                handle,
                1,
                0,
                n,
                m,
                n,
                one,
                matrix.data.ptr,
                n,
                direction.data.ptr,
                n,
                zero,
                product.data.ptr,
                n,
            )
            energy = cp.sum(direction * product, axis=0)
            alpha = cp.where(energy > 0, rz / cp.where(energy > 0, energy, 1.0), 0.0)
            weights += alpha * direction
            residual -= alpha * product
            previous = rz
            if step % 2 == 0 or step == self.max_krylov_steps:
                product[...] = targets
                self.blas.dgemm(
                    handle,
                    1,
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
                    product.data.ptr,
                    n,
                )
                error = float(cp.sqrt(cp.max(cp.sum(product * product, axis=0) / norm2)))
                if error <= self.tolerance:
                    return step, error
        return 0, None

    def solve(
        self,
        overlap,
        targets,
        penalty,
        *,
        overwrite_overlap=False,
        target_norm2=None,
        stop_on_failed_factor=False,
        fp32_factor=None,
    ):
        cp = self.cp
        if (
            overlap.ndim != 2
            or overlap.shape[0] != overlap.shape[1]
            or targets.ndim != 2
            or targets.shape[0] != overlap.shape[0]
            or min(targets.shape) == 0
            or not math.isfinite(penalty)
        ):
            raise ValueError("incompatible Imcom overlaps, targets, or penalty")
        overwrite = (
            overwrite_overlap
            and isinstance(overlap, cp.ndarray)
            and overlap.dtype == cp.float64
            and overlap.flags.c_contiguous
        )
        matrix = overlap if overwrite else cp.array(overlap, dtype=cp.float64, order="C", copy=True)
        targets = cp.asfortranarray(targets, dtype=cp.float64)
        n, m = targets.shape
        diagonal = cp.arange(n)
        matrix[diagonal, diagonal] += penalty
        if self._residual_handle is None:
            return self._direct(matrix, targets), RefinementInfo(0, None, True)

        stream = cp.cuda.get_current_stream().ptr
        self.blas.setStream(self._residual_handle, stream)
        if self._early_handle is not None:
            self.blas.setStream(self._early_handle, stream)
        early_steps = min(self.max_corrections, len(_EARLY_MANTISSA_BITS))
        try:
            precondition = (
                self._make_preconditioner(matrix)
                if fp32_factor is None
                else self._reuse_preconditioner(fp32_factor)
            )
            weights = precondition(targets.astype(cp.float32, order="F"))
            weights = weights.astype(cp.float64, order="F")
            residual = cp.empty_like(targets, order="F")
            if target_norm2 is None:
                target_norm2 = cp.sum(targets * targets, axis=0)
            # A zero target should return a zero solution and residual.
            norm2 = cp.where(target_norm2 > 0, target_norm2, 1.0)
            previous_error = math.inf
            for step in range(self.max_corrections + 1):
                handle = self._residual_handle
                if (
                    self._early_handle is not None
                    and step < early_steps
                    and self._set_early_bits(self._early_handle, _EARLY_MANTISSA_BITS[step]) == 0
                ):
                    handle = self._early_handle
                residual[...] = targets
                # cuBLAS is column-major. The original matrix is row-major,
                # therefore op(A)=A.T in this call, and both RHS arrays are F-order.
                self.blas.dgemm(
                    handle,
                    1,
                    0,
                    n,
                    m,
                    n,
                    self._minus64.ctypes.data,
                    matrix.data.ptr,
                    n,
                    weights.data.ptr,
                    n,
                    self._one64.ctypes.data,
                    residual.data.ptr,
                    n,
                )
                if handle == self._residual_handle:
                    error = float(cp.sqrt(cp.max(cp.sum(residual * residual, axis=0) / norm2)))
                    if error <= self.tolerance:
                        return weights, RefinementInfo(step, error, False)
                    if not error < previous_error:
                        break
                    previous_error = error
                if step < self.max_corrections:
                    weights += precondition(residual.astype(cp.float32, order="F"))
            if self.max_krylov_steps:
                # The final ordinary check (or stagnation check) left the
                # verified FP64 residual for the current weights in place.
                extra, error = self._krylov_retry(matrix, targets, weights, residual, norm2, precondition)
                if extra:
                    return weights, RefinementInfo(step, error, False, krylov_steps=extra)
        except cp.linalg.LinAlgError:
            if stop_on_failed_factor:
                raise
        except self.blas.CUBLASError:
            pass
        return self._direct(matrix, targets), RefinementInfo(0, None, True)
