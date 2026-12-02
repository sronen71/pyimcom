"""Adjoint application of the adaptive PyImcom coadd on a stable branch."""

from dataclasses import dataclass
from functools import cache

import numpy as np

from .regularization import select_reduced_nodes


class AdjointUnavailable(Exception):
    """The approximate reduced tables are not suitable for the fast path."""


@dataclass(frozen=True)
class AdjointProducts:
    values: object  # Per-exposure weight sums followed by coadded input layers.
    leakage: object
    noise: object
    penalty: object
    refined_nodes: tuple[int, ...]


@cache
def stationarity_kernel(cp):
    """Accumulate the variational energy and residual moments in one pass."""
    return cp.RawKernel(
        r"""
extern "C" __global__ void imcom_stationary_recurrence(double *w,const double *b,double *r0,
    const float *step,const float *aproduct,double *statistics,int n,float shift) {
    const int j=blockIdx.x,t=threadIdx.x;
    const long start=(long)j*n;
    double s[5]={};
    for(int i=t;i<n;i+=blockDim.x) {
        const long k=start+i;
        const double d=step[k],r=r0[k];
        const double r1=r-(double)__fadd_rn(aproduct[k],__fmul_rn(shift,step[k]));
        s[0]+=w[k]*(b[k]+r)+d*(r+r1);
        s[1]+=r*r;
        s[2]+=r1*r1;
        s[3]+=r*d;
        s[4]+=r1*d;
        w[k]+=d;
        r0[k]=r1;
    }
    __shared__ double partial[5][8];
    #pragma unroll
    for(int z=0;z<5;z++) {
        for (int off=16;off;off>>=1) s[z]+=__shfl_down_sync(0xffffffff,s[z],off);
        if((t&31)==0) partial[z][t>>5]=s[z];
    }
    __syncthreads();
    if(t<32) {
        #pragma unroll
        for(int z=0;z<5;z++){
            double v=t<8 ? partial[z][t] : 0.;
            for(int off=16;off;off>>=1) v+=__shfl_down_sync(0xffffffff,v,off);
            if(t==0) statistics[(long)j*5+z]=v;
        }
    }
}
""",
        "imcom_stationary_recurrence",
    )


@cache
def joint_rhs_kernel(cp):
    return cp.ElementwiseKernel(
        "raw float64 b, raw float64 w, raw float64 shifts, int64 block",
        "float64 rhs",
        "rhs = fma(-shifts[i/block],w[i],b[i%block]);",
        "imcom_joint_shift_rhs",
    )


def divided_covariance(d, variance, penalties):
    """Build the inter-node inner products using the resolvent identity."""
    n = len(penalties)
    covariance = np.empty((len(d), n, n), dtype=d.dtype)
    for i, penalty in enumerate(penalties):
        covariance[:, i, i] = variance[:, i]
        for j in range(i):
            covariance[:, i, j] = covariance[:, j, i] = (d[:, j] - d[:, i]) / (penalty - penalties[j])
    return covariance


def solve_adjoint_products(
    solver, overlap, targets, applied, n_masses, *, c, kappac, leakage_limit, noise_limit, select
):
    """Use adjoints for the image layers when the reduced solution is stable.

    The shifts, mask-selected overlap, and stock reduced-basis selector are
    unchanged. Broad FP32 solves estimate stationary energies and variances.
    The narrow adjoint solves refine their application to the actual data.
    This is a final-image-validated fast path, not a full residual certificate.
    """
    cp, blas = solver.cp, solver.blas
    handle = solver._early_handle
    stream = cp.cuda.get_current_stream().ptr
    if handle is None or solver._residual_handle is None:
        raise AdjointUnavailable("requires fixed-point emulation")
    if overlap.dtype != cp.float64 or not overlap.flags.c_contiguous:
        raise AdjointUnavailable("requires the symmetric row-major overlap")
    if np.any(np.diff(kappac) <= 1e-3 * kappac[:-1]):
        raise AdjointUnavailable("indistinguishable regularization shifts")
    blas.setStream(handle, stream)
    blas.setStream(solver._residual_handle, stream)
    single = cp.cuda.device.get_cublas_handle()
    one32 = solver._one32.ctypes.data
    zero32 = np.array(0.0, dtype=np.float32)
    one, minus = solver._one64.ctypes.data, solver._minus64.ctypes.data
    data = cp.asarray(applied, order="F", dtype=cp.float64)
    data32 = data.astype(cp.float32, order="F")
    targets = cp.asfortranarray(targets, dtype=cp.float64)
    n, m = targets.shape
    target_rhs32 = targets.astype(cp.float32, order="F")
    penalties = kappac * c
    idx = cp.arange(n)
    diagonal = overlap[idx, idx]
    base = overlap.astype(cp.float32)

    def residual(x, b, math_handle):
        r = b.copy(order="F")
        # The CUDA overlap assembly uses canonical (min, max) pixel pairs.
        blas.dgemm(
            math_handle, 0, 0, n, b.shape[1], n, minus, overlap.data.ptr, n, x.data.ptr, n, one, r.data.ptr, n
        )
        return r

    factors = []
    try:
        # One wide buffer holds the initial weights for all regularization
        # shifts. Form their first residuals with a single product by A.
        joint_weights = cp.empty((n, m * len(penalties)), dtype=cp.float64, order="F")
        for i, penalty in enumerate(penalties):
            overlap[idx, idx] = diagonal + penalty
            pre = solver._make_preconditioner(overlap)
            factors.append(pre)
            joint_weights[:, i * m : (i + 1) * m] = pre(target_rhs32.copy(order="F"))
        joint_residuals = cp.empty_like(joint_weights, order="F")
        joint_rhs_kernel(cp)(
            targets.ravel(order="F"),
            joint_weights.ravel(order="F"),
            cp.asarray(penalties),
            np.int64(targets.size),
            joint_residuals.ravel(order="F"),
        )
        overlap[idx, idx] = diagonal
        if solver._set_early_bits(handle, 39):
            raise AdjointUnavailable("fixed-point mantissa control unavailable")
        blas.dgemm(
            handle,
            0,
            0,
            n,
            joint_weights.shape[1],
            n,
            minus,
            overlap.data.ptr,
            n,
            joint_weights.data.ptr,
            n,
            one,
            joint_residuals.data.ptr,
            n,
        )
        del target_rhs32

        # Use each stationary energy and residual update to build the small
        # covariance tables without a Gram product of all the wide weights.
        energy_terms, variance_terms, projected_products, projected_updates, contraction_rates = (
            [],
            [],
            [],
            [],
            [],
        )
        for i, (penalty, pre) in enumerate(zip(penalties, factors, strict=True)):
            w = joint_weights[:, i * m : (i + 1) * m]
            r = joint_residuals[:, i * m : (i + 1) * m]
            update = pre(r.astype(cp.float32, order="F"))
            product = cp.empty_like(update, order="F")
            blas.setStream(single, stream)
            blas.sgemm(
                single,
                0,
                0,
                n,
                m,
                n,
                one32,
                base.data.ptr,
                n,
                update.data.ptr,
                n,
                zero32.ctypes.data,
                product.data.ptr,
                n,
            )
            stats = cp.empty((m, 5), dtype=cp.float64)
            stationarity_kernel(cp)(
                (m,), (256,), (w, targets, r, update, product, stats, np.int32(n), np.float32(penalty))
            )
            energy_terms.append(stats[:, 0])
            rho = cp.sqrt(stats[:, 2].sum() / cp.maximum(1e-60, stats[:, 1].sum()))
            contraction_rates.append(rho)
            if i == 0:
                tail = pre(r.astype(cp.float32, order="F"))
            else:
                # Estimate the remaining correction along the observed update.
                theta = stats[:, 4] / cp.where(stats[:, 3] > 0, stats[:, 3], 1.0)
                theta = cp.clip(theta, -0.25, 0.25)
                tail = cp.asfortranarray(update * (theta / (1.0 - theta)).astype(cp.float32))
            variance_terms.append(cp.sum(w * w, axis=0) + 2 * cp.sum(w * tail, axis=0))
            change = tail.T.astype(cp.float64) @ data
            projected_products.append(w.T @ data + change)
            projected_updates.append(change)
        del joint_weights, joint_residuals, base, w, r, update, product, tail

        (energy, variance) = (a.T for a in cp.stack((cp.stack(energy_terms), cp.stack(variance_terms))).get())
        covariance = divided_covariance(energy, variance, penalties)
        if not np.all(np.isfinite(covariance)) or np.any(covariance < 0.0) or np.any(variance <= 0.0):
            raise AdjointUnavailable("invalid estimated covariance")
        coeff, leakage, noise, selected = select_reduced_nodes(
            energy, covariance, c, kappac, leakage_limit, noise_limit, select
        )
        # A weakly contributing node can use extrapolated statistics. A
        # genuinely mixed solution uses the explicit, residual-checked nodes.
        if (
            not np.isfinite(coeff).all()
            or not np.isfinite(noise).all()
            or np.any(noise < 0.0)
            or np.any(np.abs(coeff[:, 0] - 1.0) > 0.01)
            or np.any(np.abs(coeff[:, 1:]) > 0.01)
        ):
            raise AdjointUnavailable("regularization nodes are strongly mixed")
        coeff = cp.asarray(coeff.T)

        def image_part(x, a):
            return x[:, n_masses:] * a[:, None]

        total = sum(image_part(x, a) for x, a in zip(projected_products, coeff, strict=True))
        norms = cp.maximum(cp.linalg.norm(total, axis=0), 1e-20)
        changes = (
            cp.stack(
                [
                    cp.linalg.norm(image_part(x, a), axis=0)
                    for x, a in zip(projected_updates, coeff, strict=True)
                ]
            )
            / norms
        )
        contraction = cp.stack(contraction_rates)
        changes *= cp.minimum(1.0, 4 * contraction / cp.maximum(0.1, 1 - contraction))[:, None]
        flags = cp.concatenate((contraction[:, None], changes), axis=1).get()
        if not np.isfinite(flags).all() or np.any(flags[:, 0] >= 1.0):
            raise AdjointUnavailable("insufficient refinement contraction")
        # Only refine nodes whose estimated remaining error can affect the
        # actual image layers. The second solve has few right-hand sides.
        refined = tuple(map(int, np.flatnonzero(np.any(flags[:, 1:] > 3e-7, axis=1))))
        for i in refined:
            overlap[idx, idx] = diagonal + penalties[i]
            pre = factors[i]
            q = pre(data32.copy(order="F")).astype(cp.float64, order="F")
            for bits in (39, 47, 55, 63, None):
                if bits is not None and solver._set_early_bits(handle, bits):
                    raise AdjointUnavailable("fixed-point mantissa control unavailable")
                r = residual(q, data, handle if bits is not None else solver._residual_handle)
                q += pre(r.astype(cp.float32, order="F"))
            projected_products[i] = targets.T @ q

        combined = sum(x * a[:, None] for x, a in zip(projected_products, coeff, strict=True))
        return AdjointProducts(
            combined,
            cp.asarray(leakage, dtype=cp.float32),
            cp.asarray(noise, dtype=cp.float32),
            cp.asarray(selected, dtype=cp.float32),
            refined,
        )
    finally:
        overlap[idx, idx] = diagonal
