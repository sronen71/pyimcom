"""CUDA kernels for the Gaussian Imcom weight solver."""

from functools import cache

import numpy as np

from .encoded_overlap import EncodedOverlap
from .fixed_point_cuda import BALANCED_RADIX256

_REFLECTION_TRANSFORM = r"""
extern "C" __global__ void mode_reflection(const double* input,const double* matrix,
        const int* rank,double* out,int n,int inv,int swap,int reorder,
        const float* base,const float* first,const float* second,int m0,int m1,int keep,float* rounded) {
    constexpr int W = SIDE;
    constexpr int H = W/2, E = W-H;
    const int tx=threadIdx.x, ty=threadIdx.y, d=blockIdx.x*32+tx, s=blockIdx.y;
    const int first_output=blockIdx.z*blockDim.y*OUTPUTS_PER_WARP+ty;
    extern __shared__ double v[];
    if(!inv) {
        for(int p=ty;p<E;p+=blockDim.y){
            const double a=d<n ? input[((long)p*W+s)*n+d] : 0.;
            const double b=d<n && p<H ? input[((long)(W-1-p)*W+s)*n+d] : 0.;
            v[p*32+tx]=a+b;
            v[(p+E)*32+tx]=a-b;
        }
        __syncthreads();
        if(d>=n) return;
        #pragma unroll
        for(int j=0;j<OUTPUTS_PER_WARP;++j) {
            const int k=first_output+j*blockDim.y;
            if(k>=W) continue;
            double x=0.;
            const double* q=matrix+k*E;
            const double* t=v+(k<E?0:E*32)+tx;
            #pragma unroll
            for(int p=0;p<E;++p) x=fma(q[p],t[p*32],x);
            int pos=swap?s*W+k:k*W+s;
            if(reorder) pos=rank[pos];
            const long i=(long)pos*n+d;
            if(pos<keep) out[i]=x;
            if(rounded) rounded[i]=(float)x;
        }
    } else {
        for(int p=ty;p<W;p+=blockDim.y){
            int pos=p*W+s;
            if(reorder) pos=rank[pos];
            double z=0.;
            if(d<n) {
                const long i=(long)pos*n+d;
                if(base) {
                    z=(double)base[i];
                    if(pos<m0) z+=(double)first[i];
                    if(pos<m1) z+=(double)second[i];
                } else {
                    z=input[i];
                }
            }
            v[p*32+tx]=z;
        }
        __syncthreads();
        if(d>=n) return;
        #pragma unroll
        for(int j=0;j<OUTPUTS_PER_WARP;++j) {
            const int k=first_output+j*blockDim.y;
            if(k>=E) continue;
            double e=0.,o=0.;
            const double* q=matrix+k*W;
            const double* t=v+tx;
            #pragma unroll
            for(int p=0;p<E;++p) e=fma(q[p],t[p*32],e);
            if(k<H) {
                #pragma unroll
                for(int p=E;p<W;++p) o=fma(q[p],t[p*32],o);
            }
            const int pos=swap?s*W+k:k*W+s;
            out[(long)pos*n+d]=e+o;
            if(k<H) {
                const int kr=W-1-k;
                const int flip=swap?s*W+kr:kr*W+s;
                out[(long)flip*n+d]=e-o;
            }
        }
    }
}
"""


class ModeTransform:
    """Apply two separable symmetric/antisymmetric transforms in FP64."""

    def __init__(self, cp, q, restore, *, synthesis=None):
        self.cp, self.width = cp, len(q)
        half = (self.width + 1) // 2
        self.rank = restore.astype(cp.int32)
        self.linear_forward = cp.ascontiguousarray(q[:half, :].T)
        self.linear_inverse = cp.ascontiguousarray((q if synthesis is None else synthesis)[:half])
        # Reuse each shared input tile for up to forty outputs before fetching it again.
        self.outputs_per_warp = 5
        code = (
            f"#define SIDE {self.width}\n#define OUTPUTS_PER_WARP {self.outputs_per_warp}\n"
            + _REFLECTION_TRANSFORM
        )
        self.apply_axis = cp.RawKernel(code, "mode_reflection")

    def __call__(self, cols, *, inverse, corrections=(), round_forward=False, correction_columns=None):
        cp, w = self.cp, self.width
        cols = cp.asfortranarray(cols)
        n = cols.shape[0]
        keep = w * w if correction_columns is None else correction_columns
        if correction_columns is not None and (inverse or not round_forward or not 0 < keep <= w * w):
            raise ValueError("a shortened FP64 output requires a full rounded forward transform")
        temp, out = cp.empty((w * w, n), dtype=cp.float64), cp.empty((keep, n), dtype=cp.float64)
        rounded = cp.empty((w * w, n), dtype=cp.float32) if round_forward else None
        e = (w + 1) // 2
        parallel = e if inverse else w
        group = 8 * self.outputs_per_warp
        dims = ((n + 31) // 32, w, (parallel + group - 1) // group)
        matrix = self.linear_inverse if inverse else self.linear_forward
        shared = 2 * e * 32 * 8
        fargs = (matrix, self.rank)
        inv, nn = np.int32(inverse), np.int32(n)
        z, o = np.int32(0), np.int32(1)
        null = np.uintp(0)
        base, parts = cols, (null, null, null, z, z)
        if corrections:
            first, second = corrections
            base = null
            parts = (cols, first, second, np.int32(first.shape[1]), np.int32(second.shape[1]))
        # Assemble the initial coefficients and their two FP32 updates in
        # FP64 as they enter the inverse transform, in correction order.
        self.apply_axis(
            dims,
            (32, 8),
            (base, *fargs, temp, nn, inv, o, np.int32(inverse), *parts, np.int32(w * w), null),
            shared_mem=shared,
        )
        self.apply_axis(
            dims,
            (32, 8),
            (
                temp,
                *fargs,
                out,
                nn,
                inv,
                z,
                np.int32(not inverse),
                null,
                null,
                null,
                z,
                z,
                np.int32(keep),
                null if rounded is None else rounded,
            ),
            shared_mem=shared,
        )
        return out.T if rounded is None else (out.T, rounded.T)


_REDUCE = r"""
__device__ double block_sum(double x, double* work) {
    int l=threadIdx.x&31, w=threadIdx.x>>5;
    for (int off=16; off; off>>=1) x+=__shfl_down_sync(0xffffffff,x,off);
    if (l==0) work[w]=x;
    __syncthreads();
    if (w==0) {
        x=l<(blockDim.x>>5)?work[l]:0.;
        for (int off=16; off; off>>=1) x+=__shfl_down_sync(0xffffffff,x,off);
    }
    return x;
}
__device__ double block_max(double x, double* work) {
    int l=threadIdx.x&31, w=threadIdx.x>>5;
    for (int off=16; off; off>>=1) x=fmax(x,__shfl_down_sync(0xffffffff,x,off));
    if (l==0) work[w]=x;
    __syncthreads();
    if (w==0) {
        x=l<(blockDim.x>>5)?work[l]:0.;
        for (int off=16; off; off>>=1) x=fmax(x,__shfl_down_sync(0xffffffff,x,off));
    }
    return x;
}
"""


def refinement_kernels(cp):
    """Reuse matrix reads for the norm bound, variance, and target overlap."""
    factor = cp.RawKernel(
        _REDUCE
        + r"""
extern "C" __global__ void factor_and_stats(const double* a, int n, float* f, double* stats) {
    const long off=(long)blockIdx.x*n;
    double sum=0.,mx=0.;
    for (int k=threadIdx.x;k<n;k+=blockDim.x) {
        const double v=a[off+k];
        f[off+k]=(float)v;
        const double x=fabs(v);
        sum+=x;
        mx=fmax(mx,x);
    }
    __shared__ double z0[32],z1[32];
    sum=block_sum(sum,z0);
    mx=block_max(mx,z1);
    if (threadIdx.x==0) {
        stats[2*blockIdx.x]=sum;
        stats[2*blockIdx.x+1]=mx;
    }
}
""",
        "factor_and_stats",
    )
    results = cp.RawKernel(
        _REDUCE
        + r"""
extern "C" __global__ void result_stats(const double* r, const double* b, const double* w,
    const double* matrix, const int* info, double* norms, double* noise, double* cross,
    int n, double q, double g, int full_leakage) {
    const int j=blockIdx.x;
    const long off=(long)j*n;
    double er=0.,bn=0.,wn=0.,mx=0.,cb=0.;
    for (int k=threadIdx.x;k<n;k+=blockDim.x) {
        const double a=w[off+k],d=b[off+k],e=r[off+k];
        er+=e*e;
        bn+=d*d;
        wn+=a*a;
        // r=b-Aw, so the exact leakage for nonstationary weights contains -w'r.
        cb+=a*(full_leakage ? d+e : d);
        mx=fmax(mx,fabs(a));
    }
    __shared__ double z0[32],z1[32],z2[32],z3[32],z4[32];
    er=block_sum(er,z0);
    bn=block_sum(bn,z1);
    wn=block_sum(wn,z2);
    cb=block_sum(cb,z3);
    mx=block_max(mx,z4);
    if (threadIdx.x==0) {
        noise[j]=wn;
        cross[j]=cb;
        const double bound=q!=0. ? ((1.+g)*q*matrix[1]*mx+g*matrix[0]*sqrt(wn)) : 0.;
        const double value=(sqrt(er)+bound)/sqrt(bn)+g;
        norms[j]=(info[0]==0 && bn>0.) ? value : __longlong_as_double(0x7ff0000000000000LL);
    }
}
""",
        "result_stats",
    )
    return factor, results


@cache
def inverse_panel_inputs(cp):
    """Pack mirrored Cholesky blocks and initialize the batched triangular solve."""
    return cp.RawKernel(
        r"""
extern "C" __global__ void imcom_panel_inputs(const float* factor,float* lower,float* inverse,
        unsigned long long* pointers,int n,int side,int count) {
    int row=blockIdx.x*32+threadIdx.x, col=blockIdx.y*8+threadIdx.y, block=blockIdx.z;
    if(row>=side || col>=side) return;
    const long start=(long)block*side*side, j=start+(long)col*side+row;
    const int r=block*side+row, c=block*side+col;
    const float identity=float(row==col);
    inverse[j]=identity;
    lower[j]=(row>=col && r<n && c<n) ? factor[(long)c*n+r] : identity;
    if(row==0 && col==0) {
        pointers[block]=reinterpret_cast<unsigned long long>(lower+start);
        pointers[count+block]=reinterpret_cast<unsigned long long>(inverse+start);
    }
}
""",
        "imcom_panel_inputs",
    )


@cache
def factor_panel_mirror(cp):
    """Copy each completed column-major lower-factor panel into the other triangle."""
    return cp.RawKernel(
        r"""
extern "C" __global__ void imcom_mirror_panel(float* f,int n,int col,int w) {
    if(blockIdx.y<blockIdx.x) return;
    const int tx=threadIdx.x, ty=threadIdx.y;
    const int p=col+blockIdx.y*32, q=col+blockIdx.x*32;
    __shared__ float tile[32][33];
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=q+ty+k, j=p+tx;
        if(j<n && i<col+w && i<j) tile[ty+k][tx]=f[(long)i*n+j];
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=p+ty+k, j=q+tx;
        if(i<n && j<col+w && i>j) f[(long)i*n+j]=tile[tx][ty+k];
    }
}
""",
        "imcom_mirror_panel",
    )


_INT_LEVELS = 6
_INT_ONE = np.array(1, dtype=np.int32)
_INT_ZERO = np.array(0, dtype=np.int32)


@cache
def _integer_kernels(cp):
    # Store leading digits first for A and last for the weights. A GEMM
    # with increasing K then computes one radix-256 product diagonal.
    pack = cp.RawModule(
        code=BALANCED_RADIX256
        + r"""
template<class T>
__device__ __forceinline__ void pack_digits(const T* a, signed char* digits,
        int* exponents, int n, int pitch, int rows, float* factor, const float* correction) {
    constexpr int L = 6;
    const int row=blockIdx.x, t=threadIdx.x;
    const T* src=row<rows ? a+(long)row*n : a;
    const float* update=row<rows && correction ? correction+(long)row*n : nullptr;
    double maximum=0.;
    if(row<rows) {
        for(int i=t;i<n;i+=blockDim.x) {
            const double v=update ? (double)src[i]+(double)update[i] : (double)src[i];
            maximum=fmax(maximum,isfinite(v) ? fabs(v) : __longlong_as_double(0x7ff0000000000000LL));
        }
    }
    #pragma unroll
    for(int d=16;d;d>>=1) maximum=fmax(maximum,__shfl_down_sync(0xffffffff,maximum,d));
    __shared__ double peaks[8], scale;
    __shared__ int shift;
    if(t%32==0) peaks[t/32]=maximum;
    __syncthreads();
    if(t==0) {
        for(int i=0;i<8;i++) maximum=fmax(maximum,peaks[i]);
        int e=0;
        if(isfinite(maximum)) {
            // Leave room for the carry in balanced signed digits.
            if(frexp(maximum,&e)>=127./128.) ++e;
            shift=8*L-1-e;
            scale=shift>=-1022 && shift<=1023
                ? __longlong_as_double((long long)(1023+shift)<<52) : 0.;
        } else {
            e=2048;
            shift=0;
            scale=0.;
        }
        exponents[row]=e;
    }
    __syncthreads();
    const bool valid=exponents[row]!=2048;
    signed char* dst=digits+(long)row*pitch*L;
    for(int i=t;i<pitch;i+=blockDim.x) {
        const double v=row<rows && i<n
            ? (update ? (double)src[i]+(double)update[i] : (double)src[i]) : 0.;
        if(factor && row<rows && i<n) factor[(long)row*n+i]=(float)v;
        const long long q=valid ? __double2ll_rn(scale!=0. ? v*scale : scalbn(v,shift)) : 0;
        if(factor) store_balanced_digits<true>(dst+i,q,pitch);
        else store_balanced_digits<false>(dst+i,q,pitch);
    }
}
extern "C" __global__ void imcom_pack_digits(const double* a, signed char* digits,
        int* exponents, int n, int pitch, int rows, float* factor) {
    pack_digits(a,digits,exponents,n,pitch,rows,factor,nullptr);
}
extern "C" __global__ void imcom_pack_coefficients(const float* a, signed char* digits,
        int* exponents, int n, int pitch, int rows, const float* correction) {
    pack_digits(a,digits,exponents,n,pitch,rows,nullptr,correction);
}
"""
    )
    combine = cp.RawKernel(
        r"""
extern "C" __global__ void imcom_combine_digits(const int* a,const int* ea,const int* eb,
        const double* b,float* r,int n,int m,int pitch,int columns,int terms,
        int prefix,int prefix_terms,int last_columns) {
    const long index=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long)n*m) return;
    const int j=index/n, i=index-(long)j*n;
    const int x=ea[i], y=eb[j];
    if(x==2048 || y==2048) {
        r[index]=__longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    const int* p=a+(long)j*pitch+i;
    const long stride=(long)pitch*columns;
    double dot=0.;
    const int keep=j<prefix ? prefix_terms : (j<last_columns ? terms : terms-1);
    for(int k=keep-1;k>=0;--k) dot=fma(dot,0x1p-8,(double)p[k*stride]);
    const int exponent=x+y-14;
    r[index]=exponent>=-1022 && exponent<=1023
        ? fma(-dot,__longlong_as_double((long long)(exponent+1023)<<52),b[index])
        : b[index]-scalbn(dot,exponent);
}
""",
        "imcom_combine_digits",
    )
    return pack.get_function("imcom_pack_digits"), pack.get_function("imcom_pack_coefficients"), combine


class PackedResidual:
    """Reuse the signed fixed-point overlap across refinement steps.

    Each row and weight column is scaled by a power of two and split into
    six signed radix-256 digits. Each retained diagonal uses an exact
    signed-int8 dot product with a signed-int32 accumulator. Recombination
    into the residual is in FP64 before rounding to the FP32 solve dtype.
    Rounded digits and omitted lower products
    affect only the two-correction coadd mode, whose maps are checked
    against PyImcom. The residual-certified solve uses its usual FP64 path.
    """

    @staticmethod
    def supports(n):
        pitch = (n + 31) // 32 * 32
        return _INT_LEVELS * pitch * 128**2 < 2**31

    def __init__(self, cp, blas, matrix, max_modes):
        self.cp, self.blas = cp, blas
        self.n = n = len(matrix)
        self.pitch = p = (n + 31) // 32 * 32
        self.handle = cp.cuda.device.get_cublas_handle()
        blas.setStream(self.handle, cp.cuda.get_current_stream().ptr)
        self._pack, self._pack_coeff, self._combine = _integer_kernels(cp)
        columns = (max_modes + 3) // 4 * 4
        self.b = cp.empty((columns, _INT_LEVELS * p), dtype=cp.int8)
        self.eb = cp.empty(columns, dtype=cp.int32)
        self.partials = cp.empty((_INT_LEVELS, columns, p), dtype=cp.int32)
        if isinstance(matrix, EncodedOverlap):
            self.a, self.ea, self.factor = matrix.digits, matrix.exponents, matrix.factor
        else:
            self.a = cp.empty((p, _INT_LEVELS * p), dtype=cp.int8)
            self.ea = cp.empty(p, dtype=cp.int32)
            self.factor = cp.empty((n, n), dtype=cp.float32)
            self._digits(matrix, self.a, self.ea, n, p, self.factor)

    def _digits(self, matrix, dst, exponents, rows, padded_rows, factor):
        self._pack(
            (padded_rows,),
            (256,),
            (matrix, dst, exponents, np.int32(self.n), np.int32(self.pitch), np.int32(rows), factor),
        )

    def __call__(
        self, target, weights, terms, prefix=0, prefix_terms=4, *, correction=None, last_product_columns=None
    ):
        cp, p, n = self.cp, self.pitch, self.n
        m = target.shape[1]
        columns = (m + 3) // 4 * 4
        prefix = min(prefix, m) // 4 * 4 if prefix_terms < terms else 0
        last_columns = (
            columns if last_product_columns is None else min(columns, (last_product_columns + 3) // 4 * 4)
        )
        if weights.dtype == cp.float32:
            self._pack_coeff(
                (columns,),
                (256,),
                (
                    weights,
                    self.b,
                    self.eb,
                    np.int32(n),
                    np.int32(p),
                    np.int32(m),
                    np.uintp(0) if correction is None else correction,
                ),
            )
        else:
            self._digits(weights, self.b, self.eb, m, columns, np.uintp(0))
        a, b, c = self.a.data.ptr, self.b.data.ptr, self.partials.data.ptr
        levels = _INT_LEVELS
        one, zero = _INT_ONE.ctypes.data, _INT_ZERO.ctypes.data
        # CUDA_R_8I / CUDA_R_32I / CUBLAS_COMPUTE_32I.
        for s in range(terms):
            lo = prefix if s >= prefix_terms else 0
            hi = last_columns if s + 1 == terms else columns
            if hi > lo:
                self.blas.gemmEx(
                    self.handle,
                    1,
                    0,
                    p,
                    hi - lo,
                    p * (s + 1),
                    one,
                    a,
                    3,
                    p * levels,
                    b + (lo * levels + levels - 1 - s) * p,
                    3,
                    p * levels,
                    zero,
                    c + 4 * (s * columns + lo) * p,
                    10,
                    p,
                    72,
                    -1,
                )
        residual = cp.empty_like(target, dtype=cp.float32, order="F")
        self._combine(
            ((n * m + 255) // 256,),
            (256,),
            (
                self.partials,
                self.ea,
                self.eb,
                target,
                residual,
                np.int32(n),
                np.int32(m),
                np.int32(p),
                np.int32(columns),
                np.int32(terms),
                np.int32(prefix),
                np.int32(prefix_terms),
                np.int32(last_columns),
            ),
        )
        return residual


@cache
def _output_kernel(cp):
    return cp.RawKernel(
        r"""
extern "C" __global__ void imcom_stationary_maps(const double* w,const double* b,int n,
         float* fp32,double* noise,double* cross) {
    const int column=blockIdx.x, t=threadIdx.x, lane=t&31, warp=t>>5;
    const long start=(long)column*n;
    double x=0.,y=0.;
    for(int i=t;i<n;i+=blockDim.x) {
        const long at=start+i;
        const double a=w[at];
        x=fma(a,a,x);
        y=fma(a,b[at],y);
        if(fp32) fp32[at]=(float)a;
    }
    for(int k=16;k>0;k/=2) {
        x+=__shfl_down_sync(0xffffffff,x,k);
        y+=__shfl_down_sync(0xffffffff,y,k);
    }
    __shared__ double dn[8],dv[8];
    if(lane==0) {dn[warp]=x; dv[warp]=y;}
    __syncthreads();
    if(warp==0) {
        x=lane<8 ? dn[lane] : 0.;
        y=lane<8 ? dv[lane] : 0.;
        for(int k=4;k>0;k/=2) {
            x+=__shfl_down_sync(0xffffffff,x,k);
            y+=__shfl_down_sync(0xffffffff,y,k);
        }
        if(lane==0) {noise[column]=x; cross[column]=y;}
    }
}
""",
        "imcom_stationary_maps",
    )


def stationary_products(cp, weights, targets, *, fp32_output):
    """Reduce the unrounded weights and optionally emit the FP32 host payload."""
    n, m = weights.shape
    out = cp.empty_like(weights, dtype=cp.float32, order="F") if fp32_output else None
    noise, cross = cp.empty(m, dtype=cp.float64), cp.empty(m, dtype=cp.float64)
    _output_kernel(cp)(
        (m,), (256,), (weights, targets, np.int32(n), np.uintp(0) if out is None else out, noise, cross)
    )
    return weights if out is None else out, noise, cross
