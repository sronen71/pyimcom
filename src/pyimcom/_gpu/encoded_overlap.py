"""Build the preconditioner and residual digits from the same overlap tiles."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .fixed_point_cuda import BALANCED_RADIX256
from .overlap_cuda import GRAM_VALUE, overlap_stencil


@dataclass
class EncodedOverlap:
    """An already regularized overlap, with a replay of the original FP64 matrix."""

    factor: object
    digits: object
    exponents: object
    overflow: object
    materialize: Callable[[], object]

    def __len__(self):
        return len(self.factor)


_SOURCE = r"""
extern "C" __global__ void imcom_digit_scale(const unsigned long long* tab,
    int s,int g,int nc,double penalty,int* exponents,double* scale,int pitch) {
    // The diagonal depends on the projected PSF, not the native position.
    double top=0.;
    for(int j=threadIdx.x;j<g;j+=blockDim.x) {
        const int p=j*(2*g-j+1)/2;
        top=fmax(top,fabs(sample_plane(tab,p,s,nc+6.,nc+6.)+penalty));
    }
    for(int d=16;d;d/=2) top=fmax(top,__shfl_down_sync(0xffffffff,top,d));
    __shared__ double peaks[8];
    __shared__ int exponent;
    if(threadIdx.x%32==0) peaks[threadIdx.x/32]=top;
    __syncthreads();
    if(threadIdx.x==0) {
        int e=0;
        for(int j=0;j<8;++j) top=fmax(peaks[j],top);
        if(frexp(top,&e)>=127./128.) ++e;
        exponent=e;
        scale[0]=scalbn(1.,47-e);
    }
    __syncthreads();
    for(int j=threadIdx.x;j<pitch;j+=blockDim.x) exponents[j]=exponent;
}

extern "C" __global__ void imcom_encode_tiles(
    const unsigned long long* tab,const double* xy,const int* grp,
    float* factor,signed char* digits,const double* scales,int* overflow,int n,int pitch,
    int s,int g,int nc,double inv_ds,double penalty,
    const unsigned long long* cached,int nt,const int* tile_id,const int* row) {
    const int i0=blockIdx.y*32,j0=blockIdx.x*32;
    if(i0>j0) return;
    const int tx=threadIdx.x,ty=threadIdx.y;
    const double scale=*scales;
    __shared__ unsigned long long qs[32][33];
#if MIRROR_FACTOR
    __shared__ float fs[32][33];
#endif
    bool invalid=false;
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=i0+ty+k,j=j0+tx;
        double v=0.;
        if(i<n && j<n) {
            v=gram_value(i,j,tab,xy,grp,s,g,nc,inv_ds,cached,nt,tile_id,row);
            if(i==j) v+=penalty;
            factor[(long)i*n+j]=(float)v;
        }
        const double scaled=v*scale;
        // Leave room for the carry in the signed six-digit encoding. The
        // range check also covers non-finite overlaps and interpolation
        // error that might make the diagonal underestimate other entries.
        const bool valid=fabs(scaled)<0x1.fcp46;
        invalid|=!valid;
        const long long q=valid?__double2ll_rn(scaled):0;
        const unsigned long long bits=balanced_digit_bits(q);
        store_digit_bits<true>(digits+(long)i*6*pitch+j,bits,pitch);
        qs[ty+k][tx]=bits;
#if MIRROR_FACTOR
        fs[ty+k][tx]=(float)v;
#endif
    }
    if(__any_sync(0xffffffff,invalid) && tx==0) atomicExch(overflow,1);
    if(i0==j0) return;
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=j0+ty+k,j=i0+tx;
        store_digit_bits<true>(digits+(long)i*6*pitch+j,qs[tx][ty+k],pitch);
#if MIRROR_FACTOR
        if(i<n && j<n) factor[(long)i*n+j]=fs[tx][ty+k];
#endif
    }
}
"""


class OverlapEncoder:
    """Assemble the FP32 factor and six-digit matrix without a dense FP64 transfer."""

    def __init__(self, cp, routine_path, *, windowed=False, mirror_factor=True):
        self.cp = cp
        # The Cholesky solver reads only the row-major upper triangle, then
        # fills the other triangle with the completed factor. Residuals use both.
        flags = f"#define MIRROR_FACTOR {int(mirror_factor)}\n#define IMCOM_SAMPLE_LINKAGE __noinline__\n"
        source = flags + overlap_stencil(routine_path, windowed) + GRAM_VALUE + BALANCED_RADIX256 + _SOURCE
        self.module = cp.RawModule(code=source)

    def __call__(self, planes, xy, group, s, npsf, nc, inv_ds, penalty, cached, materialize):
        cp = self.cp
        n = len(xy)
        pitch = (n + 31) // 32 * 32
        packed = cp.empty((pitch, 6 * pitch), dtype=cp.int8)
        exponents = cp.empty(pitch, dtype=cp.int32)
        factor = cp.empty((n, n), dtype=cp.float32)
        overflow = cp.zeros(1, dtype=cp.int32)
        scale = cp.empty(1, dtype=cp.float64)
        npsf, n, pitch = np.int32(npsf), np.int32(n), np.int32(pitch)
        penalty = np.float64(penalty)
        self.module.get_function("imcom_digit_scale")(
            (1,), (256,), (planes, s, npsf, nc, penalty, exponents, scale, pitch)
        )
        null = np.uintp(0)
        descriptors = cached if cached else (null, np.int32(0), null, null)
        self.module.get_function("imcom_encode_tiles")(
            (int(pitch) // 32,) * 2,
            (32, 8),
            (planes, xy, group, factor, packed, scale, overflow, n, pitch, s, npsf, nc, inv_ds, penalty)
            + descriptors,
        )
        return EncodedOverlap(factor, packed, exponents, overflow, materialize)
