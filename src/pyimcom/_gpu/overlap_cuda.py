"""Compensated D5512 sampling and packed FP64 FFT correlation tables."""

import ast
from bisect import insort
from collections import Counter
from functools import cache
from heapq import heappop, heappush
from itertools import combinations_with_replacement

import numpy as np
from scipy.fft import next_fast_len

from .kernel_source import TILE_TRANSPOSE, raw_kernels


def correlation_fft_size(psf_width, halfwidth):
    """Smallest fast even grid sufficient for the retained correlation lags."""
    # Full overlap has support |lag| <= psf_width - 1. Its periodic copies
    # cannot reach |lag| <= halfwidth if period - halfwidth >= psf_width.
    return 2 * next_fast_len((psf_width + halfwidth + 1) // 2, real=True)


def native_table_descriptors(tables, y0, x0):
    """Device addresses, row pitches and offsets of native correlation planes."""
    pitch = tables.shape[-1]
    origin = int(y0 * pitch + x0)
    descriptors = np.empty((len(tables), 2), dtype=np.uint64)
    descriptors[:, 0] = tables.data.ptr + np.arange(len(tables), dtype=np.uint64) * tables.strides[0]
    descriptors[:, 1] = pitch + (origin << 32)
    return descriptors


def compensated_sampler(assignments):
    """Generate both precision variants from the same pinned stencil polynomial."""
    return (
        r"""
using SampleValue = float2;
struct Pair {
    float h, l;
    __device__ Pair() {}
    __device__ Pair(float h_, float l_) : h(h_), l(l_) {}
    __device__ Pair(double d) : h((float)d), l((float)(d-(double)h)) {}
};
__device__ __forceinline__ Pair renormalize(float s, float e) {
    const float h = __fadd_rn(s,e);
    return Pair(h,__fsub_rn(e,__fsub_rn(h,s)));
}
__device__ __forceinline__ Pair operator+(Pair a, Pair b) {
    const float s = __fadd_rn(a.h,b.h);
    const float v = __fsub_rn(s,a.h);
    const float e = (__fsub_rn(a.h,__fsub_rn(s,v))+__fsub_rn(b.h,v)) + a.l + b.l;
    return renormalize(s,e);
}
__device__ __forceinline__ Pair operator-(Pair a, Pair b) {
    return a + Pair(-b.h,-b.l);
}
__device__ __forceinline__ Pair operator*(Pair a, Pair b) {
    const float m = __fmul_rn(a.h,b.h);
    float e = __fmaf_rn(a.h,b.h,-m);
    e = __fmaf_rn(a.h,b.l,__fmaf_rn(a.l,b.h,e));
    return renormalize(m,e);
}
template<class T>
__device__ __forceinline__ void weights(double x, T* w) {
    T fh(x),fh2,e_,o_;
"""
        + assignments
        + r"""
}
#ifdef IMCOM_FP64_STENCIL
using Stencil = double;
using CrossWeight = double;
__device__ __forceinline__ double unpack_value(float2 v) { return (double)v.x+v.y; }
__device__ __forceinline__ double sample(const SampleValue* t,int s,double x,double y,
                                        int pitch,unsigned int origin) {
    const int ix=(int)x,iy=(int)y;
    if(ix<4 || iy<4 || ix>=s-5 || iy>=s-5) return 0.;
    double wx[10],wy[10],sum=0.;
    weights(x-ix-.5,wx);
    weights(y-iy-.5,wy);
    #pragma unroll
    for(int dy=0;dy<10;++dy) {
        const auto* row=t+((long)(iy+dy-4)*pitch+ix-4-origin);
        double part=0.;
        #pragma unroll
        for(int dx=0;dx<10;++dx) part=fma(wx[dx],unpack_value(row[dx]),part);
        sum=fma(wy[dy],part,sum);
    }
    return sum;
}
#else
using Stencil = Pair;
using CrossWeight = float2;
// Pair neighboring stencil rows using Blackwell's independent FP32 lanes.
#if __CUDA_ARCH__ >= 1000
using RowFloat = unsigned long long;
constexpr int rows_per_step = 2;
union RowBits { float2 lanes; RowFloat bits; };
__device__ __forceinline__ RowFloat lanes(float a, float b) {
    RowBits r; r.lanes=make_float2(a,b); return r.bits;
}
__device__ __forceinline__ float2 unpack(RowFloat a) {
    RowBits r; r.bits=a; return r.lanes;
}
__device__ __forceinline__ RowFloat row_add(RowFloat a,RowFloat b) {
    RowFloat r; asm("add.rn.f32x2 %0,%1,%2;" : "=l"(r) : "l"(a),"l"(b)); return r;
}
__device__ __forceinline__ RowFloat row_sub(RowFloat a,RowFloat b) {
    RowFloat r; asm("sub.rn.f32x2 %0,%1,%2;" : "=l"(r) : "l"(a),"l"(b)); return r;
}
__device__ __forceinline__ RowFloat row_mul(RowFloat a,RowFloat b) {
    RowFloat r; asm("mul.rn.f32x2 %0,%1,%2;" : "=l"(r) : "l"(a),"l"(b)); return r;
}
__device__ __forceinline__ RowFloat row_fma(RowFloat a,RowFloat b,RowFloat c) {
    RowFloat r; asm("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(r) : "l"(a),"l"(b),"l"(c)); return r;
}
#else
using RowFloat = float;
constexpr int rows_per_step = 1;
__device__ __forceinline__ float lanes(float a,float) { return a; }
__device__ __forceinline__ float2 unpack(float a) { return make_float2(a,0.f); }
__device__ __forceinline__ float row_add(float a,float b) { return __fadd_rn(a,b); }
__device__ __forceinline__ float row_sub(float a,float b) { return __fsub_rn(a,b); }
__device__ __forceinline__ float row_mul(float a,float b) { return __fmul_rn(a,b); }
__device__ __forceinline__ float row_fma(float a,float b,float c) { return __fmaf_rn(a,b,c); }
#endif
__device__ __forceinline__ double sample(const SampleValue* t, int s, double x, double y,
                                         int pitch, unsigned int origin) {
    const int ix=(int)x,iy=(int)y;
    if(ix<4 || iy<4 || ix>=s-5 || iy>=s-5) return 0.;
    Pair wx[10], wy[10];
    weights(x-ix-0.5,wx);
    weights(y-iy-0.5,wy);
    // Leave room for the bias even near the top of the FP32 range.
    #pragma unroll
    for(int k=0;k<10;++k) { wx[k].h*=0.0625f; wx[k].l*=0.0625f; }
    double sum=0.;
    #pragma unroll
    for(int dy=0;dy<10;dy+=rows_per_step) {
        const float2* row = t+((long)(iy+dy-4)*pitch+(ix-4)-origin);
        const float2* other=row+(rows_per_step-1)*pitch;
        float amax=0.f,bmax=0.f;
        #pragma unroll
        for(int k=0;k<10;++k) {
            amax=fmaxf(amax,fabsf(row[k].x));
            bmax=fmaxf(bmax,fabsf(other[k].x));
        }
        // The D5512 weights have L1 norm below 1.6 on [-0.5, 0.5].
        // Starting at four times the row maximum keeps consecutive FP32
        // sums within a factor of two. Their subtraction is then exact.
        const RowFloat bias=lanes(0.25f*amax,0.25f*bmax);
        RowFloat part=bias,error=0;
        #pragma unroll
        for(int dx=0;dx<10;dx++) {
            const float2 a=row[dx], b=other[dx];
            const RowFloat wh=lanes(wx[dx].h,wx[dx].h), wl=lanes(wx[dx].l,wx[dx].l);
            const RowFloat vh=lanes(a.x,b.x), vl=lanes(a.y,b.y);
            const RowFloat next=row_fma(wh,vh,part), delta=row_sub(part,next);
            const RowFloat roundoff=row_fma(wh,vh,delta);
            const RowFloat tails=row_fma(wh,vl,row_mul(wl,vh));
            error=row_add(error,row_add(roundoff,tails));
            part=next;
        }
        const float2 p=unpack(row_sub(part,bias)), e=unpack(error);
        sum+=((double)wy[dy].h+(double)wy[dy].l)*((double)p.x+(double)e.x);
        if(rows_per_step==2)
            sum+=((double)wy[dy+1].h+(double)wy[dy+1].l)*((double)p.y+(double)e.y);
    }
    return 16.*sum;
}
#endif
__device__ __forceinline__ double sample_plane(const unsigned long long* planes,int index,
                                               int s,double x,double y) {
    const unsigned long long layout=planes[2*index+1];
    return sample(reinterpret_cast<const SampleValue*>(planes[2*index]),s,x,y,
                  (unsigned int)layout,(unsigned int)(layout>>32));
}
__device__ __forceinline__ double pixel_overlap(const unsigned long long* tab,
    const double* x,const double* y,int p,int q,int s,int g,int nc,double inv_ds) {
    if(p>q) {
        int k=p; p=q; q=k;
        const double* z=x; x=y; y=z;
    }
    const int t=p*(2*g-p+1)/2+q-p;
    return sample_plane(tab,t,s,(x[0]-y[0])*inv_ds+nc+6,(x[1]-y[1])*inv_ds+nc+6);
}
"""
    )


class PackedOverlapTables:
    """Form exact FP64 correlations and transform only the needed output rows."""

    def __init__(self, cp, nfft, halfwidth):
        from cupyx.scipy.fft import ifft, irfft

        self.cp, self.nfft = cp, nfft
        self.ifft, self.irfft = ifft, irfft
        self.width = 2 * halfwidth + 13
        pre = f"#define N {nfft}\n#define F {nfft // 2 + 1}\n#define H {halfwidth}\n#define W {self.width}\n"
        self.product_y, self.crop_y, self.finish_crop = raw_kernels(
            cp,
            pre + TILE_TRANSPOSE,
            r"""
extern "C" __global__ void imcom_spectral_tile(const unsigned long long* desc,int count,double2* out) {
    int p=blockIdx.z,row0=blockIdx.y*32,col0=blockIdx.x*32;
    const double2* a=p<count?reinterpret_cast<const double2*>(desc[8*p]):nullptr;
    const double2* b=p<count?reinterpret_cast<const double2*>(desc[8*p+1]):nullptr;
    LOAD_TILE(double2, "unroll",
        double2 z=make_double2(0.,0.);
        if(p<count && j<F && i<N) {
            double2 u=a[i*F+j],v=b[i*F+j];
            z=make_double2(u.x*v.x+u.y*v.y,u.y*v.x-u.x*v.y);
        }
        TILE_VALUE=z;
    )
    STORE_TRANSPOSE(if(i<F && j<N) out[((long)p*F+i)*N+j]=TRANSPOSE_VALUE;)
}

extern "C" __global__ void imcom_fft_crop_y(const unsigned long long* desc,
                                            const double2* field,double2* out) {
    int p=blockIdx.z,row0=32*blockIdx.x,col0=32*blockIdx.y;
    const auto* plane=desc+8*p;
    int first=max(6,(int)plane[3]), rows=min(W-6,(int)plane[4])-first;
    int offset=plane[7];
    LOAD_TILE(double2, "unroll", if(i<F && j<rows) {
        int q=first+j-H-6;
        if(q<0) q+=N;
        TILE_VALUE=field[((long)p*F+i)*N+q];
    })
    STORE_TRANSPOSE(if(j<F && i<rows) out[(long)(offset+i)*F+j]=TRANSPOSE_VALUE;)
}

extern "C" __global__ void imcom_fft_finish_crop(const unsigned long long* desc,const double* fx) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, p=blockIdx.y;
    const auto* plane=desc+8*p;
    int y0=plane[3], height=(int)plane[4]-y0;
    int x0=plane[5], pitch=(int)plane[6]-x0;
    if(i>=pitch*height) return;
    int x=x0+i%pitch-H-6,y=y0+i/pitch;
    double v=0.;
    if(abs(x)<=H && y>=6 && y<W-6) {
        if(x<0) x+=N;
        int row=(int)plane[7]+y-max(6,y0);
        v=fx[(long)row*N+x]*(1./(N*N));
    }
    float l=(float)v;
    reinterpret_cast<float2*>(plane[2])[i]=make_float2(l,(float)(v-(double)l));
}
""",
        )

    def __call__(self, planes):
        cp, n = self.cp, self.nfft
        f, w = n // 2 + 1, self.width
        for start in range(0, len(planes), 24):
            chunk = planes[start : start + 24]
            count = len(chunk)
            batch = (count + 7) // 8 * 8
            records = np.empty((count, 8), dtype=np.uint64)
            records[:, :7] = chunk
            y0, y1, x0, x1 = records[:, 3:7].astype(np.int32).T
            rows = np.maximum(0, np.minimum(w - 6, y1) - np.maximum(6, y0))
            row_ends = np.cumsum(rows)
            records[0, 7], records[1:, 7] = 0, row_ends[:-1]
            desc = cp.asarray(records)
            y = cp.empty((batch, f, n), dtype=cp.complex128)
            self.product_y(((f + 31) // 32, (n + 31) // 32, batch), (32, 8), (desc, np.int32(count), y))
            y = self.ifft(y, axis=-1, norm="forward", overwrite_x=True)
            # Pad the ragged batch to reuse FFT plans across windows.
            row_batch = max(1, (int(row_ends[-1]) + 511) // 512) * 512
            x = cp.empty((row_batch, f), dtype=cp.complex128)
            self.crop_y(((f + 31) // 32, max(1, (int(rows.max()) + 31) // 32), count), (32, 8), (desc, y, x))
            field = self.irfft(x, n=n, axis=-1, norm="forward", overwrite_x=True)
            pixels = int(np.max((y1 - y0) * (x1 - x0)))
            self.finish_crop(((pixels + 127) // 128, count), (128,), (desc, field))


class GridCrossOverlap:
    """Apply PyImcom's separable D5512 stencil on a rectangular target grid."""

    def __init__(self, cp, preamble, width, table_scale):
        self.cp, self.width, self.table_scale = cp, width, table_scale
        self.stencil, self.sample, self.direct = raw_kernels(
            cp,
            preamble,
            r"""
extern "C" __global__ void imcom_axis_stencils(const double* xy,const double* target,
        int s,int w,int h,int nc,int n,int* anchors,double* wx,CrossWeight* wy) {
    const long at=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(at>=(long)n*(w+h)) return;
    const int axis=at>=(long)n*w, count=axis?h:w;
    const long j=at-(axis?(long)n*w:0);
    const int i=j/count, u=j%count;
    const double pos=target[axis ? 2*w*u+1 : 2*u];
    const double x=(xy[2*i+axis]+nc+6)-pos;
    const int ix=(int)x;
    anchors[at]=ix;
    if(ix<4 || ix>=s-5) return;
    Stencil weight[10];
    weights(x-ix-.5,weight);
    #pragma unroll
    for(int j=0;j<10;j++) {
        const long k=((long)i*10+j)*count+u;
#ifdef IMCOM_FP64_STENCIL
        if(axis) wy[k]=weight[j];
        else wx[k]=weight[j];
#else
        if(axis) wy[k]=make_float2(weight[j].h,weight[j].l);
        else wx[k]=(double)weight[j].h+weight[j].l;
#endif
    }
}

extern "C" __global__ void imcom_grid_cross(const unsigned long long* tables,const int* groups,
        int s,int w,int h,int n,int columns,const int* anchors,const double* wx,
        const CrossWeight* wy,double* out) {
    const int lane=threadIdx.x, group=threadIdx.y, y=blockIdx.x;
    const int start=(blockIdx.y+blockIdx.z*gridDim.y)*blockDim.y, i=start+group;
    // The last group can be partial. Every warp participates in the tile transpose.
    const int safe=min(i,n-1);
    const auto* table=reinterpret_cast<const float2*>(tables[groups[safe]]);
    const int* xs=anchors+(long)safe*w;
    const int iy=anchors[(long)n*w+(long)safe*h+y];
    const bool valid=i<n && iy>=4 && iy<s-5;
    // The first valid stencil cannot read earlier than this column.
    const int first=max(0,xs[w-1]-4);
    extern __shared__ double vertical[];
    double* sums=vertical+group*(columns+1);
    __shared__ CrossWeight y_weights[8][10];
    if(valid && lane<10) y_weights[group][lane]=wy[((long)i*10+lane)*h+y];
    __syncthreads();
    // Read contiguous columns and recover FP32 roundoff within each column.
    for(int k=lane;k<columns;k+=32) {
        const int col=first+k;
#ifdef IMCOM_FP64_STENCIL
        double part=0.;
        if(valid && col<s) {
            const auto* src=table+(long)(iy-4)*s+col;
            #pragma unroll
            for(int j=0;j<10;j++) part=fma(y_weights[group][j],unpack_value(src[j*s]),part);
        }
        sums[k]=part;
#else
        float part=0.f,error=0.f;
        if(valid && col<s) {
            const float2* src=table+(long)(iy-4)*s+col;
            #pragma unroll
            for(int j=0;j<10;j++) {
                const float2 a=y_weights[group][j],b=src[j*s];
                const float m=__fmul_rn(a.x,b.x), next=__fadd_rn(part,m), z=__fsub_rn(next,part);
                const float adderr=__fsub_rn(part,__fsub_rn(next,z))+__fsub_rn(m,z);
                const float mulerr=__fmaf_rn(a.x,b.x,-m), tails=__fmaf_rn(a.x,b.y,a.y*b.x);
                error+=(adderr+mulerr)+tails;
                part=next;
            }
        }
        sums[k]=(double)part+(double)error;
#endif
    }
    __syncthreads();
    double* values=vertical+blockDim.y*(columns+1);
    for(int x=lane;x<w;x+=32) {
        const int ix=xs[x];
        double v=0.;
        if(valid && ix>=4 && ix<s-5) {
            #pragma unroll
            for(int j=0;j<10;j++) v=fma(wx[((long)i*10+j)*w+x],sums[ix-4-first+j],v);
        }
        values[group*(w+1)+x]=v;
    }
    __syncthreads();
    for(int u=group*32+lane;u<w*blockDim.y;u+=blockDim.y*32) {
        const int x=u/blockDim.y, off=u%blockDim.y;
        if(start+off<n) out[((long)y*w+x)*n+start+off]=values[off*(w+1)+x];
    }
}

extern "C" __global__ void imcom_large_grid_cross(const unsigned long long* tables,const double* xy,
        const double* target,const int* groups,int s,int nc,int n,int m,double* out) {
    const long index=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long)n*m) return;
    const int i=index%n, j=index/n;
    const auto* t=reinterpret_cast<const float2*>(tables[groups[i]]);
    out[index]=sample(t,s,(xy[2*i]+nc+6)-target[2*j],(xy[2*i+1]+nc+6)-target[2*j+1],s,0);
}
""",
        )

    def __call__(self, tab, xy, target, groups, s, npix, nc, *, size, shape=None):
        cp, n = self.cp, int(npix)
        h, w = (self.width, self.width) if shape is None else shape
        out = cp.empty(size, dtype=cp.float64)
        if not size:
            return out
        columns = min(int(np.ceil((w - 1) / self.table_scale)) + 10, int(s))
        # Limit dynamic shared memory to CUDA's portable per-block allowance.
        rows = min(8, (48 * 1024 - 8 * 10 * 8) // ((columns + w + 2) * 8))
        if not rows:
            self.direct(
                ((size + 255) // 256,), (256,), (tab, xy, target, groups, s, nc, npix, np.int32(w * h), out)
            )
            return out
        anchors = cp.empty(n * (w + h), dtype=cp.int32)
        wx = cp.empty((n, 10, w), dtype=cp.float64)
        wy = cp.empty((n, 10, h), dtype=cp.uint64)  # double or an FP32 pair
        ww, hh = np.int32(w), np.int32(h)
        self.stencil(
            ((n * (w + h) + 127) // 128,), (128,), (xy, target, s, ww, hh, nc, npix, anchors, wx, wy)
        )
        blocks = (n + rows - 1) // rows
        depth = min(blocks, 65535)
        self.sample(
            (h, depth, (blocks + depth - 1) // depth),
            (32, rows),
            (tab, groups, s, ww, hh, npix, np.int32(columns), anchors, wx, wy, out),
            shared_mem=rows * (columns + w + 2) * 8,
        )
        return out


NATIVE_PAIR = r"""
extern "C" __global__ void imcom_native_pair(
    const unsigned long long* tab, const unsigned long long* work,
    int s, int g, int nc, double inv_ds
) {
    const auto* desc=work+9*blockIdx.z;
    const double* a=reinterpret_cast<const double*>(desc[0]);
    const double* b=reinterpret_cast<const double*>(desc[1]);
    const int* ga=reinterpret_cast<const int*>(desc[2]);
    const int* gb=reinterpret_cast<const int*>(desc[3]);
    double* out=reinterpret_cast<double*>(desc[4]);
    const int na=desc[5], nb=desc[6];
    const int row0=blockIdx.y*32,col0=blockIdx.x*32;
    if(row0>=na || col0>=nb || (a==b && row0>col0)) return;
    LOAD_TILE(double, "unroll 1",
        double value=0.;
        if(i<na && j<nb) {
            const double* x=a+2*i;
            const double* y=b+2*j;
            const int p=desc[7]+ga[i],q=desc[8]+gb[j];
            if(a==b && p==q && i>j) { const double* z=x; x=y; y=z; }
            value=pixel_overlap(tab,x,y,p,q,s,g,nc,inv_ds);
            out[(long)i*nb+j]=value;
        }
        TILE_VALUE=value;
    )
    if(a!=b || row0==col0) return;
    STORE_TRANSPOSE(if(i<nb && j<na) out[(long)i*nb+j]=TRANSPOSE_VALUE;)
}
"""


def _native_arena(ranges, sizes):
    """Assign concurrent pair lifetimes disjoint locations in one device buffer."""
    active, holes, offsets = [], [], {}
    length = 0
    for key in sorted(sizes, key=lambda k: ranges[k][0]):
        first, last = ranges[key]
        size = sizes[key]
        while active and active[0][0] < first:
            _, offset, released = heappop(active)
            insort(holes, (offset, released))
        if holes:
            merged = [holes[0]]
            for pos, n in holes[1:]:
                start, width = merged[-1]
                if start + width == pos:
                    merged[-1] = start, width + n
                else:
                    merged.append((pos, n))
            holes = merged
        for i, (offset, free) in enumerate(holes):
            if free >= size:
                holes[i : i + 1] = [(offset + size, free - size)] if free > size else []
                break
        else:
            offset, length = length, length + size
        offsets[key] = offset
        heappush(active, (last, offset, size))
    return offsets, length


class NativePairCache:
    """Keep an exact sampled tile pair until its last selected use in this run."""

    def __init__(self, cp, kernel, tiles, requests, enabled=True):
        self.cp, self.kernel, self.tiles = cp, kernel, tiles
        self.device, self.cached = {}, {}
        count, sample_work, lives = Counter(), Counter(), {}
        if enabled:
            for index, selections in enumerate(requests):
                sizes = {
                    key: len(tiles[key][0]) if select is None else len(select) for key, select in selections
                }
                for a, b in combinations_with_replacement(sizes, 2):
                    key = tuple(sorted((a, b)))
                    count[key] += 1
                    lives[key] = lives.get(key, (index, index))[0], index
                    sample_work[key] += sizes[a] * sizes[b]
        # Cache only pairs that save interpolation over their lifetime.
        sizes = {k: len(tiles[k[0]][0]) * len(tiles[k[1]][0]) for k in count if count[k] > 1}
        sizes = {k: size for k, size in sizes.items() if sample_work[k] >= 1.25 * size}
        self.remaining = {k: count[k] for k in sizes}
        self.offset, self.arena_size = _native_arena(lives, sizes)
        self.arena = None
        self.active_bytes = 0
        self.stats = dict(
            cached_native_entries=0,
            reused_native_entries=0,
            cached_native_pairs=0,
            native_cache_peak_bytes=0,
            native_cache_arena_bytes=self.arena_size * 8,
        )

    def disable(self):
        """Drop optional native-pair reuse before allocating its arena."""
        self.remaining.clear()
        self.arena_size = self.stats["native_cache_arena_bytes"] = 0

    def _tile(self, key):
        if key not in self.device:
            xy, _anchor, labels = self.tiles[key]
            self.device[key] = self.cp.asarray(xy), self.cp.asarray(labels)
        return self.device[key]

    def gather(self, selections, offsets, planes, npsf, s, nc, inv_ds):
        """Build the lookup table and per-column indices for a selected stamp."""
        if not self.remaining:
            return ()
        cp, stats = self.cp, self.stats
        if self.arena is None:
            try:
                self.arena = cp.empty(self.arena_size, dtype=cp.float64)
            except cp.cuda.memory.OutOfMemoryError:
                self.disable()
                return ()
        nt = len(selections)
        ptr = np.zeros((nt, nt, 2), dtype=np.uint64)
        positions = [
            np.arange(len(self.tiles[a][0]), dtype=np.int32) if rows is None else rows
            for a, rows in selections
        ]
        nselect = list(map(len, positions))
        groups = [np.full(n, i, dtype=np.int32) for i, n in enumerate(nselect)]
        made, work, released = False, [], 0
        for i, (a, _) in enumerate(selections):
            for j in range(i, nt):
                b = selections[j][0]
                key = (a, b) if a <= b else (b, a)
                block = self.cached.get(key)
                uses = self.remaining.get(key, 0)
                if block is None and uses > 1:
                    (x, gx), (y, gy) = (self._tile(k) for k in key)
                    na, nb = len(x), len(y)
                    address = self.arena.data.ptr + self.offset[key] * 8
                    block = self.cached[key] = address, na, nb
                    inputs = x.data.ptr, y.data.ptr, gx.data.ptr, gy.data.ptr
                    anchors = (offsets[self.tiles[k][1]] for k in key)
                    work.append((*inputs, address, na, nb, *anchors))
                    self.active_bytes += na * nb * 8
                    peak = "native_cache_peak_bytes"
                    stats[peak] = max(stats[peak], self.active_bytes)
                    stats["cached_native_entries"] += na * nb if a != b else na * (na + 1) // 2
                    stats["cached_native_pairs"] += 1
                if block is not None:
                    # Negative stride denotes reversed tile order.
                    made = True
                    pointer, height, width = block
                    stride = width if a <= b else -width
                    ptr[i, j] = pointer, np.int64(stride).view(np.uint64)
                    stats["reused_native_entries"] += (
                        nselect[i] * nselect[j] if i != j else nselect[i] * (nselect[i] + 1) // 2
                    )
                    if uses == 1:
                        del self.cached[key], self.remaining[key]
                        released += height * width * 8
                        continue
                if uses:
                    self.remaining[key] = uses - 1
        # Expired tiles still overlap this stamp's allocations for the peak count.
        self.active_bytes -= released
        if work:
            width = max(d[6] for d in work)
            height = max(d[5] for d in work)
            self.kernel(
                ((width + 31) // 32, (height + 31) // 32, len(work)),
                (32, 8),
                (planes, cp.asarray(np.asarray(work, dtype=np.uint64)), s, np.int32(npsf), nc, inv_ds),
            )
        if not made:
            return ()
        lookup = cp.asarray(ptr), np.int32(nt)
        return (*lookup, *(cp.asarray(np.concatenate(rows)) for rows in (groups, positions)))


@cache
def overlap_stencil(routine_path):
    """Use the pinned PyImcom interpolation polynomial in both assemblies."""
    module = ast.parse(routine_path.read_text())
    fun = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == "iD5512C_getw")
    assignments = "\n".join(ast.unparse(x) + ";" for x in fun.body if isinstance(x, ast.Assign))
    return compensated_sampler(assignments)


GRAM_VALUE = r"""
__device__ __forceinline__ double gram_value(int i,int j,const unsigned long long* tab,
    const double* xy,const int* grp,int s,int g,int nc,double inv_ds,
    const unsigned long long* cached,int nt,const int* tile_id,const int* row) {
    int l=min(i,j),r=max(i,j);
    if(cached) {
        const auto* meta=cached+2*(tile_id[l]*nt+tile_id[r]);
        if(meta[0]) {
            const auto* data=reinterpret_cast<const double*>(meta[0]);
            const long stride=(long)meta[1];
            return stride>0 ? data[row[l]*stride+row[r]] : data[-row[r]*stride+row[l]];
        }
    }
    return pixel_overlap(tab,xy+2*l,xy+2*r,grp[l],grp[r],s,g,nc,inv_ds);
}
"""


def overlap_kernels(cp, routine_path, width, scale, *, fp64=False):
    """Build the overlap kernels with the pinned PyImcom stencil coefficients."""
    preamble = overlap_stencil(routine_path)
    if fp64:
        preamble = "#define IMCOM_FP64_STENCIL\n" + preamble
    source = (
        preamble
        + GRAM_VALUE
        + TILE_TRANSPOSE
        + """
extern "C" __global__ void imcom_gram_d5512(
    const unsigned long long* tab,
    const double* xy, const int* grp, double* out,
    int s, int n, int g, int nc, double inv_ds
#ifdef IMCOM_NATIVE_CACHE
    ,const unsigned long long* cached, int nt, const int* tile_id, const int* row
#endif
) {
    const int row0=blockIdx.y*32,col0=blockIdx.x*32;
    if(row0>col0) return;
#ifndef IMCOM_NATIVE_CACHE
    const unsigned long long* cached=nullptr;
    const int nt=0,*tile_id=nullptr,*row=nullptr;
#endif
    LOAD_TILE(double, "unroll",
        double value=0.;
        if(i<n && j<n) {
            value=gram_value(i,j,tab,xy,grp,s,g,nc,inv_ds,cached,nt,tile_id,row);
            out[(long)i*n+j]=value;
        }
        TILE_VALUE=value;
    )
    if(row0==col0) return;
    STORE_TRANSPOSE(if(i<n && j<n) out[(long)i*n+j]=TRANSPOSE_VALUE;)
}
"""
    )
    return (
        cp.RawKernel(source, "imcom_gram_d5512"),
        cp.RawKernel(source, "imcom_gram_d5512", options=("-DIMCOM_NATIVE_CACHE",)),
        GridCrossOverlap(cp, preamble, width, scale),
        cp.RawKernel(preamble + TILE_TRANSPOSE + NATIVE_PAIR, "imcom_native_pair"),
    )
