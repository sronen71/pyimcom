"""Compensated D5512 sampling and packed FP64 FFT correlation tables."""

import ast
from bisect import insort
from collections import Counter
from functools import cache
from heapq import heappop, heappush
from itertools import combinations_with_replacement

import numpy as np
from scipy.fft import next_fast_len


def correlation_fft_size(psf_width, halfwidth):
    """Smallest fast even grid sufficient for the retained correlation lags."""
    # Full overlap has support |lag| <= psf_width - 1. Its periodic copies
    # cannot reach |lag| <= halfwidth if period - halfwidth >= psf_width.
    return 2 * next_fast_len((psf_width + halfwidth + 1) // 2, real=True)


def native_table_descriptors(tables, y0=0, x0=0):
    """Device addresses, row pitches and offsets of native correlation planes."""
    pitch = tables.shape[-1]
    origin = int(y0 * pitch + x0)
    descriptors = np.empty((len(tables), 2), dtype=np.uint64)
    descriptors[:, 0] = tables.data.ptr + np.arange(len(tables), dtype=np.uint64) * tables.strides[0]
    descriptors[:, 1] = pitch + (origin << 32)
    return descriptors


def compensated_sampler(assignments):
    """Generate the same stencil with two FP32 components per coefficient."""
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
__device__ __forceinline__ void weights(double x, Pair* w) {
    Pair fh(x),fh2,e_,o_;
"""
        + assignments
        + r"""
}
// Blackwell can perform two independently rounded FP32 operations in one
// instruction. Pair neighboring rows of the same D5512 stencil.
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
#ifndef IMCOM_SAMPLE_LINKAGE
#define IMCOM_SAMPLE_LINKAGE __forceinline__
#endif
__device__ IMCOM_SAMPLE_LINKAGE double sample(const SampleValue* t, int s, double x, double y,
                                         int pitch, unsigned int origin) {
    const int ix=(int)x,iy=(int)y;
    if(ix<4 || iy<4 || ix>=s-5 || iy>=s-5) return 0.;
    Pair wx[10], wy[10];
    weights(x-ix-0.5,wx);
    weights(y-iy-0.5,wy);
    // A power-of-two scale leaves room for the accumulator offset even
    // for table values near the top of the FP32 range.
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
__device__ __forceinline__ double sample_plane(const unsigned long long* planes,int index,
                                               int s,double x,double y) {
#ifdef IMCOM_TABLE_WINDOWS
    const unsigned long long layout=planes[2*index+1];
    return sample(reinterpret_cast<const SampleValue*>(planes[2*index]),s,x,y,
                  (unsigned int)layout,(unsigned int)(layout>>32));
#else
    return sample(reinterpret_cast<const SampleValue*>(planes[index]),s,x,y,s,0);
#endif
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
        self.product_y = cp.RawKernel(
            pre
            + r"""
extern "C" __global__ void imcom_spectral_tile(const unsigned long long* desc,int count,double2* out) {
    int p=blockIdx.z,xc=blockIdx.x*32,yc=blockIdx.y*32;
    int tx=threadIdx.x,ty=threadIdx.y;
    __shared__ double2 tile[32][33];
    const double2* a=p<count?reinterpret_cast<const double2*>(desc[8*p]):nullptr;
    const double2* b=p<count?reinterpret_cast<const double2*>(desc[8*p+1]):nullptr;
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        int x=xc+tx,y=yc+ty+k;
        double2 z=make_double2(0.,0.);
        if(p<count && x<F && y<N) {
            double2 u=a[y*F+x],v=b[y*F+x];
            z=make_double2(u.x*v.x+u.y*v.y,u.y*v.x-u.x*v.y);
        }
        tile[ty+k][tx]=z;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        int x=xc+ty+k,y=yc+tx;
        if(x<F && y<N) out[((long)p*F+x)*N+y]=tile[tx][ty+k];
    }
}
""",
            "imcom_spectral_tile",
        )
        self.crop_y = cp.RawKernel(
            pre
            + r"""
extern "C" __global__ void imcom_fft_crop_y(const unsigned long long* desc,
                                            const double2* field,double2* out) {
    int p=blockIdx.z,xc=32*blockIdx.x,yc=32*blockIdx.y;
    int tx=threadIdx.x,ty=threadIdx.y;
    const auto* plane=desc+8*p;
    int first=max(6,(int)plane[3]), rows=min(W-6,(int)plane[4])-first;
    int offset=plane[7];
    __shared__ double2 tile[32][33];
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        int x=xc+ty+k,y=yc+tx;
        if(x<F && y<rows) {
            int q=first+y-H-6;
            if(q<0) q+=N;
            tile[ty+k][tx]=field[((long)p*F+x)*N+q];
        }
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        int x=xc+tx,y=yc+ty+k;
        if(x<F && y<rows) out[(long)(offset+y)*F+x]=tile[tx][ty+k];
    }
}
""",
            "imcom_fft_crop_y",
        )
        self.finish_crop = cp.RawKernel(
            pre
            + r"""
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
            "imcom_fft_finish_crop",
        )

    def __call__(self, planes, windows=None):
        cp, n = self.cp, self.nfft
        f, w = n // 2 + 1, self.width
        if windows is None:
            windows = [(0, w, 0, w)] * len(planes)
        for start in range(0, len(planes), 24):
            chunk = planes[start : start + 24]
            count = len(chunk)
            batch = (count + 7) // 8 * 8
            bounds = np.asarray(windows[start : start + count], dtype=np.int32)
            y0, y1, x0, x1 = bounds.T
            rows = np.maximum(0, np.minimum(w - 6, y1) - np.maximum(6, y0))
            row_ends = np.cumsum(rows)
            records = np.empty((count, 8), dtype=np.uint64)
            records[:, :3], records[:, 3:7] = chunk, bounds
            records[0, 7], records[1:, 7] = 0, row_ends[:-1]
            desc = cp.asarray(records)
            y = cp.empty((batch, f, n), dtype=cp.complex128)
            self.product_y(((f + 31) // 32, (n + 31) // 32, batch), (32, 8), (desc, np.int32(count), y))
            y = self.ifft(y, axis=-1, norm="forward", overwrite_x=True)
            # FFT plans are reused across different windows. Each retained row
            # gets its own independent transform, including for ragged batches.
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
        self.stencil = cp.RawKernel(
            preamble
            + r"""
extern "C" __global__ void imcom_axis_stencils(const double* xy,const double* target,
        int s,int w,int h,int nc,int n,int* anchors,double* wx,float2* wy) {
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
    Pair weight[10];
    weights(x-ix-.5,weight);
    #pragma unroll
    for(int j=0;j<10;j++) {
        const long k=((long)i*10+j)*count+u;
        if(axis) wy[k]=make_float2(weight[j].h,weight[j].l);
        else wx[k]=(double)weight[j].h+weight[j].l;
    }
}
""",
            "imcom_axis_stencils",
        )
        self.sample = cp.RawKernel(
            preamble
            + r"""
extern "C" __global__ void imcom_grid_cross(const unsigned long long* tables,const int* groups,
        int s,int w,int h,int n,int columns,const int* anchors,const double* wx,
        const float2* wy,double* out) {
    const int lane=threadIdx.x, group=threadIdx.y, y=blockIdx.x;
    const int start=(blockIdx.y+blockIdx.z*gridDim.y)*blockDim.y, i=start+group;
    // The last group can be partial. Every warp participates in the tile transpose.
    const int safe=min(i,n-1);
    const auto* table=reinterpret_cast<const float2*>(tables[groups[safe]]);
    const int* xs=anchors+(long)safe*w;
    const int iy=anchors[(long)n*w+(long)safe*h+y];
    const bool valid=i<n && iy>=4 && iy<s-5;
    // Only table columns in [0,s) can contribute. The first valid x
    // stencil starts at or after this column, including at a detector edge.
    const int first=max(0,xs[w-1]-4);
    extern __shared__ double vertical[];
    double* sums=vertical+group*(columns+1);
    __shared__ float2 y_weights[8][10];
    if(valid && lane<10) y_weights[group][lane]=wy[((long)i*10+lane)*h+y];
    __syncthreads();
    // Neighboring lanes read consecutive table columns. Within each
    // column, recover the FP32 product and addition roundoff in ten taps.
    for(int k=lane;k<columns;k+=32) {
        const int col=first+k;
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
""",
            "imcom_grid_cross",
        )
        self.direct = cp.RawKernel(
            preamble
            + r"""
extern "C" __global__ void imcom_large_grid_cross(const unsigned long long* tables,const double* xy,
        const double* target,const int* groups,int s,int nc,int n,int m,double* out) {
    const long index=(long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long)n*m) return;
    const int i=index%n, j=index/n;
    const auto* t=reinterpret_cast<const float2*>(tables[groups[i]]);
    out[index]=sample(t,s,(xy[2*i]+nc+6)-target[2*j],(xy[2*i+1]+nc+6)-target[2*j+1],s,0);
}
""",
            "imcom_large_grid_cross",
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
        wy = cp.empty((n, 10, h, 2), dtype=cp.float32)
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


def native_pair_kernel(cp, preamble):
    return cp.RawKernel(
        preamble
        + r"""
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
    const int i0=blockIdx.y*32, j0=blockIdx.x*32;
    if(i0>=na || j0>=nb || (a==b && i0>j0)) return;
    const int tx=threadIdx.x,ty=threadIdx.y;
    __shared__ double tile[32][33];
    #pragma unroll 1
    for(int dy=0;dy<32;dy+=8) {
        const int i=i0+ty+dy, j=j0+tx;
        double val=0.;
        if(i<na && j<nb) {
            const double* x=a+2*i;
            const double* y=b+2*j;
            int p=desc[7]+ga[i], q=desc[8]+gb[j];
            if(p>q || (a==b && p==q && i>j)) {
                int k=p; p=q; q=k;
                const double* z=x; x=y; y=z;
            }
            const int t=p*(2*g-p+1)/2+q-p;
            val=sample_plane(tab,t,s,
                (x[0]-y[0])*inv_ds+nc+6,(x[1]-y[1])*inv_ds+nc+6);
            out[(long)i*nb+j]=val;
        }
        tile[ty+dy][tx]=val;
    }
    if(a!=b || i0==j0) return;
    __syncthreads();
    #pragma unroll
    for(int dy=0;dy<32;dy+=8) {
        const int i=j0+ty+dy,j=i0+tx;
        if(i<nb && j<na) out[(long)i*nb+j]=tile[tx][ty+dy];
    }
}
""",
        "imcom_native_pair",
    )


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
        # Skip pairs for which filling the native rectangle would not save
        # even one full interpolation pass over the selected positions.
        self.remaining = {
            k: v
            for k, v in count.items()
            if v > 1 and sample_work[k] >= 1.25 * len(tiles[k[0]][0]) * len(tiles[k[1]][0])
        }
        self.offset, self.arena_size = _native_arena(
            lives, {k: len(tiles[k[0]][0]) * len(tiles[k[1]][0]) for k in self.remaining}
        )
        self.arena = None
        self.fill_entries = self.gather_entries = self.fill_pairs = 0
        self.active_bytes = self.peak_bytes = 0

    def _tile(self, key):
        if key not in self.device:
            xy, _anchor, labels = self.tiles[key]
            self.device[key] = self.cp.asarray(xy), self.cp.asarray(labels)
        return self.device[key]

    def gather(self, selections, offsets, planes, npsf, s, nc, inv_ds):
        """Build the lookup table and per-column indices for a selected stamp."""
        if not self.remaining:
            return ()
        cp = self.cp
        if self.arena is None:
            self.arena = cp.empty(self.arena_size, dtype=cp.float64)
        nt = len(selections)
        ptr = np.zeros((nt, nt, 2), dtype=np.uint64)
        positions, groups, nselect = [], [], []
        made = False
        work = []
        for i, (a, rows) in enumerate(selections):
            n = len(self.tiles[a][0])
            full = np.arange(n, dtype=np.int32) if rows is None else rows
            nselect.append(len(full))
            positions.append(full)
            groups.append(np.full(len(full), i, dtype=np.int32))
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
                    work.append(
                        (
                            x.data.ptr,
                            y.data.ptr,
                            gx.data.ptr,
                            gy.data.ptr,
                            address,
                            na,
                            nb,
                            offsets[self.tiles[key[0]][1]],
                            offsets[self.tiles[key[1]][1]],
                        )
                    )
                    self.active_bytes += na * nb * 8
                    self.peak_bytes = max(self.peak_bytes, self.active_bytes)
                    self.fill_entries += na * nb if key[0] != key[1] else na * (na + 1) // 2
                    self.fill_pairs += 1
                if block is not None:
                    # Positive stride means the cache follows the stamp's tile
                    # order, negative means the stored ordering was reversed.
                    made = True
                    pointer, _, width = block
                    stride = width if a <= b else -width
                    ptr[i, j] = pointer, np.int64(stride).view(np.uint64)
                    self.gather_entries += (
                        nselect[i] * nselect[j] if i != j else nselect[i] * (nselect[i] + 1) // 2
                    )
                if uses:
                    self.remaining[key] = uses - 1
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
        return (
            cp.asarray(ptr),
            np.int32(nt),
            cp.asarray(np.concatenate(groups)),
            cp.asarray(np.concatenate(positions)),
        )

    def release(self, selections):
        # Gather and reuse of arena positions are ordered on one stream.
        # The solver receives a separate, fully assembled Gram matrix.
        if not self.cached:
            return
        for i, (a, _) in enumerate(selections):
            for b, _ in selections[i:]:
                key = (a, b) if a <= b else (b, a)
                if key in self.cached and self.remaining[key] == 0:
                    _, na, nb = self.cached[key]
                    self.active_bytes -= na * nb * 8
                    del self.cached[key], self.remaining[key]


@cache
def overlap_stencil(routine_path, windowed=False):
    """Use the pinned PyImcom interpolation polynomial in both assemblies."""
    module = ast.parse(routine_path.read_text())
    fun = next(x for x in module.body if isinstance(x, ast.FunctionDef) and x.name == "iD5512C_getw")
    assignments = "\n".join(ast.unparse(x) + ";" for x in fun.body if isinstance(x, ast.Assign))
    return ("#define IMCOM_TABLE_WINDOWS\n" if windowed else "") + compensated_sampler(assignments)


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
    int p=grp[l],q=grp[r];
    if(p>q) {
        const int oldp=p, oldl=l;
        p=q; q=oldp; l=r; r=oldl;
    }
    const int t=p*(2*g-p+1)/2+q-p;
    const double x=(xy[2*l]-xy[2*r])*inv_ds+nc+6;
    const double y=(xy[2*l+1]-xy[2*r+1])*inv_ds+nc+6;
    return sample_plane(tab,t,s,x,y);
}
"""


def overlap_kernels(cp, routine_path, width, scale, *, windowed=False):
    """Build the overlap kernels with the pinned PyImcom stencil coefficients."""
    preamble = overlap_stencil(routine_path, windowed)
    # Interpolate each off-diagonal tile only once. Its transpose is written
    # from shared memory so both stores use contiguous global memory.
    source = (
        preamble
        + GRAM_VALUE
        + """
extern "C" __global__ void imcom_gram_d5512(
    const unsigned long long* tab,
    const double* xy, const int* grp, double* out,
    int s, int n, int g, int nc, double inv_ds
#ifdef IMCOM_NATIVE_CACHE
    ,const unsigned long long* cached, int nt, const int* tile_id, const int* row
#endif
) {
    const int i0=blockIdx.y*32,j0=blockIdx.x*32;
    if(i0>j0) return;
    const int tx=threadIdx.x,ty=threadIdx.y;
    __shared__ double tile[32][33];
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=i0+ty+k,j=j0+tx;
        double value=0.;
        if(i<n && j<n) {
#ifdef IMCOM_NATIVE_CACHE
            value=gram_value(i,j,tab,xy,grp,s,g,nc,inv_ds,cached,nt,tile_id,row);
#else
            value=gram_value(i,j,tab,xy,grp,s,g,nc,inv_ds,nullptr,0,nullptr,nullptr);
#endif
            out[(long)i*n+j]=value;
        }
        tile[ty+k][tx]=value;
    }
    if(i0==j0) return;
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k+=8) {
        const int i=j0+ty+k,j=i0+tx;
        if(i<n && j<n) out[(long)i*n+j]=tile[tx][ty+k];
    }
}
"""
    )
    return (
        cp.RawKernel(source, "imcom_gram_d5512"),
        cp.RawKernel(source, "imcom_gram_d5512", options=("-DIMCOM_NATIVE_CACHE",)),
        GridCrossOverlap(cp, preamble, width, scale),
        native_pair_kernel(cp, preamble),
    )
