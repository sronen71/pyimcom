"""Apply IMCOM weights on the device and transfer only coadd reductions."""

from functools import cache

import numpy as np


@cache
def _reduce_products(cp, layers):
    return cp.RawKernel(
        r"""
extern "C" __global__ void imcom_reduce_weights(const float* weights,const float* data,
    const int* edge,const double* fade,const int* columns,int n,int nt,int ne,int side,double* out) {
    const int row=blockIdx.x, lane=threadIdx.x&31, e=blockIdx.y*4+(threadIdx.x>>5);
    if(e>=ne) return;
    const int position=columns?columns[row]:row;
    const double a=fade[position/side], b=fade[position%side];
    const float* w=weights+(long)row*n;
    double product[NF]={};
    double mass=0.;
    for(int t=0;t<nt;++t){
        const int p=t*(ne+1)+e, end=edge[p+1];
        for(int i=edge[p]+lane;i<end;i+=32){
            // Match the two in-place FP32 taper multiplications.
            const float u=(float)((double)((float)((double)w[i]*a))*b);
            mass+=u;
            #pragma unroll
            for(int k=0;k<NF;++k) product[k]+=(double)u*(double)data[(long)k*n+i];
        }
    }
    for(int j=16;j>0;j/=2){
        mass+=__shfl_down_sync(0xffffffff,mass,j);
        #pragma unroll
        for(int k=0;k<NF;++k) product[k]+=__shfl_down_sync(0xffffffff,product[k],j);
    }
    if(lane==0){
        double* p=out+((long)row*ne+e)*(NF+1);
        p[0]=mass;
        #pragma unroll
        for(int k=0;k<NF;++k) p[k+1]=product[k];
    }
}
""",
        "imcom_reduce_weights",
        options=(f"-DNF={layers}",),
    )


def exposure_products(cp, weights, data, segments, fade, side, *, columns=None):
    """Compute per-exposure mass and layer contributions in the stamp order."""
    m, n = weights.shape
    nt, edges = segments.shape
    ne, layers = edges - 1, len(data)
    products = cp.empty((m, ne, layers + 1), dtype=cp.float64)
    if m:
        _reduce_products(cp, layers)(
            (m, (ne + 3) // 4),
            (128,),
            (
                weights,
                data,
                segments,
                fade,
                np.uintp(0) if columns is None else columns,
                np.int32(n),
                np.int32(nt),
                np.int32(ne),
                np.int32(side),
                products,
            ),
        )
    return products
