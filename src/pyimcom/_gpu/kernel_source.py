"""Build independent lazy CUDA kernels with a shared preamble."""


def raw_kernels(cp, preamble, source):
    """Split consecutive standalone entry points into separate translation units."""
    signature = 'extern "C" __global__ void '
    return tuple(
        cp.RawKernel(f"{preamble}\n{signature}{entry.rstrip()}\n", entry.split("(", 1)[0])
        for entry in source.split(signature)[1:]
    )


# Same coalesced 32x32 transpose for FFT, Gram and Cholesky tiles. The
# snippets use i, j after the caller defines row0, col0 and their bounds.
TILE_TRANSPOSE = r"""
#define LOAD_TILE(type, unroll, ...) \
    __shared__ type tile[32][33]; \
    _Pragma(unroll) \
    for(int k=0;k<32;k+=8) { \
        const int i=row0+threadIdx.y+k,j=col0+threadIdx.x; \
        __VA_ARGS__ \
    }
#define STORE_TRANSPOSE(...) \
    __syncthreads(); \
    _Pragma("unroll") \
    for(int k=0;k<32;k+=8) { \
        const int i=col0+threadIdx.y+k,j=row0+threadIdx.x; \
        __VA_ARGS__ \
    }
#define TILE_VALUE tile[threadIdx.y+k][threadIdx.x]
#define TRANSPOSE_VALUE tile[threadIdx.x][threadIdx.y+k]
"""
