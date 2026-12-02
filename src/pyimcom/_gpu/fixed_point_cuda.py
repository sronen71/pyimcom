"""CUDA representation shared by the IMCOM overlap and refinement kernels."""

BALANCED_RADIX256 = r"""
__device__ __forceinline__ unsigned long long balanced_digit_bits(long long q) {
    // Bias each byte with carry, then subtract its bias by flipping its sign bit.
    return (q+0x808080808080ULL)^0x808080808080ULL;
}
template<bool LeadingFirst>
__device__ __forceinline__ void store_digit_bits(signed char* out,unsigned long long bits,int stride) {
    #pragma unroll
    for(int k=0;k<6;++k) {
        const int index=LeadingFirst ? 5-k : k;
        out[index*stride]=(signed char)(bits>>(8*k));
    }
}
template<bool LeadingFirst>
__device__ __forceinline__ void store_balanced_digits(signed char* out,long long q,int stride) {
    store_digit_bits<LeadingFirst>(out,balanced_digit_bits(q),stride);
}
"""
