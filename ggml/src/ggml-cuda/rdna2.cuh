#pragma once

#include "common.cuh"

// Instructions of RDNA2 that the compiler does not use by itself. The code also has to compile for the host and for the other
// GPUs, where the kernels that need them do not run.

typedef _Float16 half_t;
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

// sum + a.b, the products and the sum are done as f32
static __device__ __forceinline__ float rdna2_dot2(const half2_t a, const half2_t b, const float sum) {
#ifdef RDNA2
    return __builtin_amdgcn_fdot2(a, b, sum, false);
#else
    return sum + (float) a[0]*(float) b[0] + (float) a[1]*(float) b[1];
#endif
}

// a.b, saves the instruction that sets the sum to 0
static __device__ __forceinline__ float rdna2_dot2(const half2_t a, const half2_t b) {
#ifdef RDNA2
    float res;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(res) : "v"(__builtin_bit_cast(int, a)), "v"(__builtin_bit_cast(int, b)));
    return res;
#else
    return rdna2_dot2(a, b, 0.0f);
#endif
}

// the same if b has the same value in the whole warp
static __device__ __forceinline__ float rdna2_dot2_uniform(const half2_t a, const half2_t b) {
#ifdef RDNA2
    float res;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(res) : "v"(__builtin_bit_cast(int, a)), "s"(__builtin_bit_cast(int, b)));
    return res;
#else
    return rdna2_dot2(a, b, 0.0f);
#endif
}

// a.b for 4 signed bytes, saves the instruction that sets the sum to 0
static __device__ __forceinline__ int rdna2_dot4(const int a, const int b) {
#ifdef RDNA2
    return __builtin_amdgcn_sdot4(a, b, 0, /*clamp =*/ true); // never reached, but the form with a clamp takes a constant sum
#else
    return ggml_cuda_dp4a(a, b, 0);
#endif
}

// 1/x with an error of 1 ulp
static __device__ __forceinline__ float rdna2_rcp(const float x) {
#ifdef RDNA2
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f/x;
#endif
}

// Value of x in the given lane, for the whole warp.
// The lanes that read the same address of the shared memory are served one after the other: it is faster to read a different value
// in each lane, and to share them with this function.
template <typename T>
static __device__ __forceinline__ T rdna2_from_lane(const T x, const int lane) {
    static_assert(sizeof(T) == sizeof(int), "bad size");
#ifdef RDNA2
    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), lane));
#else
    GGML_UNUSED(lane);
    return x;
#endif
}

// value of x in the lane ^ mask, faster than __shfl_xor
template <int mask>
static __device__ __forceinline__ float rdna2_shfl_xor(const float x) {
    static_assert(mask > 0 && mask <= 16, "bad mask");
#ifdef RDNA2
    const int bits = __float_as_int(x);
    if constexpr (mask == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xfedcba98, true, false));
    } else {
        constexpr int row_xmask = 0x160;
        return __int_as_float(__builtin_amdgcn_mov_dpp(bits, row_xmask + mask, 0xf, 0xf, true));
    }
#else
    return __shfl_xor(x, mask, WARP_SIZE);
#endif
}

// hides where the value comes from: the compiler does not keep what it computes from it in registers for a whole loop
static __device__ __forceinline__ int rdna2_hide(int x) {
#ifdef RDNA2
    asm volatile("" : "+v"(x));
#endif
    return x;
}

// ptr, which has to be the same in the whole warp, but not before value is known: limits how early the compiler reads from it
template <typename T>
static __device__ __forceinline__ T * rdna2_after(T * ptr, const float value) {
#ifdef RDNA2
    asm("" : "+s"(ptr) : "v"(value));
#else
    GGML_UNUSED(value);
#endif
    return ptr;
}

// The parameters of a kernel that has a single argument, read again once value is known. The compiler reads all of them at the start,
// and what does not fit in the scalar registers takes vector registers for the whole kernel.
template <typename T>
static __device__ __forceinline__ const T & rdna2_reload_args(const T & args, const float value) {
#ifdef RDNA2
    typedef const __attribute__((address_space(4))) T * args_ptr;
    GGML_UNUSED(args);
    return *(const T *) rdna2_after((args_ptr) __builtin_amdgcn_kernarg_segment_ptr(), value);
#else
    GGML_UNUSED(value);
    return args;
#endif
}

// the loads that follow stay after this point, the registers are not enough to do all of them in advance
static __device__ __forceinline__ void rdna2_load_barrier() {
#ifdef RDNA2
    asm volatile("" ::: "memory");
#endif
}
