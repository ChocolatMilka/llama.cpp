#pragma once

#include "common.cuh"

#include <cstdint>
#include <cstring>

// Product of one row of weights with f32 activations, by one warp of 32 threads. The activations are not quantized first.
// The kernels that use it give one row to each warp and are only faster for a few tokens.

static constexpr int     OLALA_N_WARPS    = 8; // per block
static constexpr int     OLALA_N_THREADS  = OLALA_N_WARPS*WARP_SIZE;
static constexpr int64_t OLALA_MAX_TOKENS = 8;

struct olala_matrix {
    const char * data = nullptr;
    int64_t      nb1  = 0;
    int64_t      nb2  = 0;
    ggml_type    type = GGML_TYPE_COUNT;
    int          n_cols = 0;
    int          n_rows = 0;

    olala_matrix() = default;
    olala_matrix(const ggml_tensor * t) :
        data((const char *) t->data), nb1(t->nb[1]), nb2(t->nb[2]), type(t->type), n_cols(t->ne[0]), n_rows(t->ne[1]) {}

    __device__ __forceinline__ const char * row(const int64_t i, const int64_t slice = 0) const {
        return data + slice*nb2 + i*nb1;
    }
};

static inline bool olala_row_dot_supported(const ggml_tensor * w) {
    switch (w->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
            return w->ne[0] % (4*WARP_SIZE) == 0;
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

static __device__ __forceinline__ bool olala_is_first_lane() {
    return threadIdx.x % WARP_SIZE == 0;
}

// the quantized blocks are not aligned to 4 bytes
static __device__ __forceinline__ uint32_t olala_load_u32(const void * ptr, const int i) {
    uint32_t v;
    memcpy(&v, (const char *) ptr + 4*i, sizeof(v));
    return v;
}

// 4 consecutive activations
template <bool relu_sqr>
static __device__ __forceinline__ float4 olala_load_x4(const float * x) {
    float4 v = *(const float4 *) x;
    if constexpr (relu_sqr) {
        v.x = v.x > 0.0f ? v.x*v.x : 0.0f;
        v.y = v.y > 0.0f ? v.y*v.y : 0.0f;
        v.z = v.z > 0.0f ? v.z*v.z : 0.0f;
        v.w = v.w > 0.0f ? v.w*v.w : 0.0f;
    }
    return v;
}

static __device__ __forceinline__ float olala_dot4(const float4 a, const float4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}

static __device__ __forceinline__ float4 olala_u8x4_to_float4(const uint32_t v) {
    return make_float4(v & 0xffu, (v >> 8) & 0xffu, (v >> 16) & 0xffu, v >> 24);
}

static __device__ __forceinline__ float olala_byte(const uint32_t v, const int i) {
    return (v >> (8*i)) & 0xffu;
}

template <bool relu_sqr>
static __device__ __forceinline__ float olala_row_dot_f32(const float * w, const float * x, const int n, const int lane) {
    float sum = 0.0f;
    for (int i = 4*lane; i < n; i += 4*WARP_SIZE) {
        sum += olala_dot4(*(const float4 *) (w + i), olala_load_x4<relu_sqr>(x + i));
    }
    return sum;
}

template <bool relu_sqr>
static __device__ __forceinline__ float olala_row_dot_bf16(const char * w, const float * x, const int n, const int lane) {
    float sum = 0.0f;
    for (int i = 4*lane; i < n; i += 4*WARP_SIZE) {
        const uint32_t lo = olala_load_u32(w, i/2 + 0);
        const uint32_t hi = olala_load_u32(w, i/2 + 1);
        const uint32_t bits[4] = { lo << 16, lo & 0xffff0000u, hi << 16, hi & 0xffff0000u };
        float4 v;
        memcpy(&v, bits, sizeof(v));
        sum += olala_dot4(v, olala_load_x4<relu_sqr>(x + i));
    }
    return sum;
}

template <bool relu_sqr>
static __device__ __forceinline__ float olala_row_dot_q8_0(const block_q8_0 * w, const float * x, const int n, const int lane) {
    const int k = lane % 8;
    float sum = 0.0f;
    for (int ib = lane/8; ib < n/QK8_0; ib += WARP_SIZE/8) {
        const uint32_t q  = olala_load_u32(w[ib].qs, k);
        const float4   qf = make_float4((int8_t) q, (int8_t) (q >> 8), (int8_t) (q >> 16), (int8_t) (q >> 24));
        sum += __half2float(w[ib].d)*olala_dot4(qf, olala_load_x4<relu_sqr>(x + ib*QK8_0 + 4*k));
    }
    return sum;
}

// see dequantize_row_q5_K, a lane does 4 values of the sub-blocks 2*j and 2*j + 1
template <bool relu_sqr>
static __device__ __forceinline__ float olala_row_dot_q5_K(const block_q5_K * w, const float * x, const int n, const int lane) {
    const int j = lane/8, k = lane % 8;
    float sum = 0.0f;
    for (int ib = 0; ib < n/QK_K; ++ib) {
        const uint32_t q  = olala_load_u32(w[ib].qs, lane);
        const uint32_t h  = olala_load_u32(w[ib].qh, k) >> (2*j);
        const uint32_t s0 = olala_load_u32(w[ib].scales, 0);
        const uint32_t s1 = olala_load_u32(w[ib].scales, 1);
        const uint32_t s2 = olala_load_u32(w[ib].scales, 2);
        const float2   d  = __half22float2(w[ib].dm); // scale of the scales, scale of the mins

        // 6 bit scales and mins of the sub-blocks 0-3 or 4-7
        const uint32_t scales = j < 2 ? s0 & 0x3f3f3f3fu : (s2        & 0x0f0f0f0fu) | ((s0 >> 2) & 0x30303030u);
        const uint32_t mins   = j < 2 ? s1 & 0x3f3f3f3fu : ((s2 >> 4) & 0x0f0f0f0fu) | ((s1 >> 2) & 0x30303030u);

        const float4 q0 = olala_u8x4_to_float4((q        & 0x0f0f0f0fu) | ((h & 0x01010101u) << 4));
        const float4 q1 = olala_u8x4_to_float4(((q >> 4) & 0x0f0f0f0fu) | ((h & 0x02020202u) << 3));
        const float4 x0 = olala_load_x4<relu_sqr>(x + ib*QK_K + j*64 +  0 + 4*k);
        const float4 x1 = olala_load_x4<relu_sqr>(x + ib*QK_K + j*64 + 32 + 4*k);

        const int is = 2*(j % 2);
        sum += d.x*(olala_byte(scales, is)*olala_dot4(q0, x0) + olala_byte(scales, is + 1)*olala_dot4(q1, x1));
        sum -= d.y*(olala_byte(mins, is)*(x0.x + x0.y + x0.z + x0.w) + olala_byte(mins, is + 1)*(x1.x + x1.y + x1.z + x1.w));
    }
    return sum;
}

// see dequantize_row_q6_K, a lane does 4 values of the groups g and g + 2 of the half j of the block
template <bool relu_sqr>
static __device__ __forceinline__ float olala_row_dot_q6_K(const block_q6_K * w, const float * x, const int n, const int lane) {
    const int j = lane/16, g = (lane/8) % 2, k = lane % 8;
    float sum = 0.0f;
    for (int ib = 0; ib < n/QK_K; ++ib) {
        const uint32_t q = olala_load_u32(w[ib].ql, lane);
        const uint32_t h = olala_load_u32(w[ib].qh, 8*j + k) >> (2*g);

        float4 q0 = olala_u8x4_to_float4((q        & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4));
        float4 q1 = olala_u8x4_to_float4(((q >> 4) & 0x0f0f0f0fu) |  (h & 0x30303030u));
        const float4 x0 = olala_load_x4<relu_sqr>(x + ib*QK_K + j*128 + g*32 +  0 + 4*k);
        const float4 x1 = olala_load_x4<relu_sqr>(x + ib*QK_K + j*128 + g*32 + 64 + 4*k);
        q0.x -= 32.0f; q0.y -= 32.0f; q0.z -= 32.0f; q0.w -= 32.0f;
        q1.x -= 32.0f; q1.y -= 32.0f; q1.z -= 32.0f; q1.w -= 32.0f;

        const int is = 8*j + 2*g + k/4;
        sum += __half2float(w[ib].d)*((float) w[ib].scales[is]*olala_dot4(q0, x0) + (float) w[ib].scales[is + 4]*olala_dot4(q1, x1));
    }
    return sum;
}

// returns the result on all the lanes
template <bool relu_sqr = false>
static __device__ __forceinline__ float olala_row_dot(const ggml_type type, const char * w, const float * x, const int n) {
    const int lane = threadIdx.x % WARP_SIZE;
    float sum = 0.0f;
    switch (type) {
        case GGML_TYPE_F32:  sum = olala_row_dot_f32 <relu_sqr>((const float *)      w, x, n, lane); break;
        case GGML_TYPE_BF16: sum = olala_row_dot_bf16<relu_sqr>(                     w, x, n, lane); break;
        case GGML_TYPE_Q8_0: sum = olala_row_dot_q8_0<relu_sqr>((const block_q8_0 *) w, x, n, lane); break;
        case GGML_TYPE_Q5_K: sum = olala_row_dot_q5_K<relu_sqr>((const block_q5_K *) w, x, n, lane); break;
        case GGML_TYPE_Q6_K: sum = olala_row_dot_q6_K<relu_sqr>((const block_q6_K *) w, x, n, lane); break;
        default: break;
    }
    return warp_reduce_sum(sum);
}
