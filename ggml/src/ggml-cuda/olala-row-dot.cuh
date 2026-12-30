#pragma once

#include "common.cuh"

#include <cstdint>
#include <cstring>
#include <type_traits>

// Products of one row of weights with the f32 activations of a few tokens, by one warp of 32 threads.
// The weights are read once for all the tokens. The activations are not quantized first.
// The kernels that use it give one row to each warp and are only faster for a few tokens.

static constexpr int     OLALA_N_WARPS    = 8; // per block
static constexpr int     OLALA_N_THREADS  = OLALA_N_WARPS*WARP_SIZE;
static constexpr int64_t OLALA_MAX_TOKENS = 8;

static constexpr int OLALA_STEPS_IN_ADVANCE = 2; // see olala_add_steps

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

static __device__ __forceinline__ float olala_sum4(const float4 v) {
    return v.x + v.y + v.z + v.w;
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

// A warp does n_values values of a row per step, a lane n_x times 4 of them:
//   load(w, step, lane)  reads the weights of the lane
//   decode(lane)         converts them, once for all the tokens
//   x_offset(lane, i)    position of the activations i in the step
//   dot(x)               product of the weights with them
template <ggml_type type> struct olala_step;

template <> struct olala_step<GGML_TYPE_F32> {
    static constexpr int n_values = 4*WARP_SIZE;
    static constexpr int n_x      = 1;

    float4 v;

    __device__ __forceinline__ void load(const char * w, const int step, const int lane) {
        v = ((const float4 *) w)[step*WARP_SIZE + lane];
    }
    __device__ __forceinline__ void decode(const int) {}

    static __device__ __forceinline__ int x_offset(const int lane, const int) {
        return 4*lane;
    }
    __device__ __forceinline__ float dot(const float4 (&x)[n_x]) const {
        return olala_dot4(v, x[0]);
    }
};

template <> struct olala_step<GGML_TYPE_BF16> {
    static constexpr int n_values = 4*WARP_SIZE;
    static constexpr int n_x      = 1;

    uint32_t lo, hi;
    float4   v;

    __device__ __forceinline__ void load(const char * w, const int step, const int lane) {
        lo = olala_load_u32(w, 2*(step*WARP_SIZE + lane) + 0);
        hi = olala_load_u32(w, 2*(step*WARP_SIZE + lane) + 1);
    }
    __device__ __forceinline__ void decode(const int) {
        const uint32_t bits[4] = { lo << 16, lo & 0xffff0000u, hi << 16, hi & 0xffff0000u };
        memcpy(&v, bits, sizeof(v));
    }

    static __device__ __forceinline__ int x_offset(const int lane, const int) {
        return 4*lane;
    }
    __device__ __forceinline__ float dot(const float4 (&x)[n_x]) const {
        return olala_dot4(v, x[0]);
    }
};

template <> struct olala_step<GGML_TYPE_Q8_0> {
    static constexpr int n_values = 4*WARP_SIZE;
    static constexpr int n_x      = 1;

    uint32_t q;
    float    d;
    float4   v;

    __device__ __forceinline__ void load(const char * w, const int step, const int lane) {
        const block_q8_0 * b = (const block_q8_0 *) w + step*(n_values/QK8_0) + lane/8;
        q = olala_load_u32(b->qs, lane % 8);
        d = __half2float(b->d);
    }
    __device__ __forceinline__ void decode(const int) {
        v = make_float4((int8_t) q, (int8_t) (q >> 8), (int8_t) (q >> 16), (int8_t) (q >> 24));
    }

    static __device__ __forceinline__ int x_offset(const int lane, const int) {
        return 4*lane;
    }
    __device__ __forceinline__ float dot(const float4 (&x)[n_x]) const {
        return d*olala_dot4(v, x[0]);
    }
};

// see dequantize_row_q5_K, a lane does 4 values of the sub-blocks 2*j and 2*j + 1
template <> struct olala_step<GGML_TYPE_Q5_K> {
    static constexpr int n_values = QK_K;
    static constexpr int n_x      = 2;

    uint32_t q, h, s0, s1, s2;
    float2   d;          // scale of the scales, scale of the mins
    float4   v0, v1;
    float2   scale, min; // of both sub-blocks

    __device__ __forceinline__ void load(const char * w, const int step, const int lane) {
        const block_q5_K * b = (const block_q5_K *) w + step;
        q  = olala_load_u32(b->qs, lane);
        h  = olala_load_u32(b->qh, lane % 8);
        s0 = olala_load_u32(b->scales, 0);
        s1 = olala_load_u32(b->scales, 1);
        s2 = olala_load_u32(b->scales, 2);
        d  = __half22float2(b->dm);
    }
    __device__ __forceinline__ void decode(const int lane) {
        const int j = lane/8;
        // 6 bit scales and mins of the sub-blocks 0-3 or 4-7
        const uint32_t scales = j < 2 ? s0 & 0x3f3f3f3fu : (s2        & 0x0f0f0f0fu) | ((s0 >> 2) & 0x30303030u);
        const uint32_t mins   = j < 2 ? s1 & 0x3f3f3f3fu : ((s2 >> 4) & 0x0f0f0f0fu) | ((s1 >> 2) & 0x30303030u);
        const int      is     = 2*(j % 2);
        scale = make_float2(olala_byte(scales, is), olala_byte(scales, is + 1));
        min   = make_float2(olala_byte(mins,   is), olala_byte(mins,   is + 1));

        const uint32_t hj = h >> (2*j);
        v0 = olala_u8x4_to_float4((q        & 0x0f0f0f0fu) | ((hj & 0x01010101u) << 4));
        v1 = olala_u8x4_to_float4(((q >> 4) & 0x0f0f0f0fu) | ((hj & 0x02020202u) << 3));
    }

    static __device__ __forceinline__ int x_offset(const int lane, const int i) {
        return (lane/8)*64 + 4*(lane % 8) + 32*i;
    }
    __device__ __forceinline__ float dot(const float4 (&x)[n_x]) const {
        return d.x*(scale.x*olala_dot4(v0, x[0]) + scale.y*olala_dot4(v1, x[1]))
             - d.y*(min.x*olala_sum4(x[0]) + min.y*olala_sum4(x[1]));
    }
};

// see dequantize_row_q6_K, a lane does 4 values of the groups g and g + 2 of the half j of the block
template <> struct olala_step<GGML_TYPE_Q6_K> {
    static constexpr int n_values = QK_K;
    static constexpr int n_x      = 2;

    uint32_t q, h;
    float    d;
    float2   scale;
    float4   v0, v1;

    __device__ __forceinline__ void load(const char * w, const int step, const int lane) {
        const block_q6_K * b = (const block_q6_K *) w + step;
        const int j = lane/16, g = (lane/8) % 2, k = lane % 8;
        const int is = 8*j + 2*g + k/4;
        q     = olala_load_u32(b->ql, lane);
        h     = olala_load_u32(b->qh, 8*j + k);
        d     = __half2float(b->d);
        scale = make_float2(b->scales[is], b->scales[is + 4]);
    }
    __device__ __forceinline__ void decode(const int lane) {
        const uint32_t hg = h >> (2*((lane/8) % 2));
        v0 = olala_u8x4_to_float4((q        & 0x0f0f0f0fu) | ((hg & 0x03030303u) << 4));
        v1 = olala_u8x4_to_float4(((q >> 4) & 0x0f0f0f0fu) |  (hg & 0x30303030u));
        v0.x -= 32.0f; v0.y -= 32.0f; v0.z -= 32.0f; v0.w -= 32.0f;
        v1.x -= 32.0f; v1.y -= 32.0f; v1.z -= 32.0f; v1.w -= 32.0f;
    }

    static __device__ __forceinline__ int x_offset(const int lane, const int i) {
        return (lane/16)*128 + ((lane/8) % 2)*32 + 4*(lane % 8) + 64*i;
    }
    __device__ __forceinline__ float dot(const float4 (&x)[n_x]) const {
        return d*(scale.x*olala_dot4(v0, x[0]) + scale.y*olala_dot4(v1, x[1]));
    }
};

template <ggml_type type, bool relu_sqr>
static __device__ __forceinline__ void olala_load_x(const float * x, const int step, const int lane, float4 (&x_step)[olala_step<type>::n_x]) {
#pragma unroll
    for (int i = 0; i < olala_step<type>::n_x; ++i) {
        x_step[i] = olala_load_x4<relu_sqr>(x + step*olala_step<type>::n_values + olala_step<type>::x_offset(lane, i));
    }
}

// The reads of all the steps are sent before the first product, to not wait for the memory at each step.
template <ggml_type type, bool relu_sqr, int n_steps, int n_tokens>
static __device__ __forceinline__ void olala_add_steps(const char * w, const float * x, const int n, const int step, float (&sums)[n_tokens]) {
    constexpr bool x_in_advance = n_tokens == 1; // more of them would take too many registers
    const int lane = threadIdx.x % WARP_SIZE;

    olala_step<type> weights[n_steps];
    float4           x_step [n_steps][olala_step<type>::n_x];
#pragma unroll
    for (int i = 0; i < n_steps; ++i) {
        weights[i].load(w, step + i, lane);
        if (x_in_advance) {
            olala_load_x<type, relu_sqr>(x, step + i, lane, x_step[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < n_steps; ++i) {
        weights[i].decode(lane);
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            if (!x_in_advance) {
                olala_load_x<type, relu_sqr>(x + t*n, step + i, lane, x_step[i]);
            }
            sums[t] += weights[i].dot(x_step[i]);
        }
    }
}

template <ggml_type type, bool relu_sqr, int n_tokens>
static __device__ __forceinline__ void olala_row_dot(const char * w, const float * x, const int n, float (&sums)[n_tokens]) {
    const int n_steps = n/olala_step<type>::n_values;
    int step = 0;
    for (; step + OLALA_STEPS_IN_ADVANCE <= n_steps; step += OLALA_STEPS_IN_ADVANCE) {
        olala_add_steps<type, relu_sqr, OLALA_STEPS_IN_ADVANCE>(w, x, n, step, sums);
    }
    for (; step < n_steps; ++step) {
        olala_add_steps<type, relu_sqr, 1>(w, x, n, step, sums);
    }
}

// The activations of the token t start at x + t*n. All the lanes get the results.
template <bool relu_sqr = false, int n_tokens>
static __device__ __forceinline__ void olala_row_dot(const ggml_type type, const char * w, const float * x, const int n, float (&sums)[n_tokens]) {
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sums[t] = 0.0f;
    }
    switch (type) {
        case GGML_TYPE_F32:  olala_row_dot<GGML_TYPE_F32,  relu_sqr>(w, x, n, sums); break;
        case GGML_TYPE_BF16: olala_row_dot<GGML_TYPE_BF16, relu_sqr>(w, x, n, sums); break;
        case GGML_TYPE_Q8_0: olala_row_dot<GGML_TYPE_Q8_0, relu_sqr>(w, x, n, sums); break;
        case GGML_TYPE_Q5_K: olala_row_dot<GGML_TYPE_Q5_K, relu_sqr>(w, x, n, sums); break;
        case GGML_TYPE_Q6_K: olala_row_dot<GGML_TYPE_Q6_K, relu_sqr>(w, x, n, sums); break;
        default: break;
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        sums[t] = warp_reduce_sum(sums[t]);
    }
}

// dst[t*stride] = sums[t], the lane t does the token t
template <int n_tokens>
static __device__ __forceinline__ void olala_store_tokens(float * dst, const int stride, const float (&sums)[n_tokens]) {
    const int lane = threadIdx.x % WARP_SIZE;
    // unrolled: with a variable index, the sums would be in the scratch memory
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        if (lane == t) {
            dst[t*stride] = sums[t];
        }
    }
}

// olala_row_dot for one token
template <bool relu_sqr = false>
static __device__ __forceinline__ float olala_row_dot(const ggml_type type, const char * w, const float * x, const int n) {
    float sums[1];
    olala_row_dot<relu_sqr>(type, w, x, n, sums);
    return sums[0];
}

// calls launch(n) with n_tokens as a constant, to launch a kernel that is compiled for this number of tokens
template <typename F, int n = OLALA_MAX_TOKENS>
static void olala_launch_n_tokens(const int64_t n_tokens, const F & launch) {
    if (n_tokens == n) {
        launch(std::integral_constant<int, n>());
    } else if constexpr (n > 1) {
        olala_launch_n_tokens<F, n - 1>(n_tokens, launch);
    } else {
        GGML_ABORT("unsupported number of tokens");
    }
}
