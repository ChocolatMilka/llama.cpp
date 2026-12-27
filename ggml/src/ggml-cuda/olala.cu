#include "olala.cuh"

// semantic reference: ggml_compute_forward_olala_tpa_prep and ggml_compute_forward_olala_diff_gate (ggml/src/ggml-cpu/ops.cpp)

#define OLALA_PREP_NTHREADS 128
#define OLALA_PREP_MAX_SUMS 8 // K and the q heads of one kv head

struct olala_prep_params {
    const float   * proj;    // (n_proj, T)
    const float   * prev;    // K and V of the token before the ubatch, (2*Hn*Dh, n_seqs)
    const int32_t * pos;
    const float   * q_norm;
    const float   * k_norm;
    const float   * scaler;
    float         * out;
    int     H, Hn, R, Dh, Hs, n_seqs;
    int64_t T, n_proj, prev_stride;
    float   eps, window, gate_bias;
};

// offsets of the projections of a token: [ Q | A_k | A_v | B_k | B_v | shift_k | shift_v | lambda | gate ]
struct olala_prep_offsets {
    int64_t a_k, a_v, b_k, b_v, shift_k, shift_v, lambda, gate;

    __device__ __forceinline__ olala_prep_offsets(const olala_prep_params & P) {
        a_k     = (int64_t) P.H*P.Dh;
        a_v     = a_k     + P.Hn*P.R;
        b_k     = a_v     + P.Hn*P.R;
        b_v     = b_k     + P.R*P.Dh;
        shift_k = b_v     + P.R*P.Dh;
        shift_v = shift_k + P.Hn;
        lambda  = shift_v + P.Hn;
        gate    = lambda  + P.Hn;
    }
};

static __device__ __forceinline__ float olala_sigmoid(const float x) {
    return 1.0f/(1.0f + expf(-x));
}

// element d of the head hn, from its rank R factors
static __device__ __forceinline__ float olala_expand(
        const olala_prep_params & P, const float * proj, const int64_t offs_a, const int64_t offs_b, const int hn, const int d) {
    const float * a = proj + offs_a + hn*P.R;
    const float * b = proj + offs_b + d;
    float sum = 0.0f;
    for (int r = 0; r < P.R; ++r) {
        sum += b[r*P.Dh]*a[r];
    }
    return sum*(1.0f/P.R);
}

// one block per (kv head, token), with the q heads of the kv head
static __global__ void __launch_bounds__(OLALA_PREP_NTHREADS) olala_tpa_prep_cuda(const olala_prep_params P) {
    constexpr int nth = OLALA_PREP_NTHREADS;
    constexpr int nw  = nth/WARP_SIZE;

    const int     hn   = blockIdx.x;
    const int64_t t    = blockIdx.y;
    const int     tid  = threadIdx.x;
    const int     lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;

    const int H = P.H, Hn = P.Hn, Dh = P.Dh;
    const int n_q = H/Hn; // q heads per kv head

    const olala_prep_offsets offs(P);
    const float * proj = P.proj + t*P.n_proj;

    // output: [ Q | K | V | lambda | gate ] for all the tokens, then the K and V of the last token of each sequence
    float * out_q      = P.out;
    float * out_k      = out_q      + P.T*H*Dh;
    float * out_v      = out_k      + P.T*Hn*Dh;
    float * out_lambda = out_v      + P.T*Hn*Dh;
    float * out_gate   = out_lambda + P.T*Hn;
    float * out_last   = out_gate   + P.T*P.Hs*Dh;
    out_q      += t*H*Dh;
    out_k      += (t*Hn + hn)*Dh;
    out_v      += (t*Hn + hn)*Dh;
    out_lambda += t*Hn;
    out_gate   += t*P.Hs*Dh;

    const int64_t n_seq_tokens = P.T/P.n_seqs;
    const int64_t seq          = t / n_seq_tokens;
    const int64_t t_seq        = t % n_seq_tokens;

    __shared__ float sums[OLALA_PREP_MAX_SUMS][nw];

    // token shift: mix K and V with those of the previous token, which has no effect at position 0
    const float   mask    = P.pos[t] > 0 ? 1.0f : 0.0f;
    const float   shift_k = olala_sigmoid(proj[offs.shift_k + hn])*mask;
    const float   shift_v = olala_sigmoid(proj[offs.shift_v + hn])*mask;
    const float * prev_k  = P.prev + seq*P.prev_stride + hn*Dh;
    const float * prev_v  = prev_k + Hn*Dh;

    float sum_k = 0.0f;
    for (int d = tid; d < Dh; d += nth) {
        const float k  = olala_expand(P, proj, offs.a_k, offs.b_k, hn, d);
        const float v  = olala_expand(P, proj, offs.a_v, offs.b_v, hn, d);
        const float kp = t_seq == 0 ? prev_k[d] : olala_expand(P, proj - P.n_proj, offs.a_k, offs.b_k, hn, d);
        const float vp = t_seq == 0 ? prev_v[d] : olala_expand(P, proj - P.n_proj, offs.a_v, offs.b_v, hn, d);

        out_k[d] = kp*shift_k + k*(1.0f - shift_k);
        out_v[d] = vp*shift_v + v*(1.0f - shift_v);
        sum_k += out_k[d]*out_k[d];

        if (t_seq == n_seq_tokens - 1) {
            out_last[(seq*2*Hn      + hn)*Dh + d] = k;
            out_last[(seq*2*Hn + Hn + hn)*Dh + d] = v;
        }
    }

    // rms norms of K and of the q heads
    sum_k = warp_reduce_sum(sum_k);
    if (lane == 0) {
        sums[0][warp] = sum_k;
    }
    for (int i = 0; i < n_q; ++i) {
        const float * q = proj + (hn*n_q + i)*Dh;
        float sum_q = 0.0f;
        for (int d = tid; d < Dh; d += nth) {
            sum_q += q[d]*q[d];
        }
        sum_q = warp_reduce_sum(sum_q);
        if (lane == 0) {
            sums[1 + i][warp] = sum_q;
        }
    }
    __syncthreads();
    const auto rms_scale = [&](const int i) -> float {
        float sum = 0.0f;
        for (int w = 0; w < nw; ++w) {
            sum += sums[i][w];
        }
        return rsqrtf(sum/Dh + P.eps);
    };

    const float scale_k = rms_scale(0);
    for (int d = tid; d < Dh; d += nth) {
        out_k[d] *= scale_k*P.k_norm[d];
    }

    // the scalable softmax is applied to Q
    const float log_pos = logf(fminf(fmaxf((float) P.pos[t] + 1.0f, 1.0f), P.window));
    for (int i = 0; i < n_q; ++i) {
        const int   h       = hn*n_q + i;
        const float scale_q = rms_scale(1 + i)*log_pos*P.scaler[h];
        for (int d = tid; d < Dh; d += nth) {
            out_q[h*Dh + d] = proj[h*Dh + d]*scale_q*P.q_norm[d];
        }
    }

    if (tid == 0) {
        out_lambda[hn] = olala_sigmoid(proj[offs.lambda + hn]);
    }

    // SiLU gate, shared by the blocks of the token
    for (int i = hn*nth + tid; i < P.Hs*Dh; i += Hn*nth) {
        const float g = proj[offs.gate + i] + P.gate_bias;
        out_gate[i] = g*olala_sigmoid(g);
    }
}

bool ggml_cuda_olala_tpa_prep_supported(const ggml_tensor * op) {
    const int  H        = ggml_get_op_params_i32(op, 0);
    const int  Hn       = ggml_get_op_params_i32(op, 1);
    const bool factored = ggml_get_op_params_i32(op, 9) != 0;
    return !factored && H % Hn == 0 && H/Hn < OLALA_PREP_MAX_SUMS;
}

void ggml_cuda_op_olala_tpa_prep(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * proj = dst->src[0];
    const ggml_tensor * prev = dst->src[1];

    olala_prep_params P;
    P.proj   = (const float   *) proj->data;
    P.prev   = (const float   *) prev->data;
    P.pos    = (const int32_t *) dst->src[2]->data;
    P.q_norm = (const float   *) dst->src[3]->data;
    P.k_norm = (const float   *) dst->src[4]->data;
    P.scaler = (const float   *) dst->src[5]->data;
    P.out    = (float *) dst->data;
    P.H      = ggml_get_op_params_i32(dst, 0);
    P.Hn     = ggml_get_op_params_i32(dst, 1);
    P.R      = ggml_get_op_params_i32(dst, 2);
    P.Dh     = ggml_get_op_params_i32(dst, 3);
    P.Hs     = ggml_get_op_params_i32(dst, 4);
    P.n_seqs = ggml_get_op_params_i32(dst, 5);
    P.T      = proj->ne[1];
    P.n_proj = proj->ne[0];
    P.prev_stride = prev->nb[1]/sizeof(float);
    P.eps         = ggml_get_op_params_f32(dst, 6);
    P.window      = ggml_get_op_params_f32(dst, 7);
    P.gate_bias   = ggml_get_op_params_f32(dst, 8);

    olala_tpa_prep_cuda<<<dim3(P.Hn, P.T), OLALA_PREP_NTHREADS, 0, ctx.stream()>>>(P);
}

// (signal - lambda*noise)*gate, the last head of each kv group is the noise
static __global__ void olala_diff_gate_cuda(
        const float * __restrict__ attn, const float * __restrict__ lambda, const float * __restrict__ gate, float * __restrict__ dst,
        const int Dh, const int H, const int Hn, const int64_t lambda_stride, const int64_t gate_stride, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int     Hs       = H - Hn;
    const int     n_signal = Hs/Hn; // per kv head
    const int64_t t        = i / (Hs*Dh);
    const int     j        = i % (Hs*Dh);
    const int     hs       = j / Dh;
    const int     hn       = hs / n_signal;

    const float * group  = attn + (t*H + hn*(n_signal + 1))*Dh + j % Dh;
    const float   signal = group[(hs % n_signal)*Dh];
    const float   noise  = group[n_signal*Dh];
    dst[i] = (signal - noise*lambda[t*lambda_stride + hn])*gate[t*gate_stride + j];
}

void ggml_cuda_op_olala_diff_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * attn   = dst->src[0];
    const ggml_tensor * lambda = dst->src[1];
    const ggml_tensor * gate   = dst->src[2];

    constexpr int nth = 256;
    const int64_t n   = ggml_nelements(dst);
    olala_diff_gate_cuda<<<(n + nth - 1)/nth, nth, 0, ctx.stream()>>>(
        (const float *) attn->data, (const float *) lambda->data, (const float *) gate->data, (float *) dst->data,
        attn->ne[0], attn->ne[1], lambda->ne[0], lambda->nb[1]/sizeof(float), gate->nb[1]/sizeof(float), n);
}
