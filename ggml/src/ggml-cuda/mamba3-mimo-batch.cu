#include "mamba3-mimo-olala.cuh"

#include <algorithm>

// Variant of mamba3-mimo-regs.cu for longer batches, for the AMD GPUs that have v_dot2_f32_f16 but no matrix instructions (RDNA2).
//
// The state only moves once per step of NT tokens. With X the state before the step, the state of its token t is:
//   S_t = decay_t X + sum_s weight_t[s] v_s k_s^T, for the tokens s <= t of the step
// The outputs q_t S_t need the products q_t X and q_t k_s^T, not S_t. The next step starts by adding all the terms to X.
//
// A block does all the rows of the state of a head, or half of them: some heads are split to give the same work to all the cores.
//
// The operands are stored as f16 and the products are summed as f32. The state is f32, its range is much larger.

#ifdef GGML_USE_HIP

static constexpr int M3_BATCH_MIN_TOKENS = 2*NT; // mamba3-mimo-regs.cu is faster for less

// what the heads have in common for a token
struct m3_batch_token {
    half2_t bc[2*R][ND/2][WARP_SIZE]; // normalized and weighted B/C
    float   angle[N_ANG];             // rotary phase per unit of time
};

struct m3_batch_params {
    m3_params        m;
    m3_batch_token * tokens; // (n_tok)
    m3_coefs       * coefs;  // (T, H, n_seqs)
    int              n_whole; // the first heads are done by one block each, the next ones by two
};

typedef const __attribute__((address_space(4))) m3_coefs * m3_coefs_ptr; // for scalar loads

// the state of a token from the state before the step, see above
struct m3_batch_terms {
    float decay;
    float weight[NT];

    // goes to the next token, its own term has to be added
    __device__ __forceinline__ void next(const float alpha, const float beta, const int last) {
        decay *= alpha;
#pragma unroll
        for (int s = 0; s < NT; ++s) {
            weight[s] *= alpha;
        }
        weight[last] += beta;
    }

    __device__ __forceinline__ float max_weight() const {
        float res = 1e-20f;
#pragma unroll
        for (int s = 0; s < NT; ++s) {
            res = fmaxf(res, fabsf(weight[s]));
        }
        return res;
    }
};

// the values of two r or of two columns are next to each other for the dot products
struct m3_batch_shared {
    half2_t        k[NT][R][ND/2][WARP_SIZE];
    half2_t        k_next[NT][R/2][ND][WARP_SIZE]; // k with its weight in the next update of the state
    half2_t        q[NT][R/2][ND][WARP_SIZE];
    half2_t        v[NT][R/2][D_V];
    half2_t        out_w[NT][R/2][D_V];            // MIMO output weights x SiLU gate
    float          qk[NT][NT][R][R];               // weight_t[s] q_t k_s^T
    float          qx[NT][D_V];                    // q_t X with the output weights
    float2         rot[NT][N_ANG];                 // cos, sin
    m3_batch_terms terms[NT];
};

struct m3_batch_thread {
    int h, seq, tid, lane, warp;
    int ip0; // first row of the block, among the NP rows of the warp
    // a warp owns one of the 2R groups of B/C, a thread one element of x and z
    float bc_bias[ND];
    float x_scale, z_scale, out_weight;

    // to call after each barrier: the registers are not enough to keep the addresses of all the phases
    __device__ __forceinline__ void init_index() {
        tid  = rdna2_hide(threadIdx.x) & (M3_NTHREADS - 1);
        lane = tid % WARP_SIZE;
        warp = tid / WARP_SIZE;
    }
};

struct m3_batch_step {
    const m3_batch_token * tokens;
    m3_coefs_ptr           coefs;
    int64_t                tok; // first token
    int                    nt;  // number of tokens
};

// B/C of a token, which does not depend on the head but for the bias, and the coefficients of its heads
static __global__ void __launch_bounds__(M3_NTHREADS) mamba3_mimo_batch_prepare_cuda(const m3_batch_params B) {
    const m3_params & P = B.m;
    const int64_t tok  = blockIdx.x;
    const int     lane = threadIdx.x % WARP_SIZE;
    const int     warp = threadIdx.x / WARP_SIZE;

    const float * pdyn   = P.pdyn + tok*P.pdyn_s;
    const float * weight = P.norms + (warp < R ? 0 : D_QK) + lane;
    m3_batch_token & token = B.tokens[tok];

    float bc[ND], sum = 0.0f;
#pragma unroll
    for (int id = 0; id < ND; ++id) {
        bc[id] = pdyn[warp*D_QK + lane + id*WARP_SIZE];
        sum += bc[id]*bc[id];
    }
    const float scale = rsqrtf(warp_reduce_sum(sum)/D_QK + P.eps);
#pragma unroll
    for (int id = 0; id < ND; ++id) {
        bc[id] *= scale*weight[id*WARP_SIZE];
    }
#pragma unroll
    for (int i = 0; i < ND/2; ++i) {
        token.bc[warp][i][lane] = half2_t{ (half_t) bc[2*i], (half_t) bc[2*i + 1] };
    }
    if (warp == 0) {
        token.angle[lane] = tanhf(pdyn[2*N_K + lane])*3.14159265358979f;
    }

    const int64_t seq = tok / P.T;
    const int64_t t   = tok % P.T;
    for (int h = threadIdx.x; h < P.H; h += M3_NTHREADS) {
        B.coefs[(seq*P.H + h)*P.T + t] = m3_token_coefs(P, h, tok);
    }
}

static __device__ __forceinline__ m3_batch_thread m3_batch_init_thread(const m3_params & P, const int head, const int ip0) {
    m3_batch_thread th;
    th.h   = head % P.H;
    th.seq = head / P.H;
    th.ip0 = ip0;
    th.init_index();
#pragma unroll
    for (int id = 0; id < ND; ++id) {
        th.bc_bias[id] = P.bias[((int64_t) th.h*2*R + th.warp)*D_QK + th.lane + id*WARP_SIZE];
    }
    th.x_scale    = P.mxz[(int64_t) th.h*2*N_V + th.tid];
    th.z_scale    = P.mxz[(int64_t) th.h*2*N_V + N_V + th.tid];
    th.out_weight = P.mimo_o[(int64_t) th.h*N_V + th.tid];
    return th;
}

// writes one half only, the other one can belong to another thread
static __device__ __forceinline__ void m3_batch_set_half(half2_t & dst, const int i, const float x) {
    ((half_t *) &dst)[i] = (half_t) x;
}

// Writes the thread's element of v or out_w. Unlike k and q they are not normalized: an infinity would never leave the state.
static __device__ __forceinline__ void m3_batch_set_row(const m3_batch_thread & th, half2_t (&dst)[R/2][D_V], const float x) {
    constexpr float half_max = 65504.0f;
    const int r = th.tid / D_V;
    m3_batch_set_half(dst[r/2][th.tid % D_V], r % 2, fminf(fmaxf(x, -half_max), half_max));
}

// The rows of v or out_w that the warp owns, for the tokens t and t + 1: one value per lane, see m3_batch_row_lane.
static __device__ __forceinline__ half2_t m3_batch_load_rows(const m3_batch_thread & th, const half2_t (&src)[NT][R/2][D_V], const int t) {
    return src[t + th.lane/(R/2*NP)][(th.lane/NP) % (R/2)][th.warp + (th.lane % NP)*NW];
}

// lane that has the row ip of the pair j of the token t
static __device__ __forceinline__ int m3_batch_row_lane(const int t, const int j, const int ip) {
    return ((t % 2)*(R/2) + j)*NP + ip;
}

// the input state has the terms of all the previous tokens, but the next token still needs v and k of the last one
template <int n_rows>
static __device__ __forceinline__ void m3_batch_load_state(
        const m3_params & P, const m3_batch_thread & th, m3_batch_shared & S, const float weight, float (&X)[n_rows][ND], float & angle) {
    const float * s_in = P.s_in + th.seq*P.s_in_s;
#pragma unroll
    for (int ip = 0; ip < n_rows; ++ip) {
        const float * row = s_in + ((int64_t) th.h*D_V + th.warp + (th.ip0 + ip)*NW)*D_QK + th.lane;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            X[ip][id] = row[id*WARP_SIZE];
        }
    }
    angle = s_in[P.off_A + th.h*N_ANG + th.lane];

    const float * k = s_in + P.off_K + ((int64_t) th.h*R + th.warp)*D_QK + th.lane;
    const float   v = s_in[P.off_V + (int64_t) th.h*N_V + th.tid];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const bool last = t == NT - 1;
        if (th.warp < R) {
#pragma unroll
            for (int id = 0; id < ND; ++id) {
                m3_batch_set_half(S.k_next[t][th.warp/2][id][th.lane], th.warp % 2, last ? k[id*WARP_SIZE]*weight : 0.0f);
            }
        }
        m3_batch_set_row(th, S.v[t], last ? v : 0.0f);
    }
}

template <int n_rows>
static __device__ __forceinline__ void m3_batch_store_state(
        const m3_params & P, const m3_batch_thread & th, const m3_batch_shared & S, const float (&X)[n_rows][ND], const float scale,
        const float angle, const int last) {
    float * s_out = P.s_out + th.seq*P.n_embd_s;
#pragma unroll
    for (int ip = 0; ip < n_rows; ++ip) {
        float * row = s_out + ((int64_t) th.h*D_V + th.warp + (th.ip0 + ip)*NW)*D_QK + th.lane;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            row[id*WARP_SIZE] = scale*X[ip][id];
        }
    }
    if (th.ip0 > 0) {
        return; // the first block of the head writes the rest
    }
    if (th.warp < R) {
        float * k = s_out + P.off_K + ((int64_t) th.h*R + th.warp)*D_QK + th.lane;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            k[id*WARP_SIZE] = S.k[last][th.warp][id/2][th.lane][id % 2];
        }
    }
    const int r = th.tid / D_V;
    s_out[P.off_V + (int64_t) th.h*N_V + th.tid] = S.v[last][r/2][th.tid % D_V][r % 2];
    if (th.warp == 0) {
        s_out[P.off_A + th.h*N_ANG + th.lane] = angle;
    }
}

// rotary angles, the warp t does the token t
static __device__ __forceinline__ void m3_batch_angles(
        const m3_batch_thread & th, const m3_batch_step & step, m3_batch_shared & S, float & angle) {
    float own_angle = 0.0f;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < step.nt) {
            angle += step.tokens[t].angle[th.lane]*step.coefs[t].dt;
            own_angle = t == th.warp ? angle : own_angle;
        }
    }
    angle = m3_wrap(angle);
    if (th.warp < NT) {
        float2 rot;
        sincosf(m3_wrap(own_angle), &rot.y, &rot.x);
        S.rot[th.warp][th.lane] = rot;
    }
}

// adds the terms of the last step to the state
template <int n_rows>
static __device__ __forceinline__ void m3_batch_update(
        const m3_batch_thread & th, const m3_batch_shared & S, const float decay, float (&X)[n_rows][ND]) {
#pragma unroll
    for (int ip = 0; ip < n_rows; ++ip) {
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            X[ip][id] *= decay;
        }
    }
    half2_t v_rows = {};
#pragma unroll
    for (int s = 0; s < NT; ++s) {
        if (s % 2 == 0) {
            v_rows = m3_batch_load_rows(th, S.v, s);
        }
#pragma unroll
        for (int j = 0; j < R/2; ++j) {
            half2_t k[ND];
#pragma unroll
            for (int id = 0; id < ND; ++id) {
                k[id] = S.k_next[s][j][id][th.lane];
            }
#pragma unroll
            for (int ip = 0; ip < n_rows; ++ip) {
                const half2_t v = rdna2_from_lane(v_rows, m3_batch_row_lane(s, j, th.ip0 + ip));
#pragma unroll
                for (int id = 0; id < ND; ++id) {
                    X[ip][id] = rdna2_dot2(v, k[id], X[ip][id]);
                }
            }
            rdna2_load_barrier();
        }
    }
}

// computes the terms of the tokens of the step, returns those of the last one
static __device__ __forceinline__ m3_batch_terms m3_batch_step_terms(
        const m3_batch_thread & th, const m3_batch_step & step, m3_batch_shared & S, const float scale) {
    m3_batch_terms terms = { scale, {} };
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < step.nt) {
            if (t > 0) {
                terms.next(step.coefs[t].alpha, step.coefs[t].beta, t - 1);
            }
            terms.weight[t] = step.coefs[t].gamma;
        }
        if (th.tid == 0) {
            S.terms[t] = terms;
        }
    }
    return terms;
}

// k and q of the token t of the step, weight is for k_next
static __device__ __forceinline__ void m3_batch_kq(
        const m3_batch_thread & th, const m3_batch_step & step, m3_batch_shared & S, const int t, const float weight) {
    float b[ND] = {};
    if (t < step.nt) {
        const half2_t b01 = step.tokens[t].bc[th.warp][0][th.lane];
        const half2_t b23 = step.tokens[t].bc[th.warp][1][th.lane];
        const float2  rot = S.rot[t][th.lane];
        const float   b0  = (float) b01[0] + th.bc_bias[0];
        const float   b2  = (float) b23[0] + th.bc_bias[2];
        // the rotary pairs are d and d + D_QK/2 for d < D_QK/4: the columns 0 and 2 of the same thread
        b[0] = b0*rot.x - b2*rot.y;
        b[1] = (float) b01[1] + th.bc_bias[1];
        b[2] = b0*rot.y + b2*rot.x;
        b[3] = (float) b23[1] + th.bc_bias[3];
    }
    const int r = th.warp % R;
    if (th.warp < R) {
        S.k[t][r][0][th.lane] = half2_t{ (half_t) b[0], (half_t) b[1] };
        S.k[t][r][1][th.lane] = half2_t{ (half_t) b[2], (half_t) b[3] };
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            m3_batch_set_half(S.k_next[t][r/2][id][th.lane], r % 2, b[id]*weight);
        }
    } else {
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            m3_batch_set_half(S.q[t][r/2][id][th.lane], r % 2, b[id]);
        }
    }
}

// v and the output weights of the token t of the step
static __device__ __forceinline__ void m3_batch_v(
        const m3_params & P, const m3_batch_thread & th, const m3_batch_step & step, m3_batch_shared & S, const int t) {
    float v = 0.0f, out_w = 0.0f;
    if (t < step.nt) {
        const float * pstat = P.pstat + (step.tok + t)*P.pstat_s + (int64_t) th.h*(2*D_V + 3) + th.tid % D_V;
        const float   z     = pstat[0]*th.z_scale;
        v     = pstat[D_V]*th.x_scale;
        out_w = th.out_weight*z*rdna2_rcp(1.0f + __ocml_native_exp_f32(-z));
    }
    m3_batch_set_row(th, S.v[t],     v);
    m3_batch_set_row(th, S.out_w[t], out_w);
}

// q_t X with the output weights, for the row lane % n_rows of the token lane / n_rows (lane < NT*n_rows)
template <int n_rows>
static __device__ __forceinline__ float m3_batch_qx(const m3_batch_thread & th, const m3_batch_shared & S, const float (&X)[n_rows][ND]) {
    half2_t w_rows = {};
    float sums[NT*n_rows];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t % 2 == 0) {
            w_rows = m3_batch_load_rows(th, S.out_w, t);
        }
        half2_t q[R/2][ND];
#pragma unroll
        for (int j = 0; j < R/2; ++j) {
#pragma unroll
            for (int id = 0; id < ND; ++id) {
                q[j][id] = S.q[t][j][id][th.lane];
            }
        }
#pragma unroll
        for (int ip = 0; ip < n_rows; ++ip) {
            const half2_t w0 = rdna2_from_lane(w_rows, m3_batch_row_lane(t, 0, th.ip0 + ip));
            const half2_t w1 = rdna2_from_lane(w_rows, m3_batch_row_lane(t, 1, th.ip0 + ip));
            float sum = 0.0f;
#pragma unroll
            for (int id = 0; id < ND; ++id) {
                const float wq = rdna2_dot2(w1, q[1][id], rdna2_dot2_uniform(q[0][id], w0));
                sum = id == 0 ? wq*X[ip][id] : fmaf(wq, X[ip][id], sum);
            }
#ifdef RDNA2
            // makes the products of the next row wait for this sum, all of them would take too many registers
            asm volatile("" : "+v"(sum), "+v"(q[0][0]), "+v"(q[0][1]), "+v"(q[0][2]), "+v"(q[0][3]));
#endif
            sums[t*n_rows + ip] = sum;
        }
    }
    float res = m3_reduce<NT*n_rows/2>(sums, th.lane);
    if constexpr (NT*n_rows < WARP_SIZE) {
        res += rdna2_shfl_xor<NT*n_rows>(res);
    }
    return res;
}

// Token t and token s <= t of the product i of a half of the warps. There are 10 of these pairs: the first half does t = 3 and
// t = 0, the second one t = 2 and t = 1.
struct m3_batch_pair {
    int t, s;

    __device__ __forceinline__ m3_batch_pair(const int half, const int i) {
        const int t_max = NT - 1 - half;
        t = i <= t_max ? t_max : half;
        s = i <= t_max ? i     : i - t_max - 1;
    }
};

// weight_t[s] q_t k_s^T, a warp does the row r of its pairs
static __device__ __forceinline__ void m3_batch_qk(const m3_batch_thread & th, m3_batch_shared & S) {
    constexpr int n_pairs = NT*(NT + 1)/2/2;
    const int half = th.warp / R;
    const int r    = th.warp % R;

    float sums[WARP_SIZE] = {};
#pragma unroll
    for (int i = 0; i < n_pairs; ++i) {
        const m3_batch_pair pair(half, i);
        half2_t q[ND/2];
#pragma unroll
        for (int id = 0; id < ND; id += 2) {
            const half2_t a = S.q[pair.t][r/2][id + 0][th.lane];
            const half2_t b = S.q[pair.t][r/2][id + 1][th.lane];
            q[id/2] = r % 2 ? half2_t{ a[1], b[1] } : half2_t{ a[0], b[0] };
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const auto & k = S.k[pair.s][j];
            sums[i*R + j] = rdna2_dot2(q[1], k[1][th.lane], rdna2_dot2(q[0], k[0][th.lane]));
        }
        rdna2_load_barrier();
    }
    const float sum = m3_reduce<WARP_SIZE/2>(sums, th.lane);
    if (th.lane < n_pairs*R) {
        const m3_batch_pair pair(half, th.lane/R);
        S.qk[pair.t][pair.s][r][th.lane % R] = sum*S.terms[pair.t].weight[pair.s];
    }
}

// output of the row tid % D_V of the token tid / D_V: q_t S_t and the D skip
static __device__ __forceinline__ float m3_batch_output(const m3_batch_thread & th, const m3_batch_shared & S, const float d_skip) {
    const int t = th.tid / D_V, p = th.tid % D_V; // t is the same for the whole warp

    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        sum[r] = d_skip*(float) S.v[t][r/2][p][r % 2];
    }
    // one value per lane, for two s each
    const int   lane_s = th.lane/(R*R), lane_r = (th.lane/R) % R, lane_j = th.lane % R;
    const float qk0    = S.qk[t][lane_s + 0][lane_r][lane_j];
    const float qk1    = S.qk[t][lane_s + 2][lane_r][lane_j];
#pragma unroll
    for (int s = 0; s < NT; ++s) {
        if (s <= t) {
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const float v = S.v[s][j/2][p][j % 2];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    sum[r] += rdna2_from_lane(s < 2 ? qk0 : qk1, ((s % 2)*R + r)*R + j)*v;
                }
            }
        }
    }
    float out = S.terms[t].decay*S.qx[t][p];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        out += (float) S.out_w[t][r/2][p][r % 2]*sum[r];
    }
    return out;
}

// a block with n_rows rows of the state per warp
template <int n_rows>
static __device__ __forceinline__ void m3_batch_run(const m3_batch_params & B, m3_batch_shared & S, const int head, const int ip0) {
    const m3_params & P = B.m;

    m3_batch_thread th = m3_batch_init_thread(P, head, ip0);
    const float d_skip = P.misc[P.H + th.h];

    m3_batch_step step;
    step.coefs = (m3_coefs_ptr) (B.coefs + ((int64_t) th.seq*P.H + th.h)*P.T);

    m3_batch_terms terms = { 1.0f, {} };
    terms.next(step.coefs[0].alpha, step.coefs[0].beta, NT - 1);

    // The state is scale*X. The weights of an update are divided by the largest one, which becomes the scale: they fit in f16.
    float scale = terms.max_weight();
    float X[n_rows][ND], angle;
    m3_batch_load_state(P, th, S, terms.weight[NT - 1]/scale, X, angle);

    for (int t0 = 0; t0 < P.T; t0 += NT) {
        step.tok    = (int64_t) th.seq*P.T + t0;
        step.tokens = B.tokens + step.tok;
        step.nt     = min(NT, P.T - t0);

        th.init_index();
        m3_batch_angles(th, step, S, angle);
        __syncthreads();

        th.init_index();
        m3_batch_update(th, S, terms.decay/scale, X);
        __syncthreads();

        th.init_index();
        terms = m3_batch_step_terms(th, step, S, scale);
        if (t0 + NT < P.T) {
            terms.next(step.coefs[NT].alpha, step.coefs[NT].beta, NT - 1);
        }
        scale = terms.max_weight();
        const float inv_scale = 1.0f/scale;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            m3_batch_kq(th, step, S, t, terms.weight[t]*inv_scale);
            m3_batch_v(P, th, step, S, t);
        }
        __syncthreads();

        th.init_index();
        m3_batch_qk(th, S);
        const float qx = m3_batch_qx(th, S, X);
        if (th.lane < NT*n_rows) {
            S.qx[th.lane/n_rows][th.warp + (th.ip0 + th.lane % n_rows)*NW] = qx;
        }
        __syncthreads();

        th.init_index();
        const int t  = th.tid / D_V;
        const int ip = th.tid % D_V / NW;
        if (t < step.nt && ip >= th.ip0 && ip < th.ip0 + n_rows) {
            P.y[((step.tok + t)*P.H + th.h)*D_V + th.tid % D_V] = m3_batch_output(th, S, d_skip);
        }
        step.coefs += NT;
    }
    __syncthreads();

    th.init_index();
    m3_batch_update(th, S, terms.decay/scale, X);
    m3_batch_store_state(P, th, S, X, scale, angle, step.nt - 1);
}

// without the limit the compiler takes more registers, and fewer blocks run at the same time
static __global__ void __launch_bounds__(M3_NTHREADS) __attribute__((amdgpu_num_vgpr(128))) mamba3_mimo_batch_cuda(const m3_batch_params B) {
    __shared__ m3_batch_shared S;
    const int block = blockIdx.x;
    if (block < B.n_whole) {
        m3_batch_run<NP>(B, S, block, 0);
    } else {
        const int half = block - B.n_whole;
        m3_batch_run<NP/2>(B, S, B.n_whole + half/2, (half % 2)*(NP/2));
    }
}

// Splits just enough heads to have a multiple of the number of cores: the last ones would leave most of the GPU waiting.
static int m3_batch_n_whole(const int n_heads, const int n_cores) {
    const int n_blocks = (n_heads + n_cores - 1)/n_cores*n_cores;
    return std::max(0, 2*n_heads - n_blocks);
}

bool ggml_cuda_mamba3_mimo_batch(ggml_backend_cuda_context & ctx, const m3_params & P) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA2(cc) || !m3_is_olala(P) || P.T < M3_BATCH_MIN_TOKENS) {
        return false;
    }
    // the two blocks of a split head read the same k, v and angles, see ggml_cuda_try_mamba3_cache_fusion
    GGML_ASSERT(P.s_in != P.s_out && "only the kernels for one token can update the state in place");

    const int64_t n_tok   = (int64_t) P.T*P.n_seqs;
    const int     n_heads = P.H*P.n_seqs;
    const int     n_whole = m3_batch_n_whole(n_heads, ggml_cuda_info().devices[ctx.device].nsm);
    cudaStream_t  stream  = ctx.stream();

    ggml_cuda_pool_alloc<m3_batch_token> tokens(ctx.pool(), n_tok);
    ggml_cuda_pool_alloc<m3_coefs>       coefs (ctx.pool(), n_tok*P.H);
    const m3_batch_params B = { P, tokens.get(), coefs.get(), n_whole };

    mamba3_mimo_batch_prepare_cuda<<<n_tok, M3_NTHREADS, 0, stream>>>(B);
    mamba3_mimo_batch_cuda<<<n_whole + 2*(n_heads - n_whole), M3_NTHREADS, 0, stream>>>(B);
    return true;
}

#else

bool ggml_cuda_mamba3_mimo_batch(ggml_backend_cuda_context & ctx, const m3_params & P) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(P);
    return false;
}

#endif // GGML_USE_HIP
