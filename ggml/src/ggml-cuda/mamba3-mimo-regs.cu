#include "mamba3-mimo-common.cuh"

// Variant of the serial kernel of mamba3-mimo.cu for AMD GPUs, with the shape of Olala only.
//
// The state stays in registers, spread over the threads of the block: a warp owns NP rows and a lane ND columns.
// It is kept without the term of the last token, S_t = X_t + gamma_t v_t k_t^T, which leaves one rank R update per token:
//   X_t     = alpha_t X_(t-1) + (alpha_t gamma_(t-1) + beta_t) v_(t-1) k_(t-1)^T
//   q_t S_t = q_t X_t + gamma_t (q_t k_t^T) v_t
// The operands of NT tokens are built in parallel, then the state goes through these tokens in order.

#ifdef GGML_USE_HIP

static constexpr int D_QK  = 128;
static constexpr int D_V   = 64;
static constexpr int R     = 4;
static constexpr int NT    = 4; // tokens per step
static constexpr int N_ANG = D_QK/4;
static constexpr int NW    = M3_NTHREADS/WARP_SIZE;
static constexpr int NP    = D_V/NW;
static constexpr int ND    = D_QK/WARP_SIZE;
static constexpr int N_K   = R*D_QK;
static constexpr int N_V   = R*D_V;

static_assert(NW == 2*R && N_V == M3_NTHREADS && N_ANG == WARP_SIZE && NT*NP == WARP_SIZE, "bad thread layout");

struct m3_regs_shared {
    float k[NT + 1][N_K]; // ring buffer, see m3_regs_slot
    float v[NT + 1][N_V];
    float q[NT][N_K];
    float out_w[NT][N_V]; // MIMO output weights x SiLU gate
    float qk[NT][R][R];
    float y[NT][D_V];
    float cos[NT][N_ANG];
    float sin[NT][N_ANG];
    float delta[NT][N_ANG];
    float angle[N_ANG];
    m3_coefs coefs[NT];
};

struct m3_regs_thread {
    int h, seq, tid, lane, warp;
    // a warp owns one of the 2R groups of B/C, a thread one element of x and z
    float bc_weight[ND], bc_bias[ND];
    float x_scale, z_scale, out_weight;
};

struct m3_regs_step {
    int64_t tok; // first token
    int     nt;  // number of tokens
    int     prev;
};

// slot of the token t of the step in the ring buffer, the slot of t = -1 has the last token of the previous step
static __device__ __forceinline__ int m3_regs_slot(const m3_regs_step & step, const int t) {
    return (step.prev + 1 + t) % (NT + 1);
}

// sums over the lanes of 2*n different values with a butterfly: returns the sum of x[i] with i = (lane/stride) % (2*n)
template <int n, int stride = 1>
static __device__ __forceinline__ float m3_regs_reduce(float * x, const int lane) {
    if constexpr (n == 0) {
        return x[0];
    } else {
        const bool hi = lane & (n*stride);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float keep = hi ? x[i + n] : x[i];
            const float send = hi ? x[i]     : x[i + n];
            x[i] = keep + __shfl_xor(send, n*stride, WARP_SIZE);
        }
        return m3_regs_reduce<n/2, stride>(x, lane);
    }
}

static __device__ __forceinline__ m3_regs_thread m3_regs_init_thread(const m3_params & P) {
    m3_regs_thread th;
    th.h    = blockIdx.x;
    th.seq  = blockIdx.y;
    th.tid  = threadIdx.x;
    th.lane = th.tid % WARP_SIZE;
    th.warp = th.tid / WARP_SIZE;
#pragma unroll
    for (int id = 0; id < ND; ++id) {
        const int d = th.lane + id*WARP_SIZE;
        th.bc_weight[id] = P.norms[(th.warp < R ? 0 : D_QK) + d];
        th.bc_bias[id]   = P.bias[((int64_t) th.h*2*R + th.warp)*D_QK + d];
    }
    th.x_scale    = P.mxz[(int64_t) th.h*2*N_V + th.tid];
    th.z_scale    = P.mxz[(int64_t) th.h*2*N_V + N_V + th.tid];
    th.out_weight = P.mimo_o[(int64_t) th.h*N_V + th.tid];
    return th;
}

static __device__ __forceinline__ void m3_regs_load_state(
        const m3_params & P, const m3_regs_thread & th, m3_regs_shared & S, float (&X)[NP][ND]) {
    const float * s_in = P.s_in + th.seq*P.s_in_s;
#pragma unroll
    for (int ip = 0; ip < NP; ++ip) {
        const float * row = s_in + ((int64_t) th.h*D_V + th.warp + ip*NW)*D_QK + th.lane;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            X[ip][id] = row[id*WARP_SIZE];
        }
    }
    for (int j = th.tid; j < N_K; j += M3_NTHREADS) {
        S.k[0][j] = s_in[P.off_K + (int64_t) th.h*N_K + j];
    }
    S.v[0][th.tid] = s_in[P.off_V + (int64_t) th.h*N_V + th.tid];
    if (th.tid < N_ANG) {
        S.angle[th.tid] = s_in[P.off_A + th.h*N_ANG + th.tid];
    }
}

// adds the term of the last token, which is in the slot `last`
static __device__ __forceinline__ void m3_regs_store_state(
        const m3_params & P, const m3_regs_thread & th, const m3_regs_shared & S, const float (&X)[NP][ND], const int last, const float gamma) {
    float * s_out = P.s_out + th.seq*P.n_embd_s;
#pragma unroll
    for (int ip = 0; ip < NP; ++ip) {
        const int p = th.warp + ip*NW;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            const int d = th.lane + id*WARP_SIZE;
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sum += S.v[last][r*D_V + p]*S.k[last][r*D_QK + d];
            }
            s_out[((int64_t) th.h*D_V + p)*D_QK + d] = X[ip][id] + gamma*sum;
        }
    }
    for (int j = th.tid; j < N_K; j += M3_NTHREADS) {
        s_out[P.off_K + (int64_t) th.h*N_K + j] = S.k[last][j];
    }
    s_out[P.off_V + (int64_t) th.h*N_V + th.tid] = S.v[last][th.tid];
    if (th.tid < N_ANG) {
        s_out[P.off_A + th.h*N_ANG + th.tid] = S.angle[th.tid];
    }
}

// coefficients and rotary angles, the warp t does the token t
static __device__ __forceinline__ void m3_regs_angles(
        const m3_params & P, const m3_regs_thread & th, const m3_regs_step & step, m3_regs_shared & S) {
    const int t = th.warp, lane = th.lane;
    if (t < step.nt) {
        const m3_coefs coefs = m3_token_coefs(P, th.h, step.tok + t);
        if (lane == 0) {
            S.coefs[t] = coefs;
        }
        S.delta[t][lane] = tanhf(P.pdyn[(step.tok + t)*P.pdyn_s + 2*N_K + lane])*3.14159265358979f*coefs.dt;
    }
    __syncthreads();

    float angle = 0.0f;
    if (t < step.nt) {
        angle = S.angle[lane];
        for (int i = 0; i <= t; ++i) {
            angle += S.delta[i][lane];
        }
        angle = m3_wrap(angle);
        sincosf(angle, &S.sin[t][lane], &S.cos[t][lane]);
    }
    __syncthreads();
    if (t == step.nt - 1) {
        S.angle[lane] = angle;
    }
}

// k, q, v and the output weights of the tokens of the step
static __device__ __forceinline__ void m3_regs_operands(
        const m3_params & P, const m3_regs_thread & th, const m3_regs_step & step, m3_regs_shared & S) {
    const int lane = th.lane, warp = th.warp;

    float bc[NT][ND] = {}, x[NT] = {}, z[NT] = {};
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < step.nt) {
            const float * pd = P.pdyn  + (step.tok + t)*P.pdyn_s + warp*D_QK + lane;
            const float * ps = P.pstat + (step.tok + t)*P.pstat_s + (int64_t) th.h*(2*D_V + 3) + th.tid % D_V;
#pragma unroll
            for (int id = 0; id < ND; ++id) {
                bc[t][id] = pd[id*WARP_SIZE];
            }
            z[t] = ps[0]*th.z_scale;
            x[t] = ps[D_V]*th.x_scale;
        }
    }

    // rms norm, weight and bias
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float sum = 0.0f;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            sum += bc[t][id]*bc[t][id];
        }
        const float scale = rsqrtf(warp_reduce_sum(sum)/D_QK + P.eps);
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            bc[t][id] = bc[t][id]*scale*th.bc_weight[id] + th.bc_bias[id];
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < step.nt) {
            const int   slot = m3_regs_slot(step, t);
            const float c = S.cos[t][lane], s = S.sin[t][lane];
            float * dst = (warp < R ? S.k[slot] + warp*D_QK : S.q[t] + (warp - R)*D_QK) + lane;
            // the rotary pairs are d and d + D_QK/2 for d < D_QK/4: the columns 0 and 2 of the same thread
            dst[0*WARP_SIZE] = bc[t][0]*c - bc[t][2]*s;
            dst[1*WARP_SIZE] = bc[t][1];
            dst[2*WARP_SIZE] = bc[t][0]*s + bc[t][2]*c;
            dst[3*WARP_SIZE] = bc[t][3];

            S.v[slot][th.tid]  = x[t];
            S.out_w[t][th.tid] = th.out_weight*z[t]/(1.0f + expf(-z[t]));
        }
    }
}

// q_t k_t^T, each warp does N of the products
static __device__ __forceinline__ void m3_regs_qk(const m3_regs_thread & th, const m3_regs_step & step, m3_regs_shared & S) {
    constexpr int N = NT*R*R/NW;
    float sums[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int j = th.warp + i*NW;
        const int t = j/(R*R), r = (j/R) % R, s = j % R;
        const int slot = m3_regs_slot(step, t);
        sums[i] = 0.0f;
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            const int d = th.lane + id*WARP_SIZE;
            sums[i] += S.q[t][r*D_QK + d]*S.k[slot][s*D_QK + d];
        }
    }
    float sum = m3_regs_reduce<N/2>(sums, th.lane);
#pragma unroll
    for (int n = N; n < WARP_SIZE; n *= 2) {
        sum += __shfl_xor(sum, n, WARP_SIZE);
    }
    if (th.lane < N) {
        const int j = th.warp + th.lane*NW;
        S.qk[j/(R*R)][(j/R) % R][j % R] = sum;
    }
}

// moves the state to the token t, returns the output of this token without the term of its own v and k (see m3_regs_reduce)
static __device__ __forceinline__ float m3_regs_update(
        const m3_regs_thread & th, const m3_regs_step & step, const m3_regs_shared & S, const int t, float (&X)[NP][ND], float & gamma) {
    const float   alpha  = S.coefs[t].alpha;
    const float   c      = alpha*gamma + S.coefs[t].beta;
    const float * k_prev = S.k[m3_regs_slot(step, t - 1)] + th.lane;
    const float * v_prev = S.v[m3_regs_slot(step, t - 1)] + th.warp;
    gamma = S.coefs[t].gamma;

    float k[R][ND], q[R][ND], out[NP];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            k[r][id] = k_prev[r*D_QK + id*WARP_SIZE]*c;
            q[r][id] = S.q[t][r*D_QK + th.lane + id*WARP_SIZE];
        }
    }
#pragma unroll
    for (int ip = 0; ip < NP; ++ip) {
        float v[R], sum[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r]   = v_prev[r*D_V + ip*NW];
            sum[r] = 0.0f;
        }
#pragma unroll
        for (int id = 0; id < ND; ++id) {
            float x = alpha*X[ip][id];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                x += v[r]*k[r][id];
            }
            X[ip][id] = x;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                sum[r] += x*q[r][id];
            }
        }
        out[ip] = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            out[ip] += S.out_w[t][r*D_V + th.warp + ip*NW]*sum[r];
        }
    }
    return m3_regs_reduce<NP/2>(out, th.lane);
}

// term of the own v and k of the tokens, and D skip
static __device__ __forceinline__ void m3_regs_own_term(
        const m3_params & P, const m3_regs_thread & th, const m3_regs_step & step, m3_regs_shared & S) {
    const int t = th.tid / D_V, p = th.tid % D_V;
    if (t >= step.nt) {
        return;
    }
    const float   d_skip = P.misc[P.H + th.h];
    const float * v      = S.v[m3_regs_slot(step, t)] + p;
    float out = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < R; ++s) {
            sum += S.qk[t][r][s]*v[s*D_V];
        }
        out += S.out_w[t][r*D_V + p]*(S.coefs[t].gamma*sum + d_skip*v[r*D_V]);
    }
    S.y[t][p] = out;
}

// without the limit the compiler takes more registers, and fewer blocks run at the same time
static __global__ void __launch_bounds__(M3_NTHREADS) __attribute__((amdgpu_num_vgpr(128))) mamba3_mimo_regs_cuda(const m3_params P) {
    __shared__ m3_regs_shared S;

    const m3_regs_thread th = m3_regs_init_thread(P);

    float X[NP][ND];
    float gamma = 0.0f; // of the last token, its term is already in the input state
    m3_regs_load_state(P, th, S, X);

    m3_regs_step step;
    step.prev = 0;
    for (int t0 = 0; t0 < P.T; t0 += NT) {
        step.tok = (int64_t) th.seq*P.T + t0;
        step.nt  = min(NT, P.T - t0);

        m3_regs_angles(P, th, step, S);
        m3_regs_operands(P, th, step, S);
        __syncthreads();
        m3_regs_qk(th, step, S);

        float out[NT] = {};
        for (int t = 0; t < step.nt; ++t) {
            out[t] = m3_regs_update(th, step, S, t, X, gamma);
        }
        const float y = m3_regs_reduce<NT/2, NP>(out, th.lane);
        __syncthreads();
        m3_regs_own_term(P, th, step, S);
        __syncthreads();

        const int t = th.lane / NP, p = th.warp + (th.lane % NP)*NW;
        if (t < step.nt) {
            P.y[((step.tok + t)*P.H + th.h)*D_V + p] = y + S.y[t][p];
        }
        step.prev = m3_regs_slot(step, step.nt - 1);
    }

    m3_regs_store_state(P, th, S, X, step.prev, gamma);
}

bool ggml_cuda_mamba3_mimo_regs(const m3_params & P, cudaStream_t stream) {
    if (P.D_qk != D_QK || P.D_v != D_V || P.R != R) {
        return false;
    }
    mamba3_mimo_regs_cuda<<<dim3(P.H, P.n_seqs), M3_NTHREADS, 0, stream>>>(P);
    return true;
}

#else

bool ggml_cuda_mamba3_mimo_regs(const m3_params & P, cudaStream_t stream) {
    GGML_UNUSED(P);
    GGML_UNUSED(stream);
    return false;
}

#endif // GGML_USE_HIP
