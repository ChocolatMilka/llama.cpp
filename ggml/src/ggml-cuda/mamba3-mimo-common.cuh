#pragma once

#include "common.cuh"
#include "ggml.h"

// shared by the kernels of ggml_mamba3_mimo

#define M3_NTHREADS 256

struct m3_params {
    const float * pdyn;   int64_t pdyn_s;   // token stride (floats)
    const float * pstat;  int64_t pstat_s;
    const float * bias;                     // (D_qk, 2R, H)
    const float * mxz;                      // (D_v, 2R, H)
    const float * mimo_o;                   // (D_v, R, H)
    const float * norms;                    // (D_qk, 2)
    const float * misc;                     // (H, 2)
    const float * s_in;   int64_t s_in_s;   // seq stride (floats)
    float       * y;                        // (D_v, H, n_tok)
    float       * s_out;                    // (n_embd_s, n_seqs), contiguous
    float       * ang;                      // (n_ang, H, n_tok) per-token angles (chunked path)
    float       * wstate;                   // (n_chunks, H, n_seqs) x SD (chunked path)
    float       * wdecay;                   // (n_chunks, H, n_seqs)
    int D_qk, R, D_v, H, n_ang;
    int T, n_seqs, n_chunks;
    int64_t n_embd_s, off_K, off_V, off_A;
    float eps, a_floor;
};

static __device__ __forceinline__ float m3_softplus(float x) {
    return fmaxf(x, 0.0f) + logf(expf(-fabsf(x)) + 1.0f);
}

struct m3_coefs { float dt, alpha, beta, gamma; };

static __device__ __forceinline__ m3_coefs m3_token_coefs(const m3_params & P, int h, int64_t tok) {
    const float * ps = P.pstat + tok*P.pstat_s + (int64_t) h*(2*P.D_v + 3);
    m3_coefs c;
    c.dt    = m3_softplus(ps[2*P.D_v + 0] + P.misc[h]);
    const float a    = fminf(-m3_softplus(ps[2*P.D_v + 1]), -P.a_floor);
    c.alpha = expf(a*c.dt);
    const float trap = 1.0f/(1.0f + expf(-ps[2*P.D_v + 2]));
    c.beta  = (1.0f - trap)*c.dt*c.alpha;
    c.gamma = trap*c.dt;
    return c;
}

static __device__ __forceinline__ float m3_wrap(float a) {
    return a - 6.283185307179586f*rintf(a*0.15915494309189535f);
}

// kernels for AMD GPUs, return false if they do not support the GPU or the shape
bool ggml_cuda_mamba3_mimo_regs(const m3_params & P, cudaStream_t stream);
bool ggml_cuda_mamba3_mimo_batch(ggml_backend_cuda_context & ctx, const m3_params & P);
