#pragma once

#include "mamba3-mimo-common.cuh"
#include "rdna2.cuh"

// Shape of Olala, the only one that the kernels for AMD GPUs support, and how the threads share the state (D_V, D_QK):
// a warp owns NP rows (warp + ip*NW) and a lane ND columns (lane + id*WARP_SIZE).

static constexpr int D_QK  = 128;
static constexpr int D_V   = 64;
static constexpr int R     = 4;
static constexpr int N_ANG = D_QK/4;
static constexpr int N_K   = R*D_QK;
static constexpr int N_V   = R*D_V;

static constexpr int NT    = 4; // tokens per step
static constexpr int NW    = M3_NTHREADS/WARP_SIZE;
static constexpr int NP    = D_V/NW;
static constexpr int ND    = D_QK/WARP_SIZE;

static_assert(NW == 2*R && N_V == M3_NTHREADS && N_ANG == WARP_SIZE && NT*NP == WARP_SIZE && ND == 4, "bad thread layout");

static inline bool m3_is_olala(const m3_params & P) {
    return P.D_qk == D_QK && P.D_v == D_V && P.R == R;
}

// sums over the lanes of 2*n different values with a butterfly: returns the sum of x[i] with i = (lane/stride) % (2*n)
template <int n, int stride = 1>
static __device__ __forceinline__ float m3_reduce(float * x, const int lane) {
    if constexpr (n == 0) {
        return x[0];
    } else {
        const bool hi = lane & (n*stride);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float keep = hi ? x[i + n] : x[i];
            const float send = hi ? x[i]     : x[i + n];
            x[i] = keep + rdna2_shfl_xor<n*stride>(send);
        }
        return m3_reduce<n/2, stride>(x, lane);
    }
}
