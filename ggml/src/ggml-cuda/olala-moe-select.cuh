#pragma once

#include "olala-row-dot.cuh"

#include <cfloat>

// Selection of the experts of a token by one block of OLALA_N_THREADS threads.

static constexpr int OLALA_MOE_PER_THREAD  = 4; // experts per thread
static constexpr int OLALA_MOE_MAX_EXPERTS = OLALA_MOE_PER_THREAD*OLALA_N_THREADS;

static __device__ __forceinline__ float sigmoid(const float x) {
    return 1.0f/(1.0f + expf(-x));
}

struct olala_moe_candidate {
    float score;
    int   id;

    // the lowest id first if the scores are equal
    __device__ __forceinline__ void keep_best(const float other_score, const int other_id) {
        if (other_score > score || (other_score == score && other_id < id)) {
            score = other_score;
            id    = other_id;
        }
    }
};

// ids of the experts with the largest sigmoid(logits) + bias, and their normalized weights
static __device__ __forceinline__ void olala_moe_select(
        const float * __restrict__ logits, const float * __restrict__ bias, const int n_expert, const int n_used, const float scale,
        int * __restrict__ ids, float * __restrict__ weights) {
    __shared__ float shared_score[OLALA_N_WARPS];
    __shared__ int   shared_id[OLALA_N_WARPS];
    const int tid = threadIdx.x;

    float scores[OLALA_MOE_PER_THREAD];
#pragma unroll
    for (int j = 0; j < OLALA_MOE_PER_THREAD; ++j) {
        const int id = j*OLALA_N_THREADS + tid;
        scores[j] = id < n_expert ? sigmoid(logits[id]) + bias[id] : -FLT_MAX;
    }

    float weight = 0.0f; // of the expert number tid
    float sum    = 0.0f;
    for (int i = 0; i < n_used; ++i) {
        olala_moe_candidate best = { scores[0], tid };
#pragma unroll
        for (int j = 1; j < OLALA_MOE_PER_THREAD; ++j) {
            best.keep_best(scores[j], j*OLALA_N_THREADS + tid);
        }
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
            best.keep_best(__shfl_xor(best.score, offset, WARP_SIZE), __shfl_xor(best.id, offset, WARP_SIZE));
        }
        if (olala_is_first_lane()) {
            shared_score[tid/WARP_SIZE] = best.score;
            shared_id   [tid/WARP_SIZE] = best.id;
        }
        __syncthreads();
        best = { shared_score[0], shared_id[0] };
#pragma unroll
        for (int j = 1; j < OLALA_N_WARPS; ++j) {
            best.keep_best(shared_score[j], shared_id[j]);
        }
        __syncthreads();

        if (best.id % OLALA_N_THREADS == tid) {
            scores[best.id/OLALA_N_THREADS] = -FLT_MAX;
        }
        const float w = sigmoid(logits[best.id]);
        sum += w;
        if (tid == i) {
            weight = w;
            ids[i] = best.id;
        }
    }
    if (tid < n_used) {
        weights[tid] = weight/fmaxf(sum, 6.103515625e-5f)*scale; // same minimum as build_moe_ffn
    }
}
