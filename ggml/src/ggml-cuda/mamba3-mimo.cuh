#include "common.cuh"
#include "ggml.h"

// state_dst: if set, the new state is written there (contiguous rows) and not in the tail of dst
void ggml_cuda_op_mamba3_mimo(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * state_dst = nullptr);
void ggml_cuda_op_geodesic(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
