#pragma once

#include "common.cuh"

// Faster versions of GGML_OP_OLALA_MMV, they return false if they do not support the GPU, the shape or the types.

// a few tokens: all the products in a single launch
bool ggml_cuda_olala_mmv_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// more tokens: x is quantized once, then all the products are in a single launch
bool ggml_cuda_olala_mmv_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
