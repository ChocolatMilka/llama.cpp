#pragma once

#include "common.cuh"

// GGML_OP_OLALA_MMV in a single launch for a few tokens, returns false if it does not support the GPU, the shape or the types
bool ggml_cuda_olala_mmv_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
