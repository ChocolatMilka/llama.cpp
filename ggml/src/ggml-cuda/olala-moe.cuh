#pragma once

#include "common.cuh"

// GGML_OP_OLALA_MOE
bool ggml_cuda_olala_moe_supported(int cc, const ggml_tensor * op);
void ggml_cuda_op_olala_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the version for many tokens, called by the functions above for more than OLALA_MAX_TOKENS
bool ggml_cuda_olala_moe_batch_supported(int cc, const ggml_tensor * op);
void ggml_cuda_op_olala_moe_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
