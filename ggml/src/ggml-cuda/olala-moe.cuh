#pragma once

#include "common.cuh"

// GGML_OP_OLALA_MOE for a few tokens
bool ggml_cuda_olala_moe_supported(int cc, const ggml_tensor * op);
void ggml_cuda_op_olala_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
