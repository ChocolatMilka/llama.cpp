#pragma once

#include "common.cuh"

// GGML_OP_MUL_MAT with the fastest kernel for these types and shapes
void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
