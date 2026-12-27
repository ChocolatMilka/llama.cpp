#pragma once

#include "common.cuh"

// attention preparation of the V layers of Olala (see ggml_olala_tpa_prep and ggml_olala_diff_gate in ggml.h)
bool ggml_cuda_olala_tpa_prep_supported(const ggml_tensor * op);

void ggml_cuda_op_olala_tpa_prep (ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_olala_diff_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
