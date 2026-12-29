#pragma once

#include "mmq.cuh"

// The columns of src1 are read in groups, the last group can end after the last column.
static constexpr size_t MMQ_REGS_SRC1_PADDING = 16*sizeof(block_q8_1);

bool ggml_cuda_mmq_regs_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, int cc);

// src1 has to be quantized with by_sub_block, followed by MMQ_REGS_SRC1_PADDING bytes
void ggml_cuda_mul_mat_q_regs(const mmq_args & args, cudaStream_t stream);
