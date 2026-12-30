#pragma once

#include "mmq.cuh"

// The columns of src1 are read in groups, the last group can end after the last column.
static constexpr size_t MMQ_REGS_SRC1_PADDING = 16*sizeof(block_q8_1);

static constexpr int MMQ_REGS_MAX_PARTS = GGML_MAX_SRC - 1;

// where the products of a matrix are written
struct mmq_regs_dst {
    void          * data   = nullptr;
    int64_t         stride = 0;       // f32: values between two columns, q8_1: number of columns
    const int32_t * ids    = nullptr; // the n_ids columns to write for each column of src1. nullptr: the same column
    int             n_ids  = 1;

    bool add      = false; // f32: add the products to dst
    bool relu_sqr = false; // q8_1: quantize relu(x)^2
    bool with_sum = false; // q8_1: MMQ_Q8_1_DS_LAYOUT_BS4 instead of MMQ_Q8_1_DS_LAYOUT_D4
};

// weights that are multiplied by the same src1
struct mmq_regs_part {
    const char * x             = nullptr;
    int64_t      stride_row    = 0; // in bytes
    int64_t      stride_expert = 0; // in bytes
    int          n_rows        = 0;
    mmq_regs_dst dst;
};

struct mmq_regs_args {
    ggml_type       type     = GGML_TYPE_COUNT;
    const int     * y        = nullptr; // quantized with by_sub_block, followed by MMQ_REGS_SRC1_PADDING bytes
    int             n_values = 0;       // per row of weights
    int             n_cols   = 0;
    const int32_t * expert_bounds = nullptr; // GGML_OP_MUL_MAT_ID: first column of each expert
    int             n_experts     = 0;

    // Quantize the products as the src1 of another call, with the values that quantize_mmq_q8_1_cuda would give.
    // The parts must have a multiple of 32 rows.
    bool quantize_dst = false;

    int           n_parts = 0;
    mmq_regs_part parts[MMQ_REGS_MAX_PARTS];

    int cols_per_block = 0; // set by ggml_cuda_mmq_regs

    // the caller has to set the returned dst
    mmq_regs_dst & add_part(const ggml_tensor * weights);
};

// size of a src1 with the padding
size_t ggml_cuda_mmq_regs_src1_size(int64_t n_values, int64_t n_cols);

// dst that will be the src1 of weights with this type
mmq_regs_dst ggml_cuda_mmq_regs_quantized_dst(void * data, int64_t n_cols, ggml_type type_weights);

bool ggml_cuda_mmq_regs_supported(ggml_type type, int64_t n_values, int64_t n_tokens, int cc);
bool ggml_cuda_mmq_regs_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, int cc);

void ggml_cuda_mmq_regs(const mmq_regs_args & args, cudaStream_t stream);
void ggml_cuda_mul_mat_q_regs(const mmq_args & args, cudaStream_t stream);
