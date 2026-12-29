#include "olala-mmv.cuh"
#include "olala-row-dot.cuh"
#include "mmq-regs.cuh"
#include "quantize.cuh"

static constexpr int MAX_PARTS = GGML_MAX_SRC - 1;

struct olala_mmv_params {
    olala_matrix  weights[MAX_PARTS];
    int           row_end[MAX_PARTS]; // in the concatenated rows
    const float * x;
    float       * dst;
    int           n_cols;
    int           n_rows;
};

static __global__ void olala_mmv(const olala_mmv_params P) {
    const int row = blockIdx.x*OLALA_N_WARPS + threadIdx.x/WARP_SIZE;
    const int tok = blockIdx.y;
    if (row >= P.n_rows) {
        return;
    }

    // unrolled: with a variable index, the parameters would be copied to the scratch memory
    const char * w    = nullptr;
    ggml_type    type = GGML_TYPE_COUNT;
#pragma unroll
    for (int i = MAX_PARTS - 1; i >= 0; --i) {
        if (row < P.row_end[i]) {
            const int row_beg = i > 0 ? P.row_end[i - 1] : 0;
            w    = P.weights[i].row(row - row_beg);
            type = P.weights[i].type;
        }
    }

    const float sum = olala_row_dot(type, w, P.x + tok*P.n_cols, P.n_cols);
    if (olala_is_first_lane()) {
        P.dst[tok*P.n_rows + row] = sum;
    }
}

bool ggml_cuda_olala_mmv_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    if (!GGML_CUDA_CC_IS_RDNA(ggml_cuda_info().devices[ctx.device].cc) || x->ne[1] > OLALA_MAX_TOKENS) {
        return false;
    }

    olala_mmv_params P;
    P.x      = (const float *) x->data;
    P.dst    = (float *) dst->data;
    P.n_cols = x->ne[0];
    P.n_rows = 0;
    for (int i = 0; i < MAX_PARTS; ++i) {
        const ggml_tensor * w = dst->src[1 + i];
        if (w != nullptr) {
            if (!olala_row_dot_supported(w)) {
                return false;
            }
            P.weights[i] = olala_matrix(w);
            P.n_rows += P.weights[i].n_rows;
        }
        P.row_end[i] = P.n_rows;
    }

    const dim3 grid((P.n_rows + OLALA_N_WARPS - 1)/OLALA_N_WARPS, x->ne[1]);
    olala_mmv<<<grid, OLALA_N_THREADS, 0, ctx.stream()>>>(P);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_olala_mmv_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_type  type = dst->src[1]->type;
    const int          cc = ggml_cuda_info().devices[ctx.device].cc;
    for (int i = 0; i < MAX_PARTS && dst->src[1 + i] != nullptr; ++i) {
        const ggml_tensor * w = dst->src[1 + i];
        if (w->type != type || !ggml_cuda_mmq_regs_supported(w, x, nullptr, cc)) {
            return false;
        }
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t n_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);

    ggml_cuda_pool_alloc<char> x_q(ctx.pool(), n_tokens*n_padded/QK8_1*sizeof(block_q8_1) + MMQ_REGS_SRC1_PADDING);
    quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, x_q.get(), type, n_embd, /*s01 =*/ n_embd, 0, 0,
                           n_padded, n_tokens, 1, 1, ctx.stream(), /*by_sub_block =*/ true);

    mmq_args args = {};
    args.type_x      = type;
    args.y           = (const int *) x_q.get();
    args.dst         = (float *) dst->data;
    args.ncols_x     = n_embd;
    args.ncols_y     = n_tokens;
    args.nrows_dst   = dst->ne[0];
    args.nchannels_x = 1;
    for (int i = 0; i < MAX_PARTS && dst->src[1 + i] != nullptr; ++i) {
        const ggml_tensor * w = dst->src[1 + i];
        args.x            = (const char *) w->data;
        args.nrows_x      = w->ne[1];
        args.stride_row_x = w->nb[1]/ggml_type_size(type);
        ggml_cuda_mul_mat_q_regs(args, ctx.stream());
        args.dst += w->ne[1];
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
