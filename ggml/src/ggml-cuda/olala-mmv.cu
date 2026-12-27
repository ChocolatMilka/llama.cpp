#include "olala-mmv.cuh"
#include "olala-row-dot.cuh"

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
