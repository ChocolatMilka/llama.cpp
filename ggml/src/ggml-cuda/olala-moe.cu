#include "olala-moe.cuh"
#include "olala-moe-select.cuh"
#include "olala-row-dot.cuh"

// The MoE block of Olala for a few tokens, in 5 launches:
//   1: latent = W_latent_down x, logits = W_router x, shared_up = W_shared_up x
//   2: selection of the experts and their weights, shared = W_shared_down relu(shared_up)^2
//   3: up = W_up[expert] latent
//   4: routed = sum over the experts of weight * W_down[expert] relu(up)^2
//   5: dst = W_latent_up routed + shared

static constexpr int MAX_USED = 16; // experts per token

// number of this warp in the grid
static __device__ __forceinline__ int warp_index(const int first_block = 0) {
    return (blockIdx.x - first_block)*OLALA_N_WARPS + threadIdx.x/WARP_SIZE;
}

static __global__ void olala_moe_inputs(
        const float * __restrict__ x, const olala_matrix W_latent_down, const olala_matrix W_router, const olala_matrix W_shared_up,
        float * __restrict__ latent, float * __restrict__ logits, float * __restrict__ shared_up, const int n_tokens) {
    const int n_rows = W_shared_up.n_rows + W_latent_down.n_rows + W_router.n_rows;
    const int tok    = warp_index() / n_rows;
    int       row    = warp_index() % n_rows;
    if (tok >= n_tokens) {
        return;
    }

    const char * w;
    float      * dst;
    ggml_type    type;
    if (row < W_shared_up.n_rows) {
        type = W_shared_up.type;
        w    = W_shared_up.row(row);
        dst  = shared_up + tok*W_shared_up.n_rows + row;
    } else if ((row -= W_shared_up.n_rows) < W_latent_down.n_rows) {
        type = W_latent_down.type;
        w    = W_latent_down.row(row);
        dst  = latent + tok*W_latent_down.n_rows + row;
    } else {
        row -= W_latent_down.n_rows;
        type = W_router.type;
        w    = W_router.row(row);
        dst  = logits + tok*W_router.n_rows + row;
    }

    const int   n_embd = W_router.n_cols;
    const float sum    = olala_row_dot(type, w, x + tok*n_embd, n_embd);
    if (olala_is_first_lane()) {
        *dst = sum;
    }
}

// one block per token for the selection, then the rows of the shared expert
static __global__ void olala_moe_select_and_shared(
        const float * __restrict__ logits, const float * __restrict__ bias, const float * __restrict__ shared_up, const olala_matrix W_shared_down,
        int * __restrict__ ids, float * __restrict__ weights, float * __restrict__ shared,
        const int n_tokens, const int n_expert, const int n_used, const float scale) {
    if ((int) blockIdx.x < n_tokens) {
        const int tok = blockIdx.x;
        olala_moe_select(logits + tok*n_expert, bias, n_expert, n_used, scale, ids + tok*n_used, weights + tok*n_used);
        return;
    }
    const int tok = warp_index(n_tokens) / W_shared_down.n_rows;
    const int row = warp_index(n_tokens) % W_shared_down.n_rows;
    if (tok >= n_tokens) {
        return;
    }
    const float sum = olala_row_dot</*relu_sqr =*/ true>(
        W_shared_down.type, W_shared_down.row(row), shared_up + tok*W_shared_down.n_cols, W_shared_down.n_cols);
    if (olala_is_first_lane()) {
        shared[tok*W_shared_down.n_rows + row] = sum;
    }
}

static __global__ void olala_moe_up(
        const float * __restrict__ latent, const int * __restrict__ ids, const olala_matrix W_up, float * __restrict__ up,
        const int n_tokens, const int n_used) {
    const int slot = warp_index() / W_up.n_rows; // expert of a token
    const int row  = warp_index() % W_up.n_rows;
    if (slot >= n_tokens*n_used) {
        return;
    }
    const float sum = olala_row_dot(W_up.type, W_up.row(row, ids[slot]), latent + slot/n_used*W_up.n_cols, W_up.n_cols);
    if (olala_is_first_lane()) {
        up[slot*W_up.n_rows + row] = sum;
    }
}

// one block per row and per token, one warp per expert
static __global__ void olala_moe_down(
        const float * __restrict__ up, const int * __restrict__ ids, const float * __restrict__ weights, const olala_matrix W_down,
        float * __restrict__ routed, const int n_used) {
    __shared__ float sums[MAX_USED];
    const int row    = blockIdx.x;
    const int tok    = blockIdx.y;
    const int expert = threadIdx.x/WARP_SIZE;
    const int slot   = tok*n_used + expert;

    const float sum = olala_row_dot</*relu_sqr =*/ true>(W_down.type, W_down.row(row, ids[slot]), up + slot*W_down.n_cols, W_down.n_cols);
    if (olala_is_first_lane()) {
        sums[expert] = weights[slot]*sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < n_used; ++i) {
            total += sums[i];
        }
        routed[tok*W_down.n_rows + row] = total;
    }
}

static __global__ void olala_moe_output(
        const float * __restrict__ routed, const float * __restrict__ shared, const olala_matrix W_latent_up, float * __restrict__ dst, const int n_tokens) {
    const int tok = warp_index() / W_latent_up.n_rows;
    const int row = warp_index() % W_latent_up.n_rows;
    if (tok >= n_tokens) {
        return;
    }
    const float sum = olala_row_dot(W_latent_up.type, W_latent_up.row(row), routed + tok*W_latent_up.n_cols, W_latent_up.n_cols);
    if (olala_is_first_lane()) {
        dst[tok*W_latent_up.n_rows + row] = sum + shared[tok*W_latent_up.n_rows + row];
    }
}

bool ggml_cuda_olala_moe_supported(const int cc, const ggml_tensor * op) {
    const int n_expert_used    = ggml_get_op_params_i32(op, 0);
    const int expert_cache_mib = ggml_get_op_params_i32(op, 2); // >= 0: the experts are read from the disk, only on the CPU
    if (!GGML_CUDA_CC_IS_RDNA(cc) || expert_cache_mib >= 0 || n_expert_used > MAX_USED || op->src[2]->ne[1] > OLALA_MOE_MAX_EXPERTS) {
        return false;
    }
    if (op->src[0]->ne[1] > OLALA_MAX_TOKENS) {
        return ggml_cuda_olala_moe_batch_supported(cc, op);
    }
    for (int i : { 1, 2, 4, 5, 6, 7, 8 }) {
        if (!olala_row_dot_supported(op->src[i])) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_olala_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    if (x->ne[1] > OLALA_MAX_TOKENS) {
        ggml_cuda_op_olala_moe_batch(ctx, dst);
        return;
    }

    const olala_matrix W_latent_down(dst->src[1]);
    const olala_matrix W_router     (dst->src[2]);
    const float *      bias = (const float *) dst->src[3]->data;
    const olala_matrix W_up         (dst->src[4]);
    const olala_matrix W_down       (dst->src[5]);
    const olala_matrix W_latent_up  (dst->src[6]);
    const olala_matrix W_shared_up  (dst->src[7]);
    const olala_matrix W_shared_down(dst->src[8]);

    const int   n_used   = ggml_get_op_params_i32(dst, 0);
    const float scale    = ggml_get_op_params_f32(dst, 1);
    const int   n_expert = W_router.n_rows;
    const int   n_tokens = x->ne[1];

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> latent   (pool, n_tokens*W_latent_down.n_rows);
    ggml_cuda_pool_alloc<float> logits   (pool, n_tokens*n_expert);
    ggml_cuda_pool_alloc<float> shared_up(pool, n_tokens*W_shared_up.n_rows);
    ggml_cuda_pool_alloc<float> shared   (pool, n_tokens*W_shared_down.n_rows);
    ggml_cuda_pool_alloc<float> up       (pool, n_tokens*n_used*W_up.n_rows);
    ggml_cuda_pool_alloc<float> routed   (pool, n_tokens*W_down.n_rows);
    ggml_cuda_pool_alloc<int>   ids      (pool, n_tokens*n_used);
    ggml_cuda_pool_alloc<float> weights  (pool, n_tokens*n_used);

    const cudaStream_t stream = ctx.stream();
    const auto n_blocks = [](const int n_warps) { return (n_warps + OLALA_N_WARPS - 1)/OLALA_N_WARPS; };

    olala_moe_inputs<<<n_blocks(n_tokens*(W_shared_up.n_rows + W_latent_down.n_rows + n_expert)), OLALA_N_THREADS, 0, stream>>>(
        (const float *) x->data, W_latent_down, W_router, W_shared_up, latent.get(), logits.get(), shared_up.get(), n_tokens);

    olala_moe_select_and_shared<<<n_tokens + n_blocks(n_tokens*W_shared_down.n_rows), OLALA_N_THREADS, 0, stream>>>(
        logits.get(), bias, shared_up.get(), W_shared_down, ids.get(), weights.get(), shared.get(), n_tokens, n_expert, n_used, scale);

    olala_moe_up<<<n_blocks(n_tokens*n_used*W_up.n_rows), OLALA_N_THREADS, 0, stream>>>(
        latent.get(), ids.get(), W_up, up.get(), n_tokens, n_used);

    olala_moe_down<<<dim3(W_down.n_rows, n_tokens), n_used*WARP_SIZE, 0, stream>>>(
        up.get(), ids.get(), weights.get(), W_down, routed.get(), n_used);

    olala_moe_output<<<n_blocks(n_tokens*W_latent_up.n_rows), OLALA_N_THREADS, 0, stream>>>(
        routed.get(), shared.get(), W_latent_up, (float *) dst->data, n_tokens);

    CUDA_CHECK(cudaGetLastError());
}
