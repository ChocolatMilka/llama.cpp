#include "olala-moe.cuh"
#include "olala-moe-select.cuh"
#include "mmid.cuh"
#include "mmq-regs.cuh"
#include "moe-weighted-reduction.cuh"
#include "mul-mat.cuh"
#include "quantize.cuh"

// The MoE block of Olala for many tokens, with the matrix kernel of mmq-regs.cu:
//   1: logits = W_router x, selection of the experts and their weights, columns sorted by expert
//   2: latent = W_latent_down x, shared_up = relu(W_shared_up x)^2
//   3: up = relu(W_up[expert] latent)^2
//   4: routed = sum over the experts of weight * W_down[expert] up
//   5: dst = W_latent_up routed + W_shared_down shared_up
// The values are the same as with separate operators, up to the rounding of the sums. latent, shared_up and up are only written once
// quantized, where the next product reads them. The columns of up and down are in the same order.

static __global__ void olala_moe_select_batch(
        const float * __restrict__ logits, const float * __restrict__ bias, int * __restrict__ ids, float * __restrict__ weights,
        const int n_expert, const int n_used, const float scale) {
    const int tok = blockIdx.x;
    olala_moe_select(logits + tok*n_expert, bias, n_expert, n_used, scale, ids + tok*n_used, weights + tok*n_used);
}

bool ggml_cuda_olala_moe_batch_supported(const int cc, const ggml_tensor * op) {
    const ggml_tensor * W_latent_down = op->src[1];
    const ggml_tensor * W_router      = op->src[2];
    const ggml_tensor * W_latent_up   = op->src[6];
    const ggml_tensor * W_shared_up   = op->src[7];
    if (W_router->type != GGML_TYPE_F32 || ggml_is_quantized(W_latent_up->type) || W_latent_down->type != W_shared_up->type) {
        return false;
    }
    for (int i : { 1, 4, 5, 7, 8 }) {
        const ggml_tensor * W = op->src[i];
        // the products cannot be quantized for Q4_K, see ggml_cuda_mmq_regs_quantized_dst
        if (W->type == GGML_TYPE_Q4_K || !ggml_cuda_mmq_regs_supported(W->type, W->ne[0], op->src[0]->ne[1], cc)) {
            return false;
        }
    }
    // these products are quantized by blocks of 32 rows
    return W_latent_down->ne[1] % QK8_1 == 0 && W_shared_up->ne[1] % QK8_1 == 0 && op->src[4]->ne[1] % QK8_1 == 0;
}

// contiguous f32 tensor on top of a buffer, for the functions that take tensors
static ggml_tensor olala_moe_tensor(void * data, const int64_t ne0, const int64_t ne1, const int64_t ne2 = 1) {
    ggml_tensor t = {};
    t.type  = GGML_TYPE_F32;
    t.data  = data;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1]*t.ne[i - 1];
    }
    return t;
}

static mmq_regs_args olala_moe_product(const ggml_tensor * W, const char * y, const int n_cols) {
    mmq_regs_args args;
    args.type     = W->type;
    args.y        = (const int *) y;
    args.n_values = W->ne[0];
    args.n_cols   = n_cols;
    return args;
}

void ggml_cuda_op_olala_moe_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x             = dst->src[0];
    const ggml_tensor * W_latent_down = dst->src[1];
    const ggml_tensor * W_router      = dst->src[2];
    const ggml_tensor * bias          = dst->src[3];
    const ggml_tensor * W_up          = dst->src[4];
    const ggml_tensor * W_down        = dst->src[5];
    const ggml_tensor * W_latent_up   = dst->src[6];
    const ggml_tensor * W_shared_up   = dst->src[7];
    const ggml_tensor * W_shared_down = dst->src[8];

    const int   n_used   = ggml_get_op_params_i32(dst, 0);
    const float scale    = ggml_get_op_params_f32(dst, 1);
    const int   n_embd   = x->ne[0];
    const int   n_tokens = x->ne[1];
    const int   n_expert = W_router->ne[1];
    const int   n_latent = W_latent_down->ne[1];
    const int   n_slots  = n_tokens*n_used; // columns of the experts

    ggml_cuda_pool   & pool   = ctx.pool();
    const cudaStream_t stream = ctx.stream();

    // 1: experts of each token
    ggml_cuda_pool_alloc<int>   ids    (pool, n_slots);
    ggml_cuda_pool_alloc<float> weights(pool, n_slots);
    {
        ggml_cuda_pool_alloc<float> logits(pool, n_tokens*n_expert);
        ggml_tensor logits_tensor = olala_moe_tensor(logits.get(), n_expert, n_tokens);
        ggml_cuda_mul_mat(ctx, W_router, x, &logits_tensor);
        olala_moe_select_batch<<<n_tokens, OLALA_N_THREADS, 0, stream>>>(
            logits.get(), (const float *) bias->data, ids.get(), weights.get(), n_expert, n_used, scale);
    }
    ggml_cuda_pool_alloc<int> slot_to_col  (pool, n_slots);
    ggml_cuda_pool_alloc<int> col_to_slot  (pool, n_slots);
    ggml_cuda_pool_alloc<int> expert_bounds(pool, n_expert + 1);
    ggml_cuda_launch_mm_ids_helper(ids.get(), slot_to_col.get(), col_to_slot.get(), expert_bounds.get(), n_expert, n_tokens, n_used,
                                   /*nchannels_y =*/ 1, /*si1 =*/ n_used, /*sis1 =*/ 1, /*write_inverse =*/ true, stream);

    // 2: latent is copied to the columns of all the experts of the token
    ggml_cuda_pool_alloc<char> latent   (pool, ggml_cuda_mmq_regs_src1_size(n_latent, n_slots));
    ggml_cuda_pool_alloc<char> shared_up(pool, ggml_cuda_mmq_regs_src1_size(W_shared_down->ne[0], n_tokens));
    {
        ggml_cuda_pool_alloc<char> x_q(pool, ggml_cuda_mmq_regs_src1_size(n_embd, n_tokens));
        quantize_mmq_q8_1_cuda((const float *) x->data, nullptr, x_q.get(), W_latent_down->type, n_embd, /*s01 =*/ x->nb[1]/sizeof(float), 0, 0,
                               GGML_PAD(n_embd, MATRIX_ROW_PADDING), n_tokens, 1, 1, stream, /*by_sub_block =*/ true);

        mmq_regs_args args = olala_moe_product(W_latent_down, x_q.get(), n_tokens);
        args.quantize_dst = true;

        mmq_regs_dst & latent_dst = args.add_part(W_latent_down);
        latent_dst       = ggml_cuda_mmq_regs_quantized_dst(latent.get(), n_slots, W_up->type);
        latent_dst.ids   = slot_to_col.get();
        latent_dst.n_ids = n_used;

        mmq_regs_dst & shared_dst = args.add_part(W_shared_up);
        shared_dst          = ggml_cuda_mmq_regs_quantized_dst(shared_up.get(), n_tokens, W_shared_down->type);
        shared_dst.relu_sqr = true;

        ggml_cuda_mmq_regs(args, stream);
    }

    // 3 and 4: experts
    ggml_cuda_pool_alloc<float> routed(pool, n_tokens*n_latent);
    ggml_tensor routed_tensor = olala_moe_tensor(routed.get(), n_latent, n_tokens);
    {
        ggml_cuda_pool_alloc<char>  up  (pool, ggml_cuda_mmq_regs_src1_size(W_down->ne[0], n_slots));
        ggml_cuda_pool_alloc<float> down(pool, n_slots*n_latent);

        mmq_regs_args args = olala_moe_product(W_up, latent.get(), n_slots);
        args.expert_bounds = expert_bounds.get();
        args.n_experts     = n_expert;
        args.quantize_dst  = true;
        mmq_regs_dst & up_dst = args.add_part(W_up);
        up_dst          = ggml_cuda_mmq_regs_quantized_dst(up.get(), n_slots, W_down->type);
        up_dst.relu_sqr = true;
        ggml_cuda_mmq_regs(args, stream);

        args = olala_moe_product(W_down, up.get(), n_slots);
        args.expert_bounds = expert_bounds.get();
        args.n_experts     = n_expert;
        mmq_regs_dst & down_dst = args.add_part(W_down);
        down_dst.data   = down.get();
        down_dst.stride = n_latent;
        down_dst.ids    = col_to_slot.get();
        ggml_cuda_mmq_regs(args, stream);

        const ggml_tensor down_tensor    = olala_moe_tensor(down.get(), n_latent, n_used, n_tokens);
        const ggml_tensor weights_tensor = olala_moe_tensor(weights.get(), 1, n_used, n_tokens);
        ggml_cuda_op_moe_weighted_reduction(ctx, &down_tensor, nullptr, &weights_tensor, &routed_tensor);
    }

    // 5: outputs
    ggml_tensor latent_up = olala_moe_tensor(dst->data, dst->ne[0], n_tokens);
    ggml_cuda_mul_mat(ctx, W_latent_up, &routed_tensor, &latent_up);

    mmq_regs_args args = olala_moe_product(W_shared_down, shared_up.get(), n_tokens);
    mmq_regs_dst & shared_dst = args.add_part(W_shared_down);
    shared_dst.data   = dst->data;
    shared_dst.stride = dst->ne[0];
    shared_dst.add    = true;
    ggml_cuda_mmq_regs(args, stream);

    CUDA_CHECK(cudaGetLastError());
}
