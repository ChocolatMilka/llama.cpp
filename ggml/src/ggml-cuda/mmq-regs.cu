#include "mmq-regs.cuh"
#include "rdna2.cuh"

#include <algorithm>
#include <cstring>

// Quantized matrix multiplication for the AMD GPUs that have an int8 dot product but no matrix instructions (RDNA2).
//
// A thread owns a row of src0 and keeps its weights in registers, without shared memory. The columns of src1 only depend on the
// block, so the compiler reads them once for the whole warp, into scalar registers. The warps of a block share the scalar cache.
// Several matrices can be multiplied by the same src1, their rows are then numbered one after the other.
// For GGML_OP_MUL_MAT_ID the columns are sorted by expert and the blocks get the same number of them, whatever the experts.

static constexpr int MMQ_REGS_BLOCK_SIZE = 128; // rows per block

// Columns per read of the weights. More columns take more registers, so fewer blocks run at the same time. It is still better for
// the experts: a few of them get most of the tokens, and their weights can be in the host memory if the VRAM is full.
static constexpr int MMQ_REGS_MIN_COLS    = 4;
static constexpr int MMQ_REGS_MAX_COLS    = 16;
static constexpr int MMQ_REGS_MAX_COLS_ID = 64;

// GGML_OP_MUL_MAT_ID: number of blocks that share the columns of all the experts
static constexpr int MMQ_REGS_N_BLOCKS_ID = 32;

bool ggml_cuda_mmq_regs_supported(const ggml_type type, const int64_t n_values, const int64_t n_tokens, const int cc) {
    // with a few tokens there are not enough blocks to fill the GPU
    if (!GGML_CUDA_CC_IS_RDNA2(cc) || n_tokens <= MMQ_REGS_MAX_COLS) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        case GGML_TYPE_Q8_0:
            return n_values % QK8_1_MMQ == 0;
        default:
            return false;
    }
}

bool ggml_cuda_mmq_regs_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const int cc) {
    if (src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ids && (src0->ne[2] != 1 || src1->ne[2] != 1)) {
        return false;
    }
    return ggml_cuda_mmq_regs_supported(src0->type, src0->ne[0], ids ? src1->ne[2] : src1->ne[1], cc);
}

size_t ggml_cuda_mmq_regs_src1_size(const int64_t n_values, const int64_t n_cols) {
    return n_cols*GGML_PAD(n_values, MATRIX_ROW_PADDING)/QK8_1*sizeof(block_q8_1) + MMQ_REGS_SRC1_PADDING;
}

mmq_regs_dst ggml_cuda_mmq_regs_quantized_dst(void * data, const int64_t n_cols, const ggml_type type_weights) {
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout(type_weights);
    GGML_ASSERT(layout == MMQ_Q8_1_DS_LAYOUT_D4 || layout == MMQ_Q8_1_DS_LAYOUT_BS4);

    mmq_regs_dst dst;
    dst.data     = data;
    dst.stride   = n_cols;
    dst.with_sum = layout == MMQ_Q8_1_DS_LAYOUT_BS4;
    return dst;
}

mmq_regs_dst & mmq_regs_args::add_part(const ggml_tensor * weights) {
    GGML_ASSERT(n_parts < MMQ_REGS_MAX_PARTS && weights->type == type && weights->ne[0] == n_values);
    mmq_regs_part & part = parts[n_parts++];
    part.x             = (const char *) weights->data;
    part.stride_row    = weights->nb[1];
    part.stride_expert = weights->nb[2];
    part.n_rows        = weights->ne[1];
    return part.dst;
}

#ifdef GGML_USE_HIP

// constant for the duration of the kernel: lets the compiler use scalar loads
typedef const __attribute__((address_space(4))) uint32_t * mmq_regs_const_ptr;

static constexpr int MMQ_REGS_NI = QK8_1/sizeof(int);              // integers per sub-block of 32 values
static constexpr int MMQ_REGS_NY = sizeof(block_q8_1)/sizeof(int); // the same with the scale of src1

static __device__ __forceinline__ uint32_t mmq_regs_load_u32(const void * ptr, const int i) {
    uint32_t v;
    memcpy(&v, (const char *) ptr + 4*i, sizeof(v)); // not always aligned to 4 bytes
    return v;
}

static __device__ __forceinline__ float mmq_regs_byte(const uint32_t v, const int i) {
    return (v >> (8*i)) & 0xffu;
}

static __device__ __forceinline__ int mmq_regs_dot(const int * q, mmq_regs_const_ptr y, const int i0, const int i1) {
    int sum = 0;
#pragma unroll
    for (int i = i0; i < i1; ++i) {
        sum = ggml_cuda_dp4a(q[i], (int) y[i], sum);
    }
    return sum;
}

// The weights of a row that are read per iteration, n_values values in n_bytes bytes:
//   init(x)            reads what all the sub-blocks need
//   load(is, q)        reads the 32 quantized values of the sub-block is, and keeps its scales
//   add_dot(sum, q, y) adds the product of this sub-block with a block_q8_1 of src1
template <ggml_type type> struct mmq_regs_block;

// common part of Q4_K and Q5_K, see dequantize_row_q4_K
template <ggml_type type, typename block> struct mmq_regs_block_k {
    static constexpr int n_values = QK_K;
    static constexpr int n_bytes  = sizeof(block);

    const block * b;
    float2        dm;
    uint32_t      s[3]; // 6 bit scales and mins
    float2        sm;   // scale and min of the sub-block

    __device__ __forceinline__ void init_scales(const char * x) {
        b  = (const block *) x;
        dm = __half22float2(b->dm);
        for (int i = 0; i < 3; ++i) {
            s[i] = mmq_regs_load_u32(b->scales, i);
        }
    }

    __device__ __forceinline__ void load_scales(const int is) {
        const uint32_t scales = is < 4 ? s[0] & 0x3f3f3f3fu : (s[2]        & 0x0f0f0f0fu) | ((s[0] >> 2) & 0x30303030u);
        const uint32_t mins   = is < 4 ? s[1] & 0x3f3f3f3fu : ((s[2] >> 4) & 0x0f0f0f0fu) | ((s[1] >> 2) & 0x30303030u);
        sm = make_float2(dm.x*mmq_regs_byte(scales, is % 4), dm.y*mmq_regs_byte(mins, is % 4));
    }

    // two sub-blocks share the same bytes
    __device__ __forceinline__ uint32_t load_low_bits(const int is, const int i) const {
        return (mmq_regs_load_u32(b->qs, (is/2)*MMQ_REGS_NI + i) >> (4*(is % 2))) & 0x0f0f0f0fu;
    }

    __device__ __forceinline__ float add_dot(const float sum, const int * q, mmq_regs_const_ptr y) const {
        const uint32_t bits = y[0];
        half2 ds_bits;
        memcpy(&ds_bits, &bits, sizeof(ds_bits));
        const float2 ds = mmq_get_y_ds<type>(ds_bits);
        return fmaf(-sm.y, ds.y, fmaf(mmq_regs_dot(q, y + 1, 0, MMQ_REGS_NI), sm.x*ds.x, sum));
    }
};

template <> struct mmq_regs_block<GGML_TYPE_Q4_K> : mmq_regs_block_k<GGML_TYPE_Q4_K, block_q4_K> {
    __device__ __forceinline__ void init(const char * x) {
        init_scales(x);
    }

    __device__ __forceinline__ void load(const int is, int * q) {
        load_scales(is);
#pragma unroll
        for (int i = 0; i < MMQ_REGS_NI; ++i) {
            q[i] = load_low_bits(is, i);
        }
    }
};

template <> struct mmq_regs_block<GGML_TYPE_Q5_K> : mmq_regs_block_k<GGML_TYPE_Q5_K, block_q5_K> {
    uint32_t qh[MMQ_REGS_NI]; // fifth bits of the whole block

    __device__ __forceinline__ void init(const char * x) {
        init_scales(x);
#pragma unroll
        for (int i = 0; i < MMQ_REGS_NI; ++i) {
            qh[i] = mmq_regs_load_u32(b->qh, i);
        }
    }

    __device__ __forceinline__ void load(const int is, int * q) {
        load_scales(is);
#pragma unroll
        for (int i = 0; i < MMQ_REGS_NI; ++i) {
            q[i] = load_low_bits(is, i) | (((qh[i] >> is) & 0x01010101u) << 4);
        }
    }
};

template <> struct mmq_regs_block<GGML_TYPE_Q6_K> {
    static constexpr int n_values = QK_K;
    static constexpr int n_bytes  = sizeof(block_q6_K);

    const block_q6_K * b;
    float              d;
    float2             s; // each scale is for 16 values

    __device__ __forceinline__ void init(const char * x) {
        b = (const block_q6_K *) x;
        d = __half2float(b->d);
    }

    __device__ __forceinline__ void load(const int is, int * q) {
        const int half  = is/4; // 128 values
        const int group = is % 4;
        s = make_float2(d*b->scales[2*is], d*b->scales[2*is + 1]);
#pragma unroll
        for (int i = 0; i < MMQ_REGS_NI; ++i) {
            const uint32_t ql = mmq_regs_load_u32(b->ql, (2*half + group % 2)*MMQ_REGS_NI + i) >> (4*(group/2));
            const uint32_t qh = mmq_regs_load_u32(b->qh, half*MMQ_REGS_NI + i) >> (2*group);
            const uint32_t v  = (ql & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4);
            q[i] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u; // v - 32 for each byte
        }
    }

    __device__ __forceinline__ float add_dot(const float sum, const int * q, mmq_regs_const_ptr y) const {
        const float dot0 = mmq_regs_dot(q, y + 1, 0, MMQ_REGS_NI/2);
        const float dot1 = mmq_regs_dot(q, y + 1, MMQ_REGS_NI/2, MMQ_REGS_NI);
        return fmaf(fmaf(s.y, dot1, s.x*dot0), __uint_as_float(y[0]), sum);
    }
};

template <> struct mmq_regs_block<GGML_TYPE_Q8_0> {
    static constexpr int n_values = QK8_1_MMQ;
    static constexpr int n_bytes  = QK8_1_MMQ/QK8_0*sizeof(block_q8_0);

    const block_q8_0 * b;
    float              d;

    __device__ __forceinline__ void init(const char * x) {
        b = (const block_q8_0 *) x;
    }

    __device__ __forceinline__ void load(const int is, int * q) {
        d = __half2float(b[is].d);
#pragma unroll
        for (int i = 0; i < MMQ_REGS_NI; ++i) {
            q[i] = mmq_regs_load_u32(b[is].qs, i);
        }
    }

    __device__ __forceinline__ float add_dot(const float sum, const int * q, mmq_regs_const_ptr y) const {
        return fmaf(mmq_regs_dot(q, y + 1, 0, MMQ_REGS_NI), d*__uint_as_float(y[0]), sum);
    }
};

// f32 products of a row
template <int max_cols>
static __device__ __forceinline__ void mmq_regs_write_f32(
        const mmq_regs_dst & dst, const int row, const int col, const int n_cols, const float (&sum)[max_cols]) {
#pragma unroll
    for (int j = 0; j < max_cols; ++j) {
        if (j < n_cols) {
            float * ptr = (float *) dst.data + (dst.ids ? dst.ids[col + j] : col + j)*dst.stride + row;
            *ptr = dst.add ? *ptr + sum[j] : sum[j];
        }
    }
}

template <int mask = WARP_SIZE/2>
static __device__ __forceinline__ float mmq_regs_warp_max(float x) {
    x = fmaxf(x, rdna2_shfl_xor<mask>(x));
    if constexpr (mask > 1) {
        x = mmq_regs_warp_max<mask/2>(x);
    }
    return x;
}

template <int mask = WARP_SIZE/2>
static __device__ __forceinline__ float mmq_regs_warp_sum(float x) {
    x += rdna2_shfl_xor<mask>(x);
    if constexpr (mask > 1) {
        x = mmq_regs_warp_sum<mask/2>(x);
    }
    return x;
}

// quantized products of a warp with one column, its rows are a block_q8_1
static __device__ __forceinline__ void mmq_regs_write_q8_1_col(const mmq_regs_dst & dst, const int row, const int col, const float product) {
    static_assert(QK8_1 == WARP_SIZE, "a warp has to write a whole block");

    const float relu = fmaxf(product, 0.0f);
    const float v    = dst.relu_sqr ? relu*relu : product;
    const float amax = mmq_regs_warp_max(fabsf(v));

    // same operations as in quantize_mmq_q8_1
    int8_t   q;
    uint32_t scale;
    if (dst.with_sum) {
        q = roundf(v*q8_1_mmq_set_bs_scale(amax, scale));
        q8_1_mmq_set_bs_sum((int) mmq_regs_warp_sum(q), scale); // small integers, the sum is exact
    } else {
        const float d_inv = 127.0f/amax;
        q     = roundf(v*d_inv);
        scale = __float_as_uint(1.0f/d_inv);
    }

    const int lane = row % QK8_1;
    for (int i = 0; i < dst.n_ids; ++i) {
        const int    dst_col = dst.ids ? dst.ids[col*dst.n_ids + i] : col;
        block_q8_1 * block   = (block_q8_1 *) dst.data + (row/QK8_1)*dst.stride + dst_col;
        block->qs[lane] = q;
        if (lane == 0) {
            memcpy(&block->ds, &scale, sizeof(scale));
        }
    }
}

// Recursive: the compiler does not unroll such a long loop, and an index that is not constant puts the sums in the scratch memory.
template <int j = 0, int max_cols>
static __device__ __forceinline__ void mmq_regs_write_q8_1(
        const mmq_regs_dst & dst, const int row, const int col, const int n_cols, const float (&sum)[max_cols]) {
    if constexpr (j < max_cols) {
        if (j < n_cols) {
            mmq_regs_write_q8_1_col(dst, row, col + j, sum[j]);
            mmq_regs_write_q8_1<j + 1>(dst, row, col, n_cols, sum);
        }
    }
}

// a row of weights times a group of columns of src1
struct mmq_regs_group {
    const char       * x;
    mmq_regs_const_ptr y;
    int                col;
    int                n_cols;
    int                n_blocks;
    int64_t            stride_y; // between the sub-blocks of a column
};

// Part that contains a row, which becomes a row of this part. False after the last row.
// Unrolled: with a variable index, the parameters would be copied to the scratch memory.
template <typename F>
static __device__ __forceinline__ bool mmq_regs_find_part(const mmq_regs_args & args, int & row, const F & select) {
    bool found = false;
#pragma unroll
    for (int i = 0; i < MMQ_REGS_MAX_PARTS; ++i) {
        if (i < args.n_parts && !found) {
            found = row < args.parts[i].n_rows;
            if (found) {
                select(args.parts[i]);
            } else {
                row -= args.parts[i].n_rows;
            }
        }
    }
    return found;
}

template <ggml_type type, bool quantize_dst, int max_cols>
static __device__ __forceinline__ void mmq_regs_mul_group(const mmq_regs_args & args, const mmq_regs_group & g, const int row) {
    using block_t = mmq_regs_block<type>;
    constexpr int n_sub_blocks = block_t::n_values/QK8_1;

    float sum[max_cols] = { 0.0f };

    for (int ib = 0; ib < g.n_blocks; ++ib) {
        block_t block;
        block.init(g.x + ib*block_t::n_bytes);

        // unrolled by two, Q4_K and Q5_K read the same bytes for both
        for (int is0 = 0; is0 < n_sub_blocks; is0 += 2) {
#pragma unroll
            for (int is = is0; is < is0 + 2; ++is) {
                int q[MMQ_REGS_NI];
                block.load(is, q);

                mmq_regs_const_ptr y = g.y + (ib*n_sub_blocks + is)*g.stride_y;
#pragma unroll
                for (int j = 0; j < max_cols; ++j) {
                    sum[j] = block.add_dot(sum[j], q, y + j*MMQ_REGS_NY);
                }
            }
        }
    }

    // only read now, to not keep it in registers during the products
    int          dst_row = rdna2_hide(row);
    mmq_regs_dst dst;
    if (!mmq_regs_find_part(args, dst_row, [&](const mmq_regs_part & part) { dst = part.dst; })) {
        return;
    }
    if constexpr (quantize_dst) {
        mmq_regs_write_q8_1(dst, dst_row, g.col, g.n_cols, sum);
    } else {
        mmq_regs_write_f32(dst, dst_row, g.col, g.n_cols, sum);
    }
}

// 64, 48, 32, 24, 16, 12, 8, 4
static constexpr __host__ __device__ int mmq_regs_next_cols(const int n) {
    return n == 8 ? 4 : n % 3 == 0 ? n*2/3 : n*3/4;
}

static_assert((MMQ_REGS_MAX_COLS_ID - mmq_regs_next_cols(MMQ_REGS_MAX_COLS_ID))*sizeof(block_q8_1) <= MMQ_REGS_SRC1_PADDING,
              "MMQ_REGS_SRC1_PADDING is too small");

// with the smallest number of columns that is enough
template <ggml_type type, bool quantize_dst, int max_cols>
static __device__ __forceinline__ void mmq_regs_mul_group_switch(const mmq_regs_args & args, const mmq_regs_group & g, const int row) {
    if constexpr (max_cols > MMQ_REGS_MIN_COLS) {
        constexpr int next_cols = mmq_regs_next_cols(max_cols);
        if (g.n_cols <= next_cols) {
            mmq_regs_mul_group_switch<type, quantize_dst, next_cols>(args, g, row);
            return;
        }
    }
    mmq_regs_mul_group<type, quantize_dst, max_cols>(args, g, row);
}

// last expert that starts at or before this column
static __device__ __forceinline__ int mmq_regs_find_expert(const int32_t * __restrict__ expert_bounds, const int n_experts, const int col) {
    int lo = 0, hi = n_experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1)/2;
        if (expert_bounds[mid] <= col) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

template <ggml_type type, bool quantize_dst, bool has_experts>
__launch_bounds__(MMQ_REGS_BLOCK_SIZE, 1)
static __global__ void mul_mat_q_regs(const mmq_regs_args args) {
    constexpr int max_cols = has_experts ? MMQ_REGS_MAX_COLS_ID : MMQ_REGS_MAX_COLS;

    const int row = blockIdx.y*MMQ_REGS_BLOCK_SIZE + threadIdx.x;

    const char * x        = args.parts[0].x; // for the lanes after the last row
    int          part_row = row;
    mmq_regs_find_part(args, part_row, [&](const mmq_regs_part & part) { x = part.x + part_row*part.stride_row; });

    mmq_regs_group g;
    g.n_blocks = args.n_values/mmq_regs_block<type>::n_values;
    g.stride_y = (int64_t) args.n_cols*MMQ_REGS_NY;

    int       col      = blockIdx.x*args.cols_per_block;
    const int col_stop = min(col + args.cols_per_block, args.n_cols);
    int       expert   = has_experts ? mmq_regs_find_expert(args.expert_bounds, args.n_experts, col) : 0;

    while (col < col_stop) {
        g.col    = col;
        g.n_cols = min(col_stop - col, max_cols);
        if constexpr (has_experts) {
            while (args.expert_bounds[expert + 1] <= col) {
                expert++;
            }
            g.n_cols = min(g.n_cols, args.expert_bounds[expert + 1] - col);
        }
        g.x = has_experts ? x + expert*args.parts[0].stride_expert : x;
        g.y = (mmq_regs_const_ptr) (args.y + (int64_t) col*MMQ_REGS_NY);

        mmq_regs_mul_group_switch<type, quantize_dst, max_cols>(args, g, row);
        col += g.n_cols;
    }
}

static int mmq_regs_div_up(const int a, const int b) {
    return (a + b - 1)/b;
}

template <ggml_type type>
static void launch_mul_mat_q_regs(mmq_regs_args args, cudaStream_t stream) {
    const bool has_experts = args.expert_bounds != nullptr;
    GGML_ASSERT(!has_experts || args.n_parts == 1);

    int n_rows = 0;
    for (int i = 0; i < args.n_parts; ++i) {
        GGML_ASSERT(!args.quantize_dst || args.parts[i].n_rows % QK8_1 == 0);
        n_rows += args.parts[i].n_rows;
    }
    args.cols_per_block = has_experts ?
        std::max(MMQ_REGS_MIN_COLS, mmq_regs_div_up(args.n_cols, MMQ_REGS_N_BLOCKS_ID)) : MMQ_REGS_MAX_COLS;

    const dim3 grid(mmq_regs_div_up(args.n_cols, args.cols_per_block), mmq_regs_div_up(n_rows, MMQ_REGS_BLOCK_SIZE), 1);
    const auto launch = [&](auto kernel) { kernel<<<grid, MMQ_REGS_BLOCK_SIZE, 0, stream>>>(args); };
    if (args.quantize_dst) {
        has_experts ? launch(mul_mat_q_regs<type, true,  true>) : launch(mul_mat_q_regs<type, true,  false>);
    } else {
        has_experts ? launch(mul_mat_q_regs<type, false, true>) : launch(mul_mat_q_regs<type, false, false>);
    }
}

void ggml_cuda_mmq_regs(const mmq_regs_args & args, cudaStream_t stream) {
    switch (args.type) {
        case GGML_TYPE_Q4_K: launch_mul_mat_q_regs<GGML_TYPE_Q4_K>(args, stream); break;
        case GGML_TYPE_Q5_K: launch_mul_mat_q_regs<GGML_TYPE_Q5_K>(args, stream); break;
        case GGML_TYPE_Q6_K: launch_mul_mat_q_regs<GGML_TYPE_Q6_K>(args, stream); break;
        case GGML_TYPE_Q8_0: launch_mul_mat_q_regs<GGML_TYPE_Q8_0>(args, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

#else

void ggml_cuda_mmq_regs(const mmq_regs_args &, cudaStream_t) {
    GGML_ABORT("fatal error");
}

#endif // GGML_USE_HIP

void ggml_cuda_mul_mat_q_regs(const mmq_args & args, cudaStream_t stream) {
    const size_t ts = ggml_type_size(args.type_x);

    mmq_regs_args regs;
    regs.type          = args.type_x;
    regs.y             = args.y;
    regs.n_values      = args.ncols_x;
    regs.n_cols        = args.ncols_y;
    regs.expert_bounds = args.expert_bounds;
    regs.n_experts     = args.nchannels_x;

    regs.n_parts = 1;
    mmq_regs_part & part = regs.parts[0];
    part.x             = args.x;
    part.stride_row    = args.stride_row_x*ts;
    part.stride_expert = args.stride_channel_x*ts;
    part.n_rows        = args.nrows_x;
    part.dst.data      = args.dst;
    part.dst.stride    = args.nrows_dst;
    part.dst.ids       = args.ids_dst;

    ggml_cuda_mmq_regs(regs, stream);
}
