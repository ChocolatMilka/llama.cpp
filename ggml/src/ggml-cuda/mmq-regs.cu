#include "mmq-regs.cuh"

#include <algorithm>
#include <cstring>

// Quantized matrix multiplication for the AMD GPUs that have an int8 dot product but no matrix instructions (RDNA2).
//
// A thread owns a row of src0 and keeps its weights in registers, without shared memory. The columns of src1 only depend on the
// block, so the compiler reads them once for the whole warp, into scalar registers. The warps of a block share the scalar cache.
// For GGML_OP_MUL_MAT_ID the columns are sorted by expert and the blocks get the same number of them, whatever the experts.

static constexpr int MMQ_REGS_BLOCK_SIZE = 128; // rows per block

// Columns per read of the weights. More columns take more registers, so fewer blocks run at the same time. It is still better for
// the experts: a few of them get most of the tokens, and their weights can be in the host memory if the VRAM is full.
static constexpr int MMQ_REGS_MIN_COLS    = 4;
static constexpr int MMQ_REGS_MAX_COLS    = 16;
static constexpr int MMQ_REGS_MAX_COLS_ID = 64;

// GGML_OP_MUL_MAT_ID: number of blocks that share the columns of all the experts
static constexpr int MMQ_REGS_N_BLOCKS_ID = 24;

bool ggml_cuda_mmq_regs_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const int cc) {
    if (!GGML_CUDA_CC_IS_RDNA2(cc) || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ids && (src0->ne[2] != 1 || src1->ne[2] != 1)) {
        return false;
    }
    // with a few tokens there are not enough blocks to fill the GPU
    const int64_t n_tokens = ids ? src1->ne[2] : src1->ne[1];
    if (n_tokens <= MMQ_REGS_MAX_COLS) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        case GGML_TYPE_Q8_0:
            return src0->ne[0] % QK8_1_MMQ == 0;
        default:
            return false;
    }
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

// a row of src0 times a group of columns of src1
struct mmq_regs_group {
    const char       * x;
    mmq_regs_const_ptr y;
    const int32_t    * ids_dst; // nullptr: the columns of dst are in the same order
    float            * dst;
    int                n_cols;
    int                n_blocks;
    int64_t            stride_y; // between the sub-blocks of a column
    int64_t            stride_dst;
    bool               write;    // false for the lanes after the last row
};

template <ggml_type type, int max_cols>
static __device__ __forceinline__ void mmq_regs_mul_group(const mmq_regs_group & g) {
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

    if (!g.write) {
        return;
    }
#pragma unroll
    for (int j = 0; j < max_cols; ++j) {
        if (j < g.n_cols) {
            g.dst[(g.ids_dst ? g.ids_dst[j] : j)*g.stride_dst] = sum[j];
        }
    }
}

// 64, 48, 32, 24, 16, 12, 8, 4
static constexpr __host__ __device__ int mmq_regs_next_cols(const int n) {
    return n == 8 ? 4 : n % 3 == 0 ? n*2/3 : n*3/4;
}

static_assert((MMQ_REGS_MAX_COLS_ID - mmq_regs_next_cols(MMQ_REGS_MAX_COLS_ID))*sizeof(block_q8_1) <= MMQ_REGS_SRC1_PADDING,
              "MMQ_REGS_SRC1_PADDING is too small");

// with the smallest number of columns that is enough
template <ggml_type type, int max_cols>
static __device__ __forceinline__ void mmq_regs_mul_group_switch(const mmq_regs_group & g) {
    if constexpr (max_cols > MMQ_REGS_MIN_COLS) {
        constexpr int next_cols = mmq_regs_next_cols(max_cols);
        if (g.n_cols <= next_cols) {
            mmq_regs_mul_group_switch<type, next_cols>(g);
            return;
        }
    }
    mmq_regs_mul_group<type, max_cols>(g);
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

template <ggml_type type, int max_cols>
__launch_bounds__(MMQ_REGS_BLOCK_SIZE, 1)
static __global__ void mul_mat_q_regs(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst, const int n_blocks, const int nrows_x,
        const int ncols, const int cols_per_block, const int n_experts,
        const int64_t stride_row_x, const int64_t stride_expert_x, const int64_t stride_dst) {
    const int row = blockIdx.y*MMQ_REGS_BLOCK_SIZE + threadIdx.x;

    mmq_regs_group g;
    g.n_blocks   = n_blocks;
    g.stride_y   = (int64_t) ncols*MMQ_REGS_NY;
    g.stride_dst = stride_dst;
    g.write      = row < nrows_x;

    x += min(row, nrows_x - 1)*stride_row_x;

    int       col      = blockIdx.x*cols_per_block;
    const int col_stop = min(col + cols_per_block, ncols);
    int       expert   = ids_dst ? mmq_regs_find_expert(expert_bounds, n_experts, col) : 0;

    while (col < col_stop) {
        g.n_cols = min(col_stop - col, max_cols);
        if (ids_dst) {
            while (expert_bounds[expert + 1] <= col) {
                expert++;
            }
            g.n_cols = min(g.n_cols, expert_bounds[expert + 1] - col);
        }

        g.x       = x + expert*stride_expert_x;
        g.y       = (mmq_regs_const_ptr) (y + (int64_t) col*MMQ_REGS_NY);
        g.ids_dst = ids_dst ? ids_dst + col : nullptr;
        g.dst     = dst + row + (ids_dst ? 0 : col*stride_dst);

        mmq_regs_mul_group_switch<type, max_cols>(g);
        col += g.n_cols;
    }
}

static int64_t mmq_regs_div_up(const int64_t a, const int64_t b) {
    return (a + b - 1)/b;
}

template <ggml_type type>
static void launch_mul_mat_q_regs(const mmq_args & args, cudaStream_t stream) {
    const size_t ts       = ggml_type_size(type);
    const int    n_blocks = args.ncols_x/mmq_regs_block<type>::n_values;

    const int cols_per_block = args.ids_dst ?
        std::max<int64_t>(MMQ_REGS_MIN_COLS, mmq_regs_div_up(args.ncols_y, MMQ_REGS_N_BLOCKS_ID)) : MMQ_REGS_MAX_COLS;

    const dim3 grid(mmq_regs_div_up(args.ncols_y, cols_per_block), mmq_regs_div_up(args.nrows_x, MMQ_REGS_BLOCK_SIZE), 1);

    const auto launch = [&](auto kernel) {
        kernel<<<grid, MMQ_REGS_BLOCK_SIZE, 0, stream>>>
            (args.x, args.y, args.ids_dst, args.expert_bounds, args.dst, n_blocks, args.nrows_x, args.ncols_y, cols_per_block,
             args.nchannels_x, args.stride_row_x*ts, args.stride_channel_x*ts, args.nrows_dst);
    };
    if (args.ids_dst) {
        launch(mul_mat_q_regs<type, MMQ_REGS_MAX_COLS_ID>);
    } else {
        launch(mul_mat_q_regs<type, MMQ_REGS_MAX_COLS>);
    }
}

void ggml_cuda_mul_mat_q_regs(const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q4_K: launch_mul_mat_q_regs<GGML_TYPE_Q4_K>(args, stream); break;
        case GGML_TYPE_Q5_K: launch_mul_mat_q_regs<GGML_TYPE_Q5_K>(args, stream); break;
        case GGML_TYPE_Q6_K: launch_mul_mat_q_regs<GGML_TYPE_Q6_K>(args, stream); break;
        case GGML_TYPE_Q8_0: launch_mul_mat_q_regs<GGML_TYPE_Q8_0>(args, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

#else

void ggml_cuda_mul_mat_q_regs(const mmq_args &, cudaStream_t) {
    GGML_ABORT("fatal error");
}

#endif // GGML_USE_HIP
