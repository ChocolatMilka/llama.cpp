#pragma once

#include "ggml.h"

// Keeps the last small src1 quantized by the mmvq kernels: several weights are often multiplied by the same vector.
// Only for the main stream. An entry is valid until a node writes to the memory of its src1.
struct ggml_cuda_q8_1_cache {
    static constexpr int    n_slots   = 4;
    static constexpr size_t slot_size = 64*1024;

    ggml_cuda_q8_1_cache() = default;
    ggml_cuda_q8_1_cache(const ggml_cuda_q8_1_cache &) = delete;
    ggml_cuda_q8_1_cache & operator=(const ggml_cuda_q8_1_cache &) = delete;
    ~ggml_cuda_q8_1_cache();

    void clear();
    void invalidate(const ggml_tensor * written);

    // returns the buffer for the quantized src1, `found` is true if it is already filled
    char * get(const ggml_tensor * src1, bool ds_f32, int device, bool & found);

private:
    struct slot {
        const char * data = nullptr; // nullptr: empty
        size_t       size = 0;
        int64_t      ne[GGML_MAX_DIMS];
        size_t       nb[GGML_MAX_DIMS];
        bool         ds_f32;

        bool matches(const ggml_tensor * src1, bool ds_f32) const;
    };

    slot   slots[n_slots];
    char * buf  = nullptr;
    int    next = 0;
};
