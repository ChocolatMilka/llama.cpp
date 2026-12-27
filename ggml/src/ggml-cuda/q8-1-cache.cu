#include "q8-1-cache.cuh"
#include "device-alloc.cuh"

#include <algorithm>

bool ggml_cuda_q8_1_cache::slot::matches(const ggml_tensor * src1, bool ds_f32) const {
    return data == src1->data && this->ds_f32 == ds_f32 &&
        std::equal(ne, ne + GGML_MAX_DIMS, src1->ne) && std::equal(nb, nb + GGML_MAX_DIMS, src1->nb);
}

ggml_cuda_q8_1_cache::~ggml_cuda_q8_1_cache() {
    if (buf != nullptr) {
        CUDA_CHECK(ggml_cuda_device_free(buf));
    }
}

void ggml_cuda_q8_1_cache::clear() {
    for (slot & s : slots) {
        s.data = nullptr;
    }
}

void ggml_cuda_q8_1_cache::invalidate(const ggml_tensor * written) {
    const char * beg = (const char *) written->data;
    const char * end = beg + ggml_nbytes(written);
    for (slot & s : slots) {
        if (s.data != nullptr && beg < s.data + s.size && s.data < end) {
            s.data = nullptr;
        }
    }
}

char * ggml_cuda_q8_1_cache::get(const ggml_tensor * src1, bool ds_f32, int device, bool & found) {
    for (int i = 0; i < n_slots; ++i) {
        if (slots[i].matches(src1, ds_f32)) {
            found = true;
            return buf + i*slot_size;
        }
    }
    if (buf == nullptr) {
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &buf, n_slots*slot_size, device));
    }

    const int i = next;
    next = (next + 1) % n_slots;

    slot & s = slots[i];
    s.data   = (const char *) src1->data;
    s.size   = ggml_nbytes(src1);
    s.ds_f32 = ds_f32;
    std::copy(src1->ne, src1->ne + GGML_MAX_DIMS, s.ne);
    std::copy(src1->nb, src1->nb + GGML_MAX_DIMS, s.nb);

    found = false;
    return buf + i*slot_size;
}
