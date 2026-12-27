#include "device-alloc.cuh"
#include "ggml-impl.h"

#include <map>
#include <mutex>

static cudaError_t ggml_cuda_device_malloc_raw(void ** ptr, size_t size, int device) {
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

struct ggml_cuda_reserve {
    static constexpr size_t min_weights_size = 1024ull*1024*1024; // larger allocations are the weights
    static constexpr size_t alignment        = 4096;

    std::mutex               mutex;
    char                   * base    = nullptr;
    size_t                   size    = 0;
    int                      device  = -1;
    void                   * weights = nullptr; // the reserve lives as long as these weights
    std::map<size_t, size_t> used;              // offset -> size

    void init(int dev) {
        const char * env = getenv("GGML_CUDA_RESERVE_MB");
        const int    mb  = env ? atoi(env) : 0;
        if (mb <= 0) {
            return;
        }
        size = (size_t) mb*1024*1024;
        if (cudaMalloc(&base, size) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: failed to reserve %d MiB on device %d\n", __func__, mb, dev);
            base = nullptr;
            return;
        }
        device = dev;
    }

    // first fit, nullptr if there is no room
    void * alloc(size_t n, int dev) {
        if (base == nullptr || dev != device || n > size) {
            return nullptr;
        }
        n = GGML_PAD(std::max<size_t>(n, 1), alignment);
        size_t offs = 0;
        for (const auto & [used_offs, used_size] : used) {
            if (used_offs - offs >= n) {
                break;
            }
            offs = used_offs + used_size;
        }
        if (offs + n > size) {
            GGML_LOG_DEBUG("%s: no room for %.2f MiB\n", __func__, n/1024.0/1024.0);
            return nullptr;
        }
        used[offs] = n;
        return base + offs;
    }

    // returns false if ptr is not in the reserve
    bool free(void * ptr) {
        if (base == nullptr || (char *) ptr < base || (char *) ptr >= base + size) {
            return false;
        }
        // same guarantee as cudaFree: the pending work is done before the memory is used again
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        used.erase((char *) ptr - base);
        return true;
    }

    void release_if_unused() {
        if (base != nullptr && weights == nullptr && used.empty()) {
            CUDA_CHECK(cudaFree(base));
            base = nullptr;
        }
    }
};

static ggml_cuda_reserve & ggml_cuda_get_reserve() {
    static ggml_cuda_reserve reserve;
    return reserve;
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);

    ggml_cuda_reserve & reserve = ggml_cuda_get_reserve();
    std::lock_guard<std::mutex> lock(reserve.mutex);

    if (reserve.base == nullptr && size >= ggml_cuda_reserve::min_weights_size) {
        reserve.init(device);
        const cudaError_t err = ggml_cuda_device_malloc_raw(ptr, size, device);
        reserve.weights = err == cudaSuccess ? *ptr : nullptr;
        reserve.release_if_unused();
        return err;
    }

    *ptr = reserve.alloc(size, device);
    return *ptr != nullptr ? cudaSuccess : ggml_cuda_device_malloc_raw(ptr, size, device);
}

cudaError_t ggml_cuda_device_free(void * ptr) {
    ggml_cuda_reserve & reserve = ggml_cuda_get_reserve();
    std::lock_guard<std::mutex> lock(reserve.mutex);

    const cudaError_t err = reserve.free(ptr) ? cudaSuccess : cudaFree(ptr);
    if (ptr == reserve.weights) {
        reserve.weights = nullptr;
    }
    reserve.release_if_unused();
    return err;
}
