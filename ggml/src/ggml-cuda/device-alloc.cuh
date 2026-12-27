#pragma once

#include "common.cuh"

// Device memory of the buffers and of the pools.
//
// When the VRAM is full, Windows keeps the first allocations and moves the last ones to system memory: the KV cache and the compute buffers, which every token reads.
// With GGML_CUDA_RESERVE_MB, a block of this size is allocated before the weights and the next allocations are placed in it, so the end of the weights is moved instead.
cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device);
cudaError_t ggml_cuda_device_free(void * ptr);
