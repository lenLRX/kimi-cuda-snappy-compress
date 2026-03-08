// Copyright 2025 - Kimi CUDA Snappy Implementation
// Host-side interface and utility functions

#include "kimi_cuda_snappy.h"
#include <cuda_runtime.h>
#include <cstring>

namespace kimi_cuda_snappy {

// Global configuration
static CudaSnappyConfig g_config;
static bool g_profiling_enabled = false;
static PerfStats g_last_stats = {};

// Set/get configuration
void SetConfig(const CudaSnappyConfig& config) {
    g_config = config;
}

const CudaSnappyConfig& GetConfig() {
    return g_config;
}

// Profiling control
void SetProfilingEnabled(bool enabled) {
    g_profiling_enabled = enabled;
}

bool IsProfilingEnabled() {
    return g_profiling_enabled;
}

PerfStats GetLastPerfStats() {
    return g_last_stats;
}

// Memory management helpers
Status GpuMalloc(void** ptr, size_t size) {
    cudaError_t error = cudaMalloc(ptr, size);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

Status GpuMallocHost(void** ptr, size_t size) {
    cudaError_t error = cudaMallocHost(ptr, size);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

Status GpuFree(void* ptr) {
    if (!ptr) return Status::kOk;
    cudaError_t error = cudaFree(ptr);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

Status GpuFreeHost(void* ptr) {
    if (!ptr) return Status::kOk;
    cudaError_t error = cudaFreeHost(ptr);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

Status GpuMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind) {
    cudaError_t error = cudaMemcpy(dst, src, size, kind);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

Status GpuSynchronize() {
    cudaError_t error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

int GetDeviceCount() {
    int count = 0;
    cudaGetDeviceCount(&count);
    return count;
}

Status GetDeviceProperties(cudaDeviceProp* prop, int device) {
    if (!prop) return Status::kInvalidInput;
    cudaError_t error = cudaGetDeviceProperties(prop, device);
    if (error != cudaSuccess) {
        return Status::kCudaError;
    }
    return Status::kOk;
}

// Validation function (CPU implementation)
bool IsValidCompressedBuffer(const char* compressed, size_t compressed_length) {
    if (!compressed || compressed_length == 0) {
        return false;
    }
    
    // Parse the uncompressed length
    size_t uncompressed_len = 0;
    size_t ip = 0;
    size_t shift = 0;
    
    while (ip < compressed_length && ip < 5) {
        uint8_t byte = static_cast<uint8_t>(compressed[ip++]);
        uncompressed_len |= static_cast<size_t>(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0) {
            break;
        }
        shift += 7;
    }
    
    if (ip >= compressed_length) {
        return false;  // Incomplete varint
    }
    
    // Validate the rest of the stream
    size_t op = 0;
    
    while (ip < compressed_length) {
        if (ip >= compressed_length) {
            return false;
        }
        
        uint8_t tag = static_cast<uint8_t>(compressed[ip++]);
        uint8_t tag_type = tag & 3;
        
        if (tag_type == 0) {
            // Literal
            size_t len = (tag >> 2) + 1;
            if (len > 60) {
                size_t extra_bytes = len - 60;
                if (ip + extra_bytes > compressed_length) {
                    return false;
                }
                len = 0;
                for (size_t i = 0; i < extra_bytes; i++) {
                    len |= static_cast<size_t>(static_cast<uint8_t>(compressed[ip++])) << (i * 8);
                }
                len++;
            }
            
            if (ip + len > compressed_length) {
                return false;
            }
            ip += len;
            op += len;
            
        } else {
            // Copy
            size_t len;
            if (tag_type == 1) {
                len = ((tag >> 2) & 7) + 4;
            } else {
                len = (tag >> 2) + 1;
            }
            
            size_t offset_bytes = tag_type;
            if (tag_type == 1) offset_bytes = 1;
            else if (tag_type == 2) offset_bytes = 2;
            else if (tag_type == 3) offset_bytes = 4;
            
            if (ip + offset_bytes > compressed_length) {
                return false;
            }
            
            size_t offset = 0;
            if (tag_type == 1) {
                offset = ((tag >> 5) << 8) | static_cast<uint8_t>(compressed[ip]);
            } else if (tag_type == 2) {
                offset = static_cast<uint8_t>(compressed[ip]) | 
                        (static_cast<uint8_t>(compressed[ip + 1]) << 8);
            } else {
                offset = static_cast<uint8_t>(compressed[ip]) | 
                        (static_cast<uint8_t>(compressed[ip + 1]) << 8) |
                        (static_cast<uint8_t>(compressed[ip + 2]) << 16) |
                        (static_cast<uint8_t>(compressed[ip + 3]) << 24);
            }
            ip += offset_bytes;
            
            if (offset == 0 || offset > op) {
                return false;
            }
            
            op += len;
        }
    }
    
    return op == uncompressed_len;
}

// C-compatible interface
extern "C" {

// Compression
int kimicuda_snappy_compress(const char* input, size_t input_length,
                              char* compressed, size_t* compressed_length) {
    auto status = Compress(input, input_length, compressed, compressed_length);
    return static_cast<int>(status);
}

// Decompression
int kimicuda_snappy_uncompress(const char* compressed, size_t compressed_length,
                                char* uncompressed, size_t* uncompressed_length) {
    auto status = Uncompress(compressed, compressed_length, uncompressed, uncompressed_length);
    return static_cast<int>(status);
}

// Get uncompressed length
int kimicuda_snappy_get_uncompressed_length(const char* compressed, 
                                             size_t compressed_length,
                                             size_t* result) {
    if (GetUncompressedLength(compressed, compressed_length, result)) {
        return static_cast<int>(Status::kOk);
    }
    return static_cast<int>(Status::kInvalidInput);
}

// Max compressed length
size_t kimicuda_snappy_max_compressed_length(size_t source_bytes) {
    return MaxCompressedLength(source_bytes);
}

// Validation
int kimicuda_snappy_validate(const char* compressed, size_t compressed_length) {
    return IsValidCompressedBuffer(compressed, compressed_length) ? 1 : 0;
}

}  // extern "C"

}  // namespace kimi_cuda_snappy
