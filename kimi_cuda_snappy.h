// Copyright 2025 - Kimi CUDA Snappy Implementation
// A CUDA-accelerated implementation of Google Snappy compression

#ifndef KIMI_CUDA_SNAPPY_H_
#define KIMI_CUDA_SNAPPY_H_

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace kimi_cuda_snappy {

// Status codes for operations
enum class Status {
    kOk = 0,
    kInvalidInput,
    kBufferTooSmall,
    kCudaError,
    kDecompressionError,
    kCompressionError,
};

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            return Status::kCudaError; \
        } \
    } while(0)

// Device error checking macro
#define CUDA_DCHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            return; \
        } \
    } while(0)

// ------------------------------------------------------------------------
// Basic compression/decompression routines
// ------------------------------------------------------------------------

// Compress data using CUDA
// input: pointer to uncompressed data
// input_length: length of uncompressed data
// compressed: pointer to output buffer (must be pre-allocated)
// compressed_length: input: max size of output buffer
//                    output: actual size of compressed data
Status Compress(const char* input, size_t input_length,
                char* compressed, size_t* compressed_length);

// Decompress data using CUDA
// compressed: pointer to compressed data
// compressed_length: length of compressed data
// uncompressed: pointer to output buffer (must be pre-allocated)
// uncompressed_length: input: expected size of uncompressed data
//                      output: actual size of uncompressed data
Status Uncompress(const char* compressed, size_t compressed_length,
                  char* uncompressed, size_t* uncompressed_length);

// Get the uncompressed length from the compressed header
// Returns false if the header is invalid
bool GetUncompressedLength(const char* compressed, size_t compressed_length,
                           size_t* result);

// Returns the maximal size of the compressed representation
size_t MaxCompressedLength(size_t source_bytes);

// Validate compressed buffer without full decompression
bool IsValidCompressedBuffer(const char* compressed, size_t compressed_length);

// ------------------------------------------------------------------------
// Host-device memory management helpers
// ------------------------------------------------------------------------

// Allocate GPU memory with error checking
Status GpuMalloc(void** ptr, size_t size);
Status GpuMallocHost(void** ptr, size_t size);

// Free GPU memory
Status GpuFree(void* ptr);
Status GpuFreeHost(void* ptr);

// Copy data between host and device
Status GpuMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind);

// Synchronize device
Status GpuSynchronize();

// Get GPU device properties
int GetDeviceCount();
Status GetDeviceProperties(cudaDeviceProp* prop, int device);

// ------------------------------------------------------------------------
// Tuning parameters (can be adjusted for specific GPUs)
// ------------------------------------------------------------------------

struct CudaSnappyConfig {
    // Decompression settings
    int decompress_block_size = 256;       // Threads per block for decompression
    int decompress_items_per_thread = 4;   // Items processed per thread
    
    // Compression settings
    int compress_block_size = 256;         // Threads per block for compression
    int compress_warp_size = 32;           // Warp size for compression
    
    // Batch processing
    int max_concurrent_blocks = 0;         // 0 = auto (based on GPU)
    size_t batch_size_threshold = 64 * 1024; // Minimum size for batch processing
    
    // Memory settings
    size_t pinned_buffer_size = 16 * 1024 * 1024; // 16MB pinned buffer
};

// Set global configuration
void SetConfig(const CudaSnappyConfig& config);
const CudaSnappyConfig& GetConfig();

// ------------------------------------------------------------------------
// Performance metrics
// ------------------------------------------------------------------------

struct PerfStats {
    float kernel_time_ms;          // GPU kernel execution time
    float memcpy_h2d_time_ms;      // Host to device copy time
    float memcpy_d2h_time_ms;      // Device to host copy time
    float total_time_ms;           // Total time
    size_t bytes_processed;        // Total bytes processed
    float throughput_gbps;         // GB/s achieved
};

// Enable/disable performance profiling
void SetProfilingEnabled(bool enabled);
bool IsProfilingEnabled();

// Get last operation statistics (if profiling enabled)
PerfStats GetLastPerfStats();

}  // namespace kimi_cuda_snappy

#endif  // KIMI_CUDA_SNAPPY_H_
