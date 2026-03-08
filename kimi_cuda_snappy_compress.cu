// Copyright 2025 - Kimi CUDA Snappy Implementation
// CUDA compression kernels and host interface

#include "kimi_cuda_snappy.h"
#include "kimi_cuda_snappy_internal.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace kimi_cuda_snappy {

// Maximum compressed length calculation
size_t MaxCompressedLength(size_t source_bytes) {
    // Worst case: 32 + source_bytes + source_bytes/6
    return 32 + source_bytes + source_bytes / 6;
}

// Improved compression kernel
__global__ void CompressKernelSimple(
    const uint8_t** inputs,
    const size_t* input_sizes,
    uint8_t** outputs,
    size_t* output_sizes,
    size_t num_blocks,
    int* error_flags) {
    
    const size_t block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (block_idx >= num_blocks) return;
    
    const uint8_t* input = inputs[block_idx];
    size_t input_size = input_sizes[block_idx];
    uint8_t* output = outputs[block_idx];
    size_t max_output_size = output_sizes[block_idx];
    
    // Output pointer
    uint8_t* op = output;
    
    // Write uncompressed length as varint
    size_t remaining = input_size;
    while (remaining >= 128) {
        *op++ = static_cast<uint8_t>((remaining & 0x7f) | 0x80);
        remaining >>= 7;
    }
    *op++ = static_cast<uint8_t>(remaining);
    
    // Handle empty input
    if (input_size == 0) {
        output_sizes[block_idx] = op - output;
        return;
    }
    
    // For very small inputs (<= 15 bytes), just emit as one literal
    if (input_size <= 15) {
        op = EmitLiteral(op, input, input_size);
        output_sizes[block_idx] = op - output;
        return;
    }
    
    // Hash table for match finding
    const size_t kTableSize = 4096;
    uint16_t hash_table[kTableSize];
    
    // Clear hash table
    for (size_t i = 0; i < kTableSize; i++) {
        hash_table[i] = 0;
    }
    
    const uint32_t mask = static_cast<uint32_t>(kTableSize - 1);
    
    // Compression state
    const uint8_t* const input_end = input + input_size;
    const uint8_t* next_emit = input;
    
    // Need at least 15 bytes margin for safe match finding
    const size_t kInputMargin = 15;
    const uint8_t* ip_limit = (input_size > kInputMargin) 
                              ? input + input_size - kInputMargin 
                              : input + 1;
    
    const uint8_t* ip = input + 1;
    
    while (ip < ip_limit) {
        // Current position in the block (used for 64KB window check)
        size_t ip_pos = ip - input;
        
        // Load 4 bytes for hashing
        uint32_t dword = Load32LE(ip);
        uint32_t hash = HashBytes(dword, mask);
        
        // Look up in hash table
        uint16_t candidate_offset = hash_table[hash];
        const uint8_t* candidate = input + candidate_offset;
        
        // Store current position (wraps around at 64KB)
        hash_table[hash] = static_cast<uint16_t>(ip_pos);
        
        // Check for 4-byte match
        // The match must be within the last 64KB (valid offset range for snappy)
        // We need to verify the candidate is valid by checking:
        // 1. candidate_offset != 0 (not empty slot)
        // 2. The actual offset (ip_pos - candidate_offset) is within 64KB
        //    BUT we need to handle 16-bit wraparound correctly
        
        bool valid_candidate = false;
        if (candidate_offset != 0 && candidate_offset < ip_pos) {
            size_t actual_offset = ip_pos - candidate_offset;
            // Only valid if the actual offset fits in 16 bits (snappy constraint)
            // AND the candidate_offset hasn't wrapped around from a future position
            if (actual_offset <= 65535) {
                valid_candidate = true;
            }
        }
        
        if (valid_candidate && Load32LE(candidate) == dword) {
            
            // Found a match - emit literal first
            size_t literal_len = ip - next_emit;
            if (literal_len > 0) {
                op = EmitLiteral(op, next_emit, literal_len);
            }
            
            // Find full match length
            const uint8_t* match_start = ip;
            const uint8_t* candidate_start = candidate;
            
            // Extend forward (max match length is 64 bytes for snappy)
            ip += 4;
            candidate += 4;
            while (ip < input_end && *candidate == *ip && (ip - match_start) < 64) {
                ip++;
                candidate++;
            }
            
            size_t match_len = ip - match_start;
            size_t offset = match_start - candidate_start;
            
            // Emit copy (offset must fit in 16 bits for snappy format)
            op = EmitCopy(op, offset, match_len);
            
            next_emit = ip;
            
            // Update hash table for positions we skipped
            if (ip < ip_limit) {
                for (int i = 0; i < 4 && ip + i < ip_limit; i++) {
                    uint32_t h = HashBytes(Load32LE(ip + i), mask);
                    hash_table[h] = static_cast<uint16_t>((ip + i) - input);
                }
            }
            ip += 4;
        } else {
            ip++;
        }
        
        // Check output buffer
        if (static_cast<size_t>(op - output) >= max_output_size - 100) {
            error_flags[block_idx] = 1;
            return;
        }
    }
    
    // Emit remaining bytes as literal
    if (next_emit < input_end) {
        size_t remaining_literal = input_end - next_emit;
        op = EmitLiteral(op, next_emit, remaining_literal);
    }
    
    output_sizes[block_idx] = op - output;
}

// Warp-level parallel compression kernel
// One warp (32 threads) cooperates to compress one 64KB block
// Thread 0 (leader) drives the main loop, other threads help with parallel tasks
__global__ void CompressBlockKernel(
    const uint8_t** inputs,
    const size_t* input_sizes,
    uint8_t** outputs,
    size_t* output_sizes,
    int* error_flags,
    size_t num_blocks) {
    
    // Each warp processes one 64KB block
    // Warp ID identifies which block this warp processes
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane_id = threadIdx.x % 32;
    
    if (warp_id >= num_blocks) return;
    
    // Shared memory for hash table - one per warp
    // 4 warps per block max * 8KB = 32KB shared memory
    __shared__ uint16_t shared_hash_table[4][4096];
    uint16_t* hash_table = shared_hash_table[warp_id % 4];
    
    const uint8_t* input = inputs[warp_id];
    size_t input_size = input_sizes[warp_id];
    uint8_t* output = outputs[warp_id];
    int* error_flag = &error_flags[warp_id];
    
    // Clear hash table cooperatively (all 32 threads in warp)
    #pragma unroll
    for (int i = lane_id; i < 4096; i += 32) {
        hash_table[i] = 0;
    }
    // Warp-level sync (no __syncthreads needed within warp)
    __syncwarp();
    
    // Only lane 0 does the serial compression
    // Other lanes could help with parallel tasks
    if (lane_id == 0) {
        uint8_t* op = output;
        
        // Handle empty input
        if (input_size == 0) {
            output_sizes[warp_id] = 0;
            return;
        }
        
        // For very small inputs (<= 15 bytes), just emit as one literal
        if (input_size <= 15) {
            op = EmitLiteral(op, input, input_size);
            output_sizes[warp_id] = op - output;
            return;
        }
        
        const uint32_t mask = 4095;  // 4096 - 1
        const uint8_t* const input_end = input + input_size;
        const uint8_t* next_emit = input;
        
        const size_t kInputMargin = 15;
        const uint8_t* ip_limit = (input_size > kInputMargin) 
                                  ? input + input_size - kInputMargin 
                                  : input + 1;
        
        const uint8_t* ip = input + 1;
        
        while (ip < ip_limit) {
            uint32_t dword = Load32LE(ip);
            uint32_t hash = HashBytes(dword, mask);
            
            uint16_t candidate_offset = hash_table[hash];
            const uint8_t* candidate = input + candidate_offset;
            
            hash_table[hash] = static_cast<uint16_t>(ip - input);
            
            bool valid_candidate = candidate_offset != 0 && 
                                   candidate_offset < (ip - input) &&
                                   (ip - input - candidate_offset) <= 65535;
            
            if (valid_candidate && Load32LE(candidate) == dword) {
                // Found match
                size_t literal_len = ip - next_emit;
                if (literal_len > 0) {
                    op = EmitLiteral(op, next_emit, literal_len);
                }
                
                const uint8_t* match_start = ip;
                const uint8_t* candidate_start = candidate;
                
                ip += 4;
                candidate += 4;
                while (ip < input_end && *candidate == *ip && (ip - match_start) < 64) {
                    ip++;
                    candidate++;
                }
                
                size_t match_len = ip - match_start;
                size_t offset = match_start - candidate_start;
                
                op = EmitCopy(op, offset, match_len);
                
                next_emit = ip;
                
                if (ip < ip_limit) {
                    for (int i = 0; i < 4 && ip + i < ip_limit; i++) {
                        uint32_t h = HashBytes(Load32LE(ip + i), mask);
                        hash_table[h] = static_cast<uint16_t>((ip + i) - input);
                    }
                }
                ip += 4;
            } else {
                ip++;
            }
            
            // Check output buffer
            size_t max_compressed = 32 + input_size + input_size / 6;
            if (static_cast<size_t>(op - output) >= max_compressed - 100) {
                *error_flag = 1;
                return;
            }
        }
        
        // Emit remaining bytes
        if (next_emit < input_end) {
            size_t remaining_literal = input_end - next_emit;
            op = EmitLiteral(op, next_emit, remaining_literal);
        }
        
        output_sizes[warp_id] = op - output;
    }
}

// Host interface for compression with parallel blocks
Status Compress(const char* input, size_t input_length,
                char* compressed, size_t* compressed_length) {
    
    if (!input || !compressed || !compressed_length) {
        return Status::kInvalidInput;
    }
    
    // Calculate max output size
    size_t max_output = MaxCompressedLength(input_length);
    if (*compressed_length < max_output) {
        return Status::kBufferTooSmall;
    }
    
    // For small inputs, use single-block compression
    // Threshold: 64KB (one block)
    const size_t kBlockSize = 64 * 1024;
    
    if (input_length <= kBlockSize) {
        // Use original single-block compression
        uint8_t *d_input = nullptr, *d_output = nullptr;
        size_t *d_output_size = nullptr;
        int *d_error = nullptr;
        
        CUDA_CHECK(cudaMalloc(&d_input, input_length));
        CUDA_CHECK(cudaMalloc(&d_output, max_output));
        CUDA_CHECK(cudaMalloc(&d_output_size, sizeof(size_t)));
        CUDA_CHECK(cudaMalloc(&d_error, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_error, 0, sizeof(int)));
        
        CUDA_CHECK(cudaMemcpy(d_input, input, input_length, cudaMemcpyHostToDevice));
        
        const uint8_t** d_inputs;
        size_t* d_input_sizes;
        uint8_t** d_outputs;
        
        CUDA_CHECK(cudaMalloc(&d_inputs, sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_input_sizes, sizeof(size_t)));
        CUDA_CHECK(cudaMalloc(&d_outputs, sizeof(uint8_t*)));
        
        CUDA_CHECK(cudaMemcpy(d_inputs, &d_input, sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_input_sizes, &input_length, sizeof(size_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_outputs, &d_output, sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_output_size, &max_output, sizeof(size_t), cudaMemcpyHostToDevice));
        
        CompressKernelSimple<<<1, 256>>>(
            d_inputs, d_input_sizes, d_outputs, d_output_size, 1, d_error);
        
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        int h_error = 0;
        CUDA_CHECK(cudaMemcpy(&h_error, d_error, sizeof(int), cudaMemcpyDeviceToHost));
        
        if (h_error != 0) {
            cudaFree(d_input); cudaFree(d_output); cudaFree(d_output_size); cudaFree(d_error);
            cudaFree(d_inputs); cudaFree(d_input_sizes); cudaFree(d_outputs);
            return Status::kCompressionError;
        }
        
        size_t h_output_size = 0;
        CUDA_CHECK(cudaMemcpy(&h_output_size, d_output_size, sizeof(size_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(compressed, d_output, h_output_size, cudaMemcpyDeviceToHost));
        *compressed_length = h_output_size;
        
        cudaFree(d_input); cudaFree(d_output); cudaFree(d_output_size); cudaFree(d_error);
        cudaFree(d_inputs); cudaFree(d_input_sizes); cudaFree(d_outputs);
        
        return Status::kOk;
    }
    
    // Multi-block parallel compression for large inputs
    size_t num_blocks = (input_length + kBlockSize - 1) / kBlockSize;
    
    // Host arrays for block info
    std::vector<size_t> input_sizes(num_blocks);
    std::vector<size_t> max_output_sizes(num_blocks);
    std::vector<uint8_t*> h_inputs(num_blocks);
    std::vector<uint8_t*> h_outputs(num_blocks);
    std::vector<size_t> h_output_sizes(num_blocks);
    std::vector<int> h_errors(num_blocks, 0);
    
    // Allocate device memory for each block
    for (size_t i = 0; i < num_blocks; i++) {
        size_t offset = i * kBlockSize;
        input_sizes[i] = (i == num_blocks - 1) ? 
                         (input_length - offset) : kBlockSize;
        max_output_sizes[i] = MaxCompressedLength(input_sizes[i]);
        
        CUDA_CHECK(cudaMalloc(&h_inputs[i], input_sizes[i]));
        CUDA_CHECK(cudaMalloc(&h_outputs[i], max_output_sizes[i]));
        
        CUDA_CHECK(cudaMemcpy(h_inputs[i], 
                              reinterpret_cast<const uint8_t*>(input) + offset,
                              input_sizes[i], cudaMemcpyHostToDevice));
    }
    
    // Allocate device arrays for kernel arguments
    uint8_t** d_inputs;
    uint8_t** d_outputs;
    size_t* d_input_sizes;
    size_t* d_output_sizes;
    int* d_errors;
    
    CUDA_CHECK(cudaMalloc(&d_inputs, num_blocks * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_outputs, num_blocks * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_input_sizes, num_blocks * sizeof(size_t)));
    CUDA_CHECK(cudaMalloc(&d_output_sizes, num_blocks * sizeof(size_t)));
    CUDA_CHECK(cudaMalloc(&d_errors, num_blocks * sizeof(int)));
    
    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs.data(), num_blocks * sizeof(uint8_t*), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outputs, h_outputs.data(), num_blocks * sizeof(uint8_t*), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_sizes, input_sizes.data(), num_blocks * sizeof(size_t), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_errors, 0, num_blocks * sizeof(int)));
    
    // Launch kernel with 128 threads per block (4 warps per block)
    // Each warp processes one 64KB block cooperatively
    // This gives better occupancy - 4 blocks processed per CUDA block
    const int threads_per_block = 128;  // 4 warps
    const int cuda_blocks = (num_blocks + 3) / 4;  // 4 blocks per CUDA block
    
    CompressBlockKernel<<<cuda_blocks, threads_per_block>>>(
        const_cast<const uint8_t**>(d_inputs), d_input_sizes, 
        d_outputs, d_output_sizes, d_errors, num_blocks);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(h_output_sizes.data(), d_output_sizes, 
                          num_blocks * sizeof(size_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_errors.data(), d_errors, 
                          num_blocks * sizeof(int), cudaMemcpyDeviceToHost));
    
    // Check for errors
    for (size_t i = 0; i < num_blocks; i++) {
        if (h_errors[i] != 0) {
            // Cleanup
            for (size_t j = 0; j < num_blocks; j++) {
                cudaFree(h_inputs[j]);
                cudaFree(h_outputs[j]);
            }
            cudaFree(d_inputs); cudaFree(d_outputs);
            cudaFree(d_input_sizes); cudaFree(d_output_sizes); cudaFree(d_errors);
            return Status::kCompressionError;
        }
    }
    
    // Calculate total compressed size
    size_t total_compressed = 0;
    for (size_t i = 0; i < num_blocks; i++) {
        total_compressed += h_output_sizes[i];
    }
    
    // Write output: [varint: total_size][block1_data][block2_data]...
    uint8_t* op = reinterpret_cast<uint8_t*>(compressed);
    
    // Write total uncompressed size as varint
    size_t remaining = input_length;
    while (remaining >= 128) {
        *op++ = static_cast<uint8_t>((remaining & 0x7f) | 0x80);
        remaining >>= 7;
    }
    *op++ = static_cast<uint8_t>(remaining);
    
    // Copy compressed data from each block
    for (size_t i = 0; i < num_blocks; i++) {
        CUDA_CHECK(cudaMemcpy(op, h_outputs[i], h_output_sizes[i], 
                              cudaMemcpyDeviceToHost));
        op += h_output_sizes[i];
    }
    
    *compressed_length = op - reinterpret_cast<uint8_t*>(compressed);
    
    // Cleanup
    for (size_t i = 0; i < num_blocks; i++) {
        cudaFree(h_inputs[i]);
        cudaFree(h_outputs[i]);
    }
    cudaFree(d_inputs); cudaFree(d_outputs);
    cudaFree(d_input_sizes); cudaFree(d_output_sizes); cudaFree(d_errors);
    
    return Status::kOk;
}

}  // namespace kimi_cuda_snappy
