// Copyright 2025 - Kimi CUDA Snappy Implementation
// CUDA decompression kernels and host interface

#include "kimi_cuda_snappy.h"
#include "kimi_cuda_snappy_internal.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace kimi_cuda_snappy {

// Decompression lookup tables (constant memory)
__constant__ uint16_t d_char_table[256];

// Initialize constant memory tables
Status InitDecompressTablesInternal() {
    static const uint16_t host_char_table[256] = {
        0x0001, 0x0804, 0x1001, 0x2001, 0x0002, 0x0805, 0x1002, 0x2002,
        0x0003, 0x0806, 0x1003, 0x2003, 0x0004, 0x0807, 0x1004, 0x2004,
        0x0005, 0x0808, 0x1005, 0x2005, 0x0006, 0x0809, 0x1006, 0x2006,
        0x0007, 0x080a, 0x1007, 0x2007, 0x0008, 0x080b, 0x1008, 0x2008,
        0x0009, 0x0904, 0x1009, 0x2009, 0x000a, 0x0905, 0x100a, 0x200a,
        0x000b, 0x0906, 0x100b, 0x200b, 0x000c, 0x0907, 0x100c, 0x200c,
        0x000d, 0x0908, 0x100d, 0x200d, 0x000e, 0x0909, 0x100e, 0x200e,
        0x000f, 0x090a, 0x100f, 0x200f, 0x0010, 0x090b, 0x1010, 0x2010,
        0x0011, 0x0a04, 0x1011, 0x2011, 0x0012, 0x0a05, 0x1012, 0x2012,
        0x0013, 0x0a06, 0x1013, 0x2013, 0x0014, 0x0a07, 0x1014, 0x2014,
        0x0015, 0x0a08, 0x1015, 0x2015, 0x0016, 0x0a09, 0x1016, 0x2016,
        0x0017, 0x0a0a, 0x1017, 0x2017, 0x0018, 0x0a0b, 0x1018, 0x2018,
        0x0019, 0x0b04, 0x1019, 0x2019, 0x001a, 0x0b05, 0x101a, 0x201a,
        0x001b, 0x0b06, 0x101b, 0x201b, 0x001c, 0x0b07, 0x101c, 0x201c,
        0x001d, 0x0b08, 0x101d, 0x201d, 0x001e, 0x0b09, 0x101e, 0x201e,
        0x001f, 0x0b0a, 0x101f, 0x201f, 0x0020, 0x0b0b, 0x1020, 0x2020,
        0x0021, 0x0c04, 0x1021, 0x2021, 0x0022, 0x0c05, 0x1022, 0x2022,
        0x0023, 0x0c06, 0x1023, 0x2023, 0x0024, 0x0c07, 0x1024, 0x2024,
        0x0025, 0x0c08, 0x1025, 0x2025, 0x0026, 0x0c09, 0x1026, 0x2026,
        0x0027, 0x0c0a, 0x1027, 0x2027, 0x0028, 0x0c0b, 0x1028, 0x2028,
        0x0029, 0x0d04, 0x1029, 0x2029, 0x002a, 0x0d05, 0x102a, 0x202a,
        0x002b, 0x0d06, 0x102b, 0x202b, 0x002c, 0x0d07, 0x102c, 0x202c,
        0x002d, 0x0d08, 0x102d, 0x202d, 0x002e, 0x0d09, 0x102e, 0x202e,
        0x002f, 0x0d0a, 0x102f, 0x202f, 0x0030, 0x0d0b, 0x1030, 0x2030,
        0x0031, 0x0e04, 0x1031, 0x2031, 0x0032, 0x0e05, 0x1032, 0x2032,
        0x0033, 0x0e06, 0x1033, 0x2033, 0x0034, 0x0e07, 0x1034, 0x2034,
        0x0035, 0x0e08, 0x1035, 0x2035, 0x0036, 0x0e09, 0x1036, 0x2036,
        0x0037, 0x0e0a, 0x1037, 0x2037, 0x0038, 0x0e0b, 0x1038, 0x2038,
        0x0039, 0x0f04, 0x1039, 0x2039, 0x003a, 0x0f05, 0x103a, 0x203a,
        0x003b, 0x0f06, 0x103b, 0x203b, 0x003c, 0x0f07, 0x103c, 0x203c,
    };

    CUDA_CHECK(cudaMemcpyToSymbol(d_char_table, host_char_table, sizeof(host_char_table)));
    return Status::kOk;
}

// Per-thread decompression kernel
__global__ void DecompressKernelSimple(
    const uint8_t** inputs,
    const size_t* input_sizes,
    uint8_t** outputs,
    const size_t* output_sizes,
    size_t num_blocks,
    int* error_flags) {
    
    const size_t block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (block_idx >= num_blocks) return;
    
    const uint8_t* input = inputs[block_idx];
    size_t input_size = input_sizes[block_idx];
    uint8_t* output = outputs[block_idx];
    size_t output_size = output_sizes[block_idx];
    
    size_t ip = 0;
    size_t op = 0;
    
    while (ip < input_size && op < output_size) {
        if (ip >= input_size) {
            error_flags[block_idx] = 2;
            return;
        }
        
        uint8_t tag = input[ip++];
        uint8_t tag_type = tag & 3;
        
        if (tag_type == 0) {
            // Literal
            size_t len = (tag >> 2) + 1;
            
            if (len > 60) {
                size_t extra_bytes = len - 60;
                if (ip + extra_bytes > input_size) {
                    error_flags[block_idx] = 3;
                    return;
                }
                len = 0;
                for (size_t i = 0; i < extra_bytes; i++) {
                    len |= (size_t)input[ip++] << (i * 8);
                }
                len++;
            }
            
            if (ip + len > input_size || op + len > output_size) {
                error_flags[block_idx] = 4;
                return;
            }
            
            for (size_t i = 0; i < len; i++) {
                output[op + i] = input[ip + i];
            }
            ip += len;
            op += len;
            
        } else {
            // Copy
            size_t len;
            if (tag_type == 1) {
                len = ((tag >> 2) & 0x7) + 4;
            } else {
                len = ((tag >> 2) & 0x3f) + 1;
            }
            
            size_t offset;
            if (tag_type == 1) {
                if (ip >= input_size) {
                    error_flags[block_idx] = 5;
                    return;
                }
                offset = ((tag >> 5) << 8) | input[ip++];
            } else {
                if (ip + 1 >= input_size) {
                    error_flags[block_idx] = 6;
                    return;
                }
                offset = input[ip] | ((size_t)input[ip + 1] << 8);
                ip += 2;
            }
            
            if (offset == 0 || offset > op || op + len > output_size) {
                error_flags[block_idx] = 7;
                return;
            }
            
            for (size_t i = 0; i < len; i++) {
                output[op + i] = output[op - offset + i];
            }
            op += len;
        }
    }
    
    if (op != output_size) {
        error_flags[block_idx] = 8;
    }
}

// Parse a varint from buffer, returns bytes consumed
static size_t ParseVarint(const uint8_t* data, size_t max_len, size_t* result) {
    *result = 0;
    size_t shift = 0;
    size_t bytes_read = 0;
    
    for (size_t i = 0; i < max_len && i < 10; i++) {
        uint8_t byte = data[i];
        *result |= (size_t)(byte & 0x7f) << shift;
        bytes_read++;
        if ((byte & 0x80) == 0) {
            return bytes_read;
        }
        shift += 7;
    }
    return 0;
}

// Host interface for decompression
Status Uncompress(const char* compressed, size_t compressed_length,
                  char* uncompressed, size_t* uncompressed_length) {
    
    if (!compressed || !uncompressed || !uncompressed_length) {
        return Status::kInvalidInput;
    }
    
    if (compressed_length == 0) {
        *uncompressed_length = 0;
        return Status::kOk;
    }
    
    // Parse header
    const uint8_t* data = reinterpret_cast<const uint8_t*>(compressed);
    size_t pos = 0;
    
    size_t total_uncompressed_len = 0;
    size_t bytes_read = ParseVarint(data + pos, compressed_length - pos, &total_uncompressed_len);
    if (bytes_read == 0) return Status::kInvalidInput;
    pos += bytes_read;
    
    if (*uncompressed_length < total_uncompressed_len) {
        return Status::kBufferTooSmall;
    }
    *uncompressed_length = total_uncompressed_len;
    
    // Initialize tables if needed
    static bool tables_initialized = false;
    if (!tables_initialized) {
        Status s = InitDecompressTablesInternal();
        if (s != Status::kOk) return s;
        tables_initialized = true;
    }
    
    // Check if this is multi-block format (num_blocks field present)
    // For inputs <= 64KB, it's always single block
    const size_t kBlockSize = 64 * 1024;
    size_t expected_num_blocks = (total_uncompressed_len + kBlockSize - 1) / kBlockSize;
    
    size_t num_blocks = 1;
    
    if (total_uncompressed_len > kBlockSize) {
        // Multi-block format: parse num_blocks
        size_t num_blocks_varint = 0;
        size_t nb_bytes = ParseVarint(data + pos, compressed_length - pos, &num_blocks_varint);
        if (nb_bytes > 0 && num_blocks_varint == expected_num_blocks) {
            num_blocks = num_blocks_varint;
            pos += nb_bytes;
        }
        // If num_blocks doesn't match expected, treat as single block
    }
    
    // Handle empty input
    if (total_uncompressed_len == 0) {
        *uncompressed_length = 0;
        return Status::kOk;
    }
    
    // For single block, decompress directly
    if (num_blocks == 1) {
        uint8_t *d_input = nullptr, *d_output = nullptr;
        int *d_errors = nullptr;
        
        size_t block_compressed_size = compressed_length - pos;
        
        CUDA_CHECK(cudaMalloc(&d_input, block_compressed_size));
        CUDA_CHECK(cudaMalloc(&d_output, total_uncompressed_len));
        CUDA_CHECK(cudaMalloc(&d_errors, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_errors, 0, sizeof(int)));
        
        CUDA_CHECK(cudaMemcpy(d_input, data + pos, block_compressed_size, cudaMemcpyHostToDevice));
        
        const uint8_t** d_inputs;
        size_t *d_input_sizes, *d_output_sizes;
        uint8_t** d_outputs;
        
        CUDA_CHECK(cudaMalloc(&d_inputs, sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_input_sizes, sizeof(size_t)));
        CUDA_CHECK(cudaMalloc(&d_outputs, sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_output_sizes, sizeof(size_t)));
        
        CUDA_CHECK(cudaMemcpy(d_inputs, &d_input, sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_input_sizes, &block_compressed_size, sizeof(size_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_outputs, &d_output, sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_output_sizes, &total_uncompressed_len, sizeof(size_t), cudaMemcpyHostToDevice));
        
        DecompressKernelSimple<<<1, 1>>>(d_inputs, d_input_sizes, d_outputs, d_output_sizes, 1, d_errors);
        
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        int h_error = 0;
        CUDA_CHECK(cudaMemcpy(&h_error, d_errors, sizeof(int), cudaMemcpyDeviceToHost));
        
        if (h_error != 0) {
            cudaFree(d_input); cudaFree(d_output); cudaFree(d_errors);
            cudaFree(d_inputs); cudaFree(d_input_sizes); cudaFree(d_outputs); cudaFree(d_output_sizes);
            return Status::kDecompressionError;
        }
        
        CUDA_CHECK(cudaMemcpy(uncompressed, d_output, total_uncompressed_len, cudaMemcpyDeviceToHost));
        
        cudaFree(d_input); cudaFree(d_output); cudaFree(d_errors);
        cudaFree(d_inputs); cudaFree(d_input_sizes); cudaFree(d_outputs); cudaFree(d_output_sizes);
        
        return Status::kOk;
    }
    
    // Multi-block decompression
    // Parse block sizes from header: [block1_size][block1_data][block2_size][block2_data]...
    std::vector<size_t> block_input_offsets(num_blocks);
    std::vector<size_t> block_input_sizes(num_blocks);
    std::vector<size_t> block_output_sizes(num_blocks);
    
    size_t current_input_offset = pos;
    
    for (size_t i = 0; i < num_blocks; i++) {
        // Parse block compressed size
        size_t block_compressed_size = 0;
        size_t bs_bytes = ParseVarint(data + current_input_offset, compressed_length - current_input_offset, &block_compressed_size);
        if (bs_bytes == 0) return Status::kInvalidInput;
        
        block_input_offsets[i] = current_input_offset + bs_bytes;
        block_input_sizes[i] = block_compressed_size;
        block_output_sizes[i] = (i < num_blocks - 1) ? kBlockSize : (total_uncompressed_len - i * kBlockSize);
        
        current_input_offset += bs_bytes + block_compressed_size;
    }
    
    // Allocate device memory for all blocks
    uint8_t *d_compressed = nullptr;
    uint8_t *d_uncompressed = nullptr;
    int *d_errors = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_compressed, compressed_length - pos));
    CUDA_CHECK(cudaMalloc(&d_uncompressed, total_uncompressed_len));
    CUDA_CHECK(cudaMalloc(&d_errors, num_blocks * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_errors, 0, num_blocks * sizeof(int)));
    
    CUDA_CHECK(cudaMemcpy(d_compressed, data + pos, compressed_length - pos, cudaMemcpyHostToDevice));
    
    // Prepare arrays for each block
    std::vector<uint8_t*> h_inputs(num_blocks);
    std::vector<uint8_t*> h_outputs(num_blocks);
    
    for (size_t i = 0; i < num_blocks; i++) {
        h_inputs[i] = d_compressed + (block_input_offsets[i] - pos);
        h_outputs[i] = d_uncompressed + (i * kBlockSize);
    }
    
    uint8_t** d_inputs;
    uint8_t** d_outputs;
    size_t *d_input_sizes, *d_output_sizes;
    
    CUDA_CHECK(cudaMalloc(&d_inputs, num_blocks * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_outputs, num_blocks * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_input_sizes, num_blocks * sizeof(size_t)));
    CUDA_CHECK(cudaMalloc(&d_output_sizes, num_blocks * sizeof(size_t)));
    
    CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs.data(), num_blocks * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outputs, h_outputs.data(), num_blocks * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_sizes, block_input_sizes.data(), num_blocks * sizeof(size_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_output_sizes, block_output_sizes.data(), num_blocks * sizeof(size_t), cudaMemcpyHostToDevice));
    
    // Launch parallel decompression
    const int threads_per_block = 256;
    const int cuda_blocks = (num_blocks + threads_per_block - 1) / threads_per_block;
    
    DecompressKernelSimple<<<cuda_blocks, threads_per_block>>>(
        const_cast<const uint8_t**>(d_inputs), d_input_sizes, 
        d_outputs, d_output_sizes, num_blocks, d_errors);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Check for errors
    std::vector<int> h_errors(num_blocks);
    CUDA_CHECK(cudaMemcpy(h_errors.data(), d_errors, num_blocks * sizeof(int), cudaMemcpyDeviceToHost));
    
    for (size_t i = 0; i < num_blocks; i++) {
        if (h_errors[i] != 0) {
            cudaFree(d_compressed); cudaFree(d_uncompressed); cudaFree(d_errors);
            cudaFree(d_inputs); cudaFree(d_outputs); cudaFree(d_input_sizes); cudaFree(d_output_sizes);
            return Status::kDecompressionError;
        }
    }
    
    // Copy output back
    CUDA_CHECK(cudaMemcpy(uncompressed, d_uncompressed, total_uncompressed_len, cudaMemcpyDeviceToHost));
    
    cudaFree(d_compressed); cudaFree(d_uncompressed); cudaFree(d_errors);
    cudaFree(d_inputs); cudaFree(d_outputs); cudaFree(d_input_sizes); cudaFree(d_output_sizes);
    
    return Status::kOk;
}

// Get uncompressed length from header
bool GetUncompressedLength(const char* compressed, size_t compressed_length,
                           size_t* result) {
    if (!compressed || !result || compressed_length == 0) {
        return false;
    }
    
    const uint8_t* data = reinterpret_cast<const uint8_t*>(compressed);
    size_t bytes_read = ParseVarint(data, compressed_length, result);
    return bytes_read > 0;
}

}  // namespace kimi_cuda_snappy
