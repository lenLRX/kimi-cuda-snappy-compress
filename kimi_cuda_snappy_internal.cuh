// Copyright 2025 - Kimi CUDA Snappy Implementation
// Internal CUDA headers and device utilities

#ifndef KIMI_CUDA_SNAPPY_INTERNAL_CUH_
#define KIMI_CUDA_SNAPPY_INTERNAL_CUH_

#include "kimi_cuda_snappy.h"
#include <cuda_runtime.h>

namespace kimi_cuda_snappy {

// Device constants
__constant__ extern uint16_t d_char_table[256];
__constant__ extern uint8_t d_literal_length_extra[4];

// Initialize decompression tables in constant memory
Status InitDecompressTablesInternal();

// Kernel declarations for benchmarking
__global__ void CompressKernelSimple(
    const uint8_t** inputs,
    const size_t* input_sizes,
    uint8_t** outputs,
    size_t* output_sizes,
    size_t num_blocks,
    int* error_flags);

__global__ void DecompressKernelSimple(
    const uint8_t** inputs,
    const size_t* input_sizes,
    uint8_t** outputs,
    const size_t* output_sizes,
    size_t num_blocks,
    int* error_flags);

// Maximum values
constexpr size_t kBlockSize = 65536;  // 64KB per block
constexpr size_t kMaxHashTableSize = 32768;
constexpr size_t kMinHashTableSize = 256;

// ------------------------------------------------------------------------
// Device utility functions
// ------------------------------------------------------------------------

// Fast min/max
__device__ __forceinline__ size_t DeviceMin(size_t a, size_t b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ size_t DeviceMax(size_t a, size_t b) {
    return (a > b) ? a : b;
}

// Warp-level primitives
__device__ __forceinline__ unsigned int WarpBallot(int predicate) {
    return __ballot_sync(0xFFFFFFFF, predicate);
}

__device__ __forceinline__ int WarpAny(int predicate) {
    return __any_sync(0xFFFFFFFF, predicate);
}

__device__ __forceinline__ int WarpAll(int predicate) {
    return __all_sync(0xFFFFFFFF, predicate);
}

// Atomic operations for size_t
__device__ __forceinline__ size_t AtomicAddSize(size_t* ptr, size_t value) {
    #if defined(_WIN64) || defined(__x86_64__) || defined(__LP64__)
        return static_cast<size_t>(atomicAdd(
            reinterpret_cast<unsigned long long*>(ptr), 
            static_cast<unsigned long long>(value)));
    #else
        return static_cast<size_t>(atomicAdd(
            reinterpret_cast<unsigned int*>(ptr), 
            static_cast<unsigned int>(value)));
    #endif
}

// Hash function for 4-byte sequence (for compression)
__device__ __forceinline__ uint32_t HashBytes(uint32_t bytes, uint32_t mask) {
    const uint32_t kMagic = 0x1e35a7bd;
    return ((kMagic * bytes) >> (32 - 15)) & mask;  // Assuming 15-bit table
}

// Hash function for 8-byte sequence
__device__ __forceinline__ uint32_t HashBytes64(uint64_t bytes, uint32_t mask) {
    const uint64_t kMagic = 58295818150454627ULL;
    return static_cast<uint32_t>(((kMagic * bytes) >> (64 - 15)) & mask);
}

// Load 4 bytes as uint32_t (little-endian)
__device__ __forceinline__ uint32_t Load32LE(const uint8_t* p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24);
}

// Load 4 bytes using read-only cache (LDG) - faster for read-only data
__device__ __forceinline__ uint32_t Load32LE_LDG(const uint8_t* p) {
    #if __CUDA_ARCH__ >= 350
        // Use LDG instruction on compute 3.5+
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    #else
        // Fallback to regular load
        return Load32LE(p);
    #endif
}

// Load 8 bytes as uint64_t (little-endian)
__device__ __forceinline__ uint64_t Load64LE(const uint8_t* p) {
    return static_cast<uint64_t>(Load32LE(p)) | 
           (static_cast<uint64_t>(Load32LE(p + 4)) << 32);
}

// Store 4 bytes from uint32_t (little-endian)
__device__ __forceinline__ void Store32LE(uint8_t* p, uint32_t v) {
    p[0] = v & 0xFF;
    p[1] = (v >> 8) & 0xFF;
    p[2] = (v >> 16) & 0xFF;
    p[3] = (v >> 24) & 0xFF;
}

// Count trailing zeros (for match finding)
__device__ __forceinline__ int CountTrailingZeros64(uint64_t x) {
    return __ffsll(static_cast<long long>(x)) - 1;
}

// Find match length between two sequences
__device__ __forceinline__ size_t FindMatchLength(
    const uint8_t* s1,
    const uint8_t* s2,
    const uint8_t* s2_limit) {
    
    size_t matched = 0;
    
    // Compare 8 bytes at a time
    while (s2 + 8 <= s2_limit) {
        uint64_t a1 = Load64LE(s1 + matched);
        uint64_t a2 = Load64LE(s2);
        
        if (a1 != a2) {
            uint64_t xorval = a1 ^ a2;
            int shift = CountTrailingZeros64(xorval);
            matched += shift >> 3;
            return matched;
        }
        
        s2 += 8;
        matched += 8;
    }
    
    // Handle remaining bytes
    while (s2 < s2_limit && s1[matched] == *s2) {
        ++s2;
        ++matched;
    }
    
    return matched;
}

// Emit a literal to the output
__device__ __forceinline__ uint8_t* EmitLiteral(
    uint8_t* op,
    const uint8_t* literal,
    size_t len) {
    
    if (len == 0) return op;
    
    size_t n = len - 1;
    
    if (n < 60) {
        // Fits in tag byte
        *op++ = static_cast<uint8_t>((n << 2));
    } else {
        // Long literal
        int count = 0;
        size_t temp = n;
        while (temp > 0) {
            temp >>= 8;
            count++;
        }
        *op++ = static_cast<uint8_t>(((59 + count) << 2));
        for (int i = 0; i < count; i++) {
            *op++ = static_cast<uint8_t>((n >> (i * 8)) & 0xFF);
        }
    }
    
    // Copy literal data - use vectorized copy for better performance
    // Copy 8 bytes at a time for large literals
    size_t i = 0;
    if (len >= 8) {
        // Use 8-byte copies for bulk data
        for (; i + 8 <= len; i += 8) {
            uint64_t data = Load64LE(literal + i);
            memcpy(op, &data, 8);
            op += 8;
        }
    }
    // Copy remaining bytes
    for (; i < len; i++) {
        *op++ = literal[i];
    }
    
    return op;
}

// Emit a copy to the output
__device__ __forceinline__ uint8_t* EmitCopy(
    uint8_t* op,
    size_t offset,
    size_t len) {
    
    if (len < 12 && offset < 2048) {
        // Copy-1: 2 bytes
        size_t len_minus_4 = len - 4;
        *op++ = static_cast<uint8_t>(1 | (len_minus_4 << 2) | ((offset >> 3) & 0xE0));
        *op++ = static_cast<uint8_t>(offset & 0xFF);
    } else if (offset < 65536) {
        // Copy-2: 3 bytes
        size_t len_minus_1 = len - 1;
        *op++ = static_cast<uint8_t>(2 | (len_minus_1 << 2));
        *op++ = static_cast<uint8_t>(offset & 0xFF);
        *op++ = static_cast<uint8_t>((offset >> 8) & 0xFF);
    } else {
        // Copy-4: 5 bytes
        size_t len_minus_1 = len - 1;
        *op++ = static_cast<uint8_t>(3 | (len_minus_1 << 2));
        Store32LE(op, static_cast<uint32_t>(offset));
        op += 4;
    }
    
    return op;
}

// Encode uncompressed length as varint
__device__ __forceinline__ uint8_t* EncodeVarint(uint8_t* dst, size_t v) {
    if (v < 128) {
        *dst++ = static_cast<uint8_t>(v);
    } else {
        while (v >= 128) {
            *dst++ = static_cast<uint8_t>((v & 0x7f) | 0x80);
            v >>= 7;
        }
        *dst++ = static_cast<uint8_t>(v);
    }
    return dst;
}

// Decode varint
__device__ __forceinline__ const uint8_t* DecodeVarint(
    const uint8_t* p,
    const uint8_t* limit,
    size_t* value) {
    
    if (p >= limit) return nullptr;
    
    size_t result = 0;
    size_t shift = 0;
    
    while (p < limit && shift < 32) {
        uint8_t byte = *p++;
        result |= static_cast<size_t>(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0) {
            *value = result;
            return p;
        }
        shift += 7;
    }
    
    return nullptr;
}

// ------------------------------------------------------------------------
// Shared memory structures
// ------------------------------------------------------------------------

// Hash table entry for compression
struct HashEntry {
    uint32_t pos;   // Position in input
    uint32_t hash;  // Hash value (for verification)
};

// Block state for cooperative compression
template <int TABLE_SIZE>
struct CompressorState {
    uint16_t hash_table[TABLE_SIZE];  // Offset into current block
    
    __device__ void Clear(int thread_id, int num_threads) {
        for (int i = thread_id; i < TABLE_SIZE; i += num_threads) {
            hash_table[i] = 0;
        }
    }
    
    __device__ uint16_t* GetEntry(uint32_t hash) {
        return &hash_table[hash % TABLE_SIZE];
    }
};

}  // namespace kimi_cuda_snappy

#endif  // KIMI_CUDA_SNAPPY_INTERNAL_CUH_
