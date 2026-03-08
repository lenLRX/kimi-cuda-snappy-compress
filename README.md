# Kimi CUDA Snappy

A CUDA-accelerated implementation of Google Snappy compression algorithm.

## Format Compatibility

✓ **Fully compatible with standard Snappy** - Output can be decompressed by official Snappy libraries and CLI tools.

See [COMPATIBILITY.md](COMPATIBILITY.md) for details.

## Overview

This project provides a GPU-accelerated implementation of the Snappy compression format. While Snappy was originally designed for high-speed CPU compression, this implementation explores the potential of GPU parallelism for batch processing of multiple compression/decompression tasks.

## Files

- `kimi_cuda_snappy.h` - Public API header
- `kimi_cuda_snappy.cc` - Host-side implementation
- `kimi_cuda_snappy_decompress.cu` - CUDA decompression kernels
- `kimi_cuda_snappy_compress.cu` - CUDA compression kernels  
- `kimi_cuda_snappy_internal.cuh` - Internal CUDA utilities
- `test_kimi_cuda_snappy.cc` - Comprehensive test suite
- `benchmark_kimi_cuda_snappy.cc` - Performance benchmarks

## Building

```bash
mkdir build && cd build
cmake ..
make -j4
```

Requirements:
- CUDA Toolkit 11.0 or higher
- CMake 3.18 or higher
- C++14 compatible compiler

## API

### Standard Format (Compatible with official Snappy)

```cpp
#include "kimi_cuda_snappy.h"

// Single-stream compression - Compatible with snappy::Compress()
char compressed[...];
size_t compressed_len = sizeof(compressed);
kimi_cuda_snappy::Compress(input, input_len, compressed, &compressed_len);

// Single-stream decompression - Compatible with snappy::Uncompress()
char uncompressed[...];
size_t uncompressed_len = sizeof(uncompressed);
kimi_cuda_snappy::Uncompress(compressed, compressed_len, 
                             uncompressed, &uncompressed_len);
```

## Performance Characteristics

Current implementation shows:
- **Single-stream processing**: Optimized for standard Snappy format
- **GPU overhead**: Currently slower than CPU due to kernel launch and PCIe transfer overhead

### Benchmark Results (NVIDIA RTX 5080)

| Dataset | Size | CPU-D (MB/s) | GPU-D (MB/s) | Speedup |
|---------|------|--------------|--------------|---------|
| random_1MB | 1MB | 50,193 | 35 | 0.00x |
| repeat_10MB | 10MB | 5,085 | 32 | 0.01x |

The GPU implementation is currently slower than CPU for single-stream operations due to:
1. Kernel launch overhead
2. PCIe transfer overhead (H2D + D2H)
3. Sequential nature of Snappy's parsing

Future versions may implement internal parallelization while maintaining standard format compatibility.

## Implementation Details

### Compression Algorithm
- Hash-based match finding using 4-byte rolling hash
- Greedy parsing strategy
- Supports all Snappy tag types (Literal, Copy-1, Copy-2, Copy-4)

### Decompression Algorithm
- Sequential tag parsing
- Correct handling of overlapping copies (RLE pattern extension)

### CUDA Optimizations
- Constant memory for lookup tables
- Coalesced memory access patterns

## Testing

Run the test suite:
```bash
./kimi_cuda_snappy_test
```

All 12 tests pass, including:
- Empty input handling
- Simple literals
- Repeating patterns
- Random data
- Various sizes
- Long literals (>60 bytes)
- Copy operations
- Reference compatibility (interoperable with Google Snappy)

## Documentation

See `SNAPPY_ALGORITHM_DOCUMENTATION.md` for detailed technical documentation of the Snappy algorithm, binary format, and implementation details.

## Limitations and Future Work

Current limitations:
1. Single-threaded per block processing (no inter-block parallelism)
2. Simple hash function (not using CUDA CRC instructions)
3. No overlap of H2D transfers with kernel execution

Potential optimizations:
1. Warp-level cooperative parsing for single blocks
2. Multi-block parallel decompression using prefix sums
3. CUDA streams for overlapping transfers
4. Texture memory for read-only data
5. Warp shuffle for intra-warp communication

## License

BSD-style license (same as original Snappy)
