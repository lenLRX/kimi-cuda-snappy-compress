# Snappy Compatibility Guide

## Overview

This CUDA implementation produces **standard Snappy format** output that is fully compatible with:

- Official Snappy C++ library (`snappy::Compress` / `snappy::Uncompress`)
- Snappy CLI tools (`snappy -c` / `snappy -d`)
- Snappy libraries in other languages (Python, Java, Go, etc.)

## API

```cpp
#include "kimi_cuda_snappy.h"

// Compression
char compressed[...];
size_t compressed_len = sizeof(compressed);
kimi_cuda_snappy::Compress(input, input_len, compressed, &compressed_len);

// Decompression
char uncompressed[...];
size_t uncompressed_len = sizeof(uncompressed);
kimi_cuda_snappy::Uncompress(compressed, compressed_len, 
                             uncompressed, &uncompressed_len);
```

## Compatibility Matrix

| Tool/Library | Compatible |
|--------------|------------|
| `snappy::Compress()` / `snappy::Uncompress()` | ✓ |
| `snappy -c` / `snappy -d` (CLI) | ✓ |
| Python `python-snappy` | ✓ |
| Java `snappy-java` | ✓ |
| Go `github.com/golang/snappy` | ✓ |

## What This Means

1. **Compress with GPU** → **Decompress with official Snappy**: ✓ Works
2. **Compress with official Snappy** → **Decompress with GPU**: ✓ Works
3. **Files are portable** across all Snappy implementations

There is no custom format. Everything is standard Snappy.

## Implementation Note

Currently, the `Compress()` function processes data sequentially. Future versions may implement internal parallelization while maintaining standard format output.
