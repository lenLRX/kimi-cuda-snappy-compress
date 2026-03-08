# Snappy Compression Algorithm: Detailed Technical Documentation

## 1. Overview

Snappy is a fast, byte-oriented LZ77-type compressor developed by Google. It prioritizes speed over compression ratio and is designed for high-performance scenarios where decompression speed and compression throughput are more important than achieving the smallest possible output.

### Key Characteristics:
- **Compression Type**: LZ77 (Lempel-Ziv 1977) variant
- **Encoding**: Fixed, byte-oriented encoding (no entropy coding)
- **Block Size**: 64KB (2^16 bytes) maximum per block
- **Maximum Offset**: 65535 bytes (for copy operations)
- **Maximum Match Length**: 64 bytes per copy instruction
- **Memory Requirements**: Low - uses small hash tables
- **Compression Ratio**: Typically 1.5-2x for text, up to 4x for structured data

---

## 2. Binary Format Specification

### 2.1 Overall Structure

A Snappy compressed stream consists of:
```
[Uncompressed Length (varint)] [Compressed Data]
```

The uncompressed length is encoded as a little-endian varint at the start of the stream.

### 2.2 Varint Encoding

Varints consist of a series of bytes where:
- Lower 7 bits: data
- Upper bit (bit 7): set to 1 if more bytes follow, 0 if this is the last byte

**Examples:**
- Value 64 (0x40): encoded as `0x40`
- Value 2097150 (0x1FFFFE): encoded as `0xFE 0xFF 0x7F`
  - 0xFE: bits 0-6 = 0x7E, continuation = 1
  - 0xFF: bits 0-6 = 0x7F, continuation = 1  
  - 0x7F: bits 0-6 = 0x7F, continuation = 0
  - Value = 0x7E | (0x7F << 7) | (0x7F << 14) = 2097150

### 2.3 Tag Byte Format

Each element in the compressed stream starts with a **tag byte**:
```
Bits 0-1: Element type
  00 = Literal (uncompressed data)
  01 = Copy with 1-byte offset
  10 = Copy with 2-byte offset
  11 = Copy with 4-byte offset

Bits 2-7: Element-specific data (length information)
```

### 2.4 Literal Element (Type = 00)

Literals store uncompressed data directly.

**Small Literals (length ≤ 60 bytes):**
```
[Tag: 00 | ((len-1) << 2)] [Literal data...]
```
- Length encoded in bits 2-7 of tag as (len - 1)
- Maximum: 60 bytes (encoded as 59 in bits 2-7)

**Large Literals (length > 60 bytes):**
```
[Tag: 00 | (60..63 << 2)] [Length bytes] [Literal data...]
```
- Tag bits 2-7 = 60, 61, 62, or 63 indicating 1-4 bytes for length
- Length stored as little-endian integer after tag
- Length = decoded value + 1

**Encoding Table:**
| Length Range | Tag Value (upper 6 bits) | Extra Bytes |
|--------------|--------------------------|-------------|
| 1-60         | len-1 (0-59)             | 0           |
| 61-256       | 60                       | 1           |
| 257-65536    | 61                       | 2           |
| 65537-2^24   | 62                       | 3           |
| 2^24+1-2^32  | 63                       | 4           |

### 2.5 Copy with 1-Byte Offset (Type = 01)

For copies with offset < 2048 and length 4-11 bytes:
```
[Tag: 01 | ((len-4) << 2) | (offset >> 8 << 5)] [Offset low byte]
```

- **Length**: 4-11 bytes (3 bits, encoded as len-4 in bits 2-4)
- **Offset**: 0-2047 bytes (11 bits)
  - Upper 3 bits in bits 5-7 of tag
  - Lower 8 bits in following byte

**Tag breakdown:**
```
Bit 0-1: 01 (type)
Bits 2-4: (length - 4)  [0-7 maps to length 4-11]
Bits 5-7: (offset >> 8) [0-7, upper bits of 11-bit offset]
Next byte: offset & 0xFF [lower 8 bits of offset]
```

### 2.6 Copy with 2-Byte Offset (Type = 10)

For copies with offset < 65536 and length 1-64 bytes:
```
[Tag: 10 | ((len-1) << 2)] [Offset low byte] [Offset high byte]
```

- **Length**: 1-64 bytes (6 bits, encoded as len-1 in bits 2-7)
- **Offset**: 0-65535 bytes (16 bits), little-endian

**Tag breakdown:**
```
Bit 0-1: 10 (type)
Bits 2-7: (length - 1) [0-63 maps to length 1-64]
Next 2 bytes: offset (little-endian)
```

### 2.7 Copy with 4-Byte Offset (Type = 11)

For copies with offset up to 2^32-1 and length 1-64 bytes:
```
[Tag: 11 | ((len-1) << 2)] [Offset: 4 bytes little-endian]
```

- **Length**: 1-64 bytes (6 bits, encoded as len-1 in bits 2-7)
- **Offset**: 0 to 2^32-1 (32 bits), little-endian

**Tag breakdown:**
```
Bit 0-1: 11 (type)
Bits 2-7: (length - 1) [0-63 maps to length 1-64]
Next 4 bytes: offset (little-endian)
```

---

## 3. Compression Algorithm

### 3.1 High-Level Flow

```
1. Write uncompressed length as varint
2. For each 64KB block:
   a. Initialize hash table
   b. Scan input for matches
   c. Emit literals and copies
3. Handle remaining bytes as final literal
```

### 3.2 Hash Table Structure

- **Size**: Power of 2, ranging from 256 (2^8) to 32768 (2^15) entries
- **Entry Type**: uint16_t (stores offset within current block)
- **Size Selection**: Based on input size (larger inputs get larger tables)
- **Initialization**: Zeroed before each block

**Size Calculation:**
```cpp
if (input_size > 32768) table_size = 32768;
else if (input_size < 256) table_size = 256;
else table_size = 2 << Log2Floor(input_size - 1);
```

### 3.3 Hash Function

The hash function maps 4 bytes to a table index:

**For standard 4-byte matching:**
```cpp
// Using CRC32 if available (x86 SSE4.2 or ARM CRC32)
hash = CRC32(bytes, mask);

// Otherwise using multiplicative hash
constexpr uint32_t kMagic = 0x1e35a7bd;
hash = (kMagic * bytes) >> (31 - table_log_size);
```

**For 8-byte matching (compression level 2):**
```cpp
constexpr uint64_t kMagic = 58295818150454627ULL;
hash = (kMagic * bytes) >> (64 - table_log_size);
```

### 3.4 Match Finding Algorithm

The compressor uses a greedy parsing approach:

```
Initialize:
  ip = input_start
  next_emit = input_start
  
Main Loop:
  1. Load 4 bytes at current position
  2. Compute hash
  3. Look up candidate position in hash table
  4. If 4-byte match found:
     a. Emit literal for [next_emit, ip)
     b. Find full match length
     c. Emit copy
     d. Update hash table for skipped positions
     e. Advance ip by match length
  5. Otherwise:
     a. Store current position in hash table
     b. Advance ip with skip heuristic
```

### 3.5 Skip Heuristic

To avoid spending too much time on incompressible data:
```
skip = 32 initially
Every 32 bytes without a match, increase skip amount:
  bytes_to_skip = skip >> 5  (skip / 32)
  skip += bytes_to_skip
```

This causes the compressor to examine fewer positions when no matches are found, speeding up processing of random/incompressible data at a small compression cost.

### 3.6 Match Length Finding

When a 4-byte match is found, the compressor extends it:

```
match_start = candidate
ip_start = ip

// Extend backward while bytes match (for level 2 only)
while (ip_start > literal_start && 
       match_start > block_start && 
       *(ip_start - 1) == *(match_start - 1)) {
    ip_start--;
    match_start--;
}

// Extend forward
while (ip < input_end && *match == *ip) {
    match++;
    ip++;
}

match_length = ip - ip_start
offset = ip_start - match_start
```

**Fast Match Extension (x86-64 optimized):**
```cpp
// Compare 8 bytes at a time
while (s2 <= s2_limit - 8) {
    uint64_t a1 = Load64(s1 + matched);
    uint64_t a2 = Load64(s2);
    if (a1 == a2) {
        s2 += 8;
        matched += 8;
    } else {
        // Find first differing byte using ctz (count trailing zeros)
        xorval = a1 ^ a2;
        shift = CountTrailingZeros(xorval);
        matched += shift >> 3;
        break;
    }
}
```

### 3.7 Compression Levels

**Level 1 (Default):**
- Single hash table (4-byte hashes)
- Faster, slightly lower compression
- Uses simple greedy parsing

**Level 2:**
- Two hash tables (4-byte and 8-byte hashes)
- Backtracking to find better matches
- Better compression, slightly slower
- More hash table updates for better coverage

---

## 4. Decompression Algorithm

### 4.1 High-Level Flow

```
1. Read uncompressed length from varint
2. While input remains:
   a. Read tag byte
   b. Decode element type and length
   c. Process element (literal or copy)
   d. Advance input/output pointers
3. Verify output length matches expected
```

### 4.2 Fast Path Decompression

The decompressor uses a branchless inner loop for the common case:

```cpp
// Precomputed table for fast length extraction
static const int16_t kLengthMinusOffset[256] = {...};

Loop:
  // Load tag and extract info
  uint8_t tag = *ip++;
  int16_t entry = kLengthMinusOffset[tag];
  size_t len = entry & 0xFF;
  ptrdiff_t len_minus_offset = entry >> 8;
  
  // Compute next tag position (branchless)
  size_t tag_type = tag & 3;
  ip += (tag_type == 0) ? (tag >> 2) + 2 : tag_type + 1;
  
  // Load offset for copies
  uint32_t trailer = Load32(ip - tag_type);
  uint32_t offset = trailer - len_minus_offset;
  
  // Process based on type
  if (tag_type == 0) {
      // Literal: copy from input
      memcpy(op, ip - len - 1, len);
  } else {
      // Copy: copy from output buffer
      memcpy(op, op - offset, len);
  }
  op += len;
```

### 4.3 Copy with Overlap Handling

When offset < length, the source and destination overlap (RLE case):

```
Example: decompress "ababab" from:
  Literal: "ab" (2 bytes)
  Copy: offset=2, length=4

Output buffer state:
  After literal:  [a][b]
  Copy offset 2:  [a][b] <- copy from here
  Copy 4 bytes:   [a][b][a][b][a][b]
```

The decompressor handles this using pattern expansion:
```cpp
if (offset < len) {
    // Need to expand pattern
    // Copy offset bytes first
    memcpy(op, op - offset, offset);
    
    // Then replicate pattern
    for (int i = offset; i < len; i++) {
        op[i] = op[i - offset];
    }
}
```

**SIMD Pattern Expansion (SSSE3/NEON):**
```cpp
// Load pattern and use shuffle to replicate
V128 pattern = LoadPattern(src, offset);
V128 reshuffle_mask = LoadReshuffleMask(offset);

for (int i = 0; i < 4; i++) {
    Store(dst + i * 16, pattern);
    pattern = Shuffle(pattern, reshuffle_mask);
}
```

### 4.4 Decompression Lookup Table

The `char_table` in snappy-internal.h precomputes information for each possible tag byte:

```cpp
// Entry format (packed into uint16_t):
// Bits 0-7:   Length (1-64) or (length - 4) for copy-1
// Bits 8-10:  Copy offset high bits / 256 (for copy-1)
// Bits 11-13: Extra bytes after tag (0-4)

// Example entries:
// Tag 0x00: Literal, length=1  -> entry = 0x0001
// Tag 0x01: Copy-1, len=4, offset bits -> entry = 0x0804
// Tag 0x02: Copy-2, len=1  -> entry = 0x1001
// Tag 0x03: Copy-4, len=1  -> entry = 0x2001
```

---

## 5. Implementation Details

### 5.1 Memory Layout Requirements

**Compression:**
- Input margin: 15 bytes (for safe 16-byte reads)
- Output margin: 32 bytes (worst-case expansion)

**Decompression:**
- Input: No special requirements (byte-by-byte reading)
- Output: 64-byte "slop" bytes past end for fast copies

### 5.2 Endianness

Snappy assumes little-endian byte order. On big-endian platforms:
- All multi-byte loads must be byte-swapped
- Varint encoding/decoding must handle byte order

### 5.3 Alignment

Snappy handles unaligned memory access efficiently:
- Uses `memcpy` for unaligned loads/stores (compiler optimizes to single instruction on x86-64)
- No alignment requirements for input/output buffers

### 5.4 Maximum Compressed Length

```cpp
MaxCompressedLength(input_size) = 32 + input_size + input_size / 6
```

This accounts for:
- 32 bytes: varint overhead + initial tag
- input_size: worst case (all literals with 1 byte overhead per 60 bytes)
- input_size / 6: additional worst-case overhead

---

## 6. Performance Characteristics

### 6.1 Time Complexity

**Compression:** O(n) with small constant factor
- Single pass through input
- Hash table operations are O(1)

**Decompression:** O(n) with very small constant factor
- Single pass through compressed data
- Mostly memory copy operations

### 6.2 Space Complexity

**Compression:**
- Hash table: 256-32768 entries (512 bytes - 64KB)
- Minimal stack usage

**Decompression:**
- No additional memory required
- Output buffer only

### 6.3 Throughput (Typical)

On modern x86-64 processors:
- **Compression**: 200-500 MB/s (single thread)
- **Decompression**: 500-1500 MB/s (single thread)
- Compression ratio: 1.5-2.5x for typical data

---

## 7. Format Guarantees and Constraints

1. **Maximum uncompressed size**: 2^32 - 1 bytes (4GB - 1)
2. **Maximum block size**: 65536 bytes
3. **Maximum match offset**: 65535 bytes (within a block)
4. **Maximum match length**: 64 bytes per copy
5. **Minimum match length**: 
   - 4 bytes for copy-1
   - 1 byte for copy-2 and copy-4
6. **Stream format**: Single compressed block (no framing)

---

## 8. Verification and Validation

The Snappy library includes several validation mechanisms:

1. **IsValidCompressedBuffer()**: Fast validation without full decompression
2. **Checksums**: Not included in format - assumed handled at higher level
3. **Length verification**: Decompressed length must match header
4. **Offset validation**: Copy offsets must not reference before buffer start

---

## 9. References

1. Original Snappy source: https://github.com/google/snappy
2. Format specification: snappy/format_description.txt
3. LZ77 compression: Ziv, J. and Lempel, A. (1977) "A Universal Algorithm for Sequential Data Compression"
