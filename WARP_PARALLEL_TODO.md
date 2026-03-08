# Warp-Level Parallelism Implementation Plan

## Current State
- Warp-level structure in place (4 warps per block, 32 threads per warp)
- Each warp processes one 64KB block
- Only lane 0 does work - other 31 threads idle

## Challenges for True Warp Parallelism

### 1. Sequential Output Stream
Snappy compression produces variable-length output:
- Literals: 1-5 byte tag + data
- Copies: 2-5 byte tag
- Output position depends on all previous positions

**Solution needed**: Prefix sum or two-pass approach to compute output positions.

### 2. Hash Table Access
All threads in warp access shared hash table:
- Reads: Can be parallel (shared memory broadcast)
- Writes: Need coordination to avoid races

**Solution needed**: Use warp shuffle for coordination or partition hash table.

### 3. Match Finding
Multiple threads can search for matches in parallel:
- Thread i checks candidate at position (ip + i)
- First match wins (warp ballot)

**Implementation**:
```cuda
// Parallel match finding across warp
bool has_match = false;
int match_len = 0;

// Each thread checks different offset
for (int offset = lane_id; offset < search_range; offset += 32) {
    if (is_match(ip + offset)) {
        has_match = true;
        match_len = compute_match_len();
        break;
    }
}

// Warp vote - find first match
unsigned mask = __ballot_sync(0xFFFFFFFF, has_match);
int first_match_lane = __ffs(mask) - 1;

// Broadcast match info from winning lane
match_len = __shfl_sync(0xFFFFFFFF, match_len, first_match_lane);
```

### 4. Parallel Memory Copy
EmitLiteral can be parallelized:
```cuda
// Each thread copies len/32 bytes
size_t bytes_per_thread = (len + 31) / 32;
size_t start = lane_id * bytes_per_thread;
size_t end = min(start + bytes_per_thread, len);
memcpy(op + start, literal + start, end - start);
```

## Recommended Implementation Steps

### Phase 1: Parallel Literal Copy
- Modify EmitLiteral to use all threads
- Measure improvement

### Phase 2: Parallel Match Finding
- Multiple threads search for matches
- Use warp ballot to find best match
- Measure improvement

### Phase 3: Two-Pass Compression
- First pass: Find all matches, store in shared memory
- Second pass: Emit output with parallel prefix sum
- Most complex but potentially 10-30x speedup

## Current Performance Baseline
- 10MB file: ~136ms (73 MB/s)
- CPU reference: ~5ms (2000 MB/s)
- Target with warp parallelism: <20ms (500+ MB/s)
