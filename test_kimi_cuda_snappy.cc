// Copyright 2025 - Kimi CUDA Snappy Implementation
// Comprehensive test suite

#include "kimi_cuda_snappy.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <chrono>
#include <random>
#include <dirent.h>
#include <sys/stat.h>

#ifdef HAVE_REFERENCE_SNAPPY
#include "snappy.h"
#endif

using namespace kimi_cuda_snappy;

// Test result tracking
struct TestStats {
    int passed = 0;
    int failed = 0;
    int skipped = 0;
};

static TestStats g_stats;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            g_stats.failed++; \
            return false; \
        } \
    } while(0)

#define RUN_TEST(name) \
    do { \
        std::cout << "Running " << #name << "... "; \
        if (name()) { \
            std::cout << "PASSED" << std::endl; \
            g_stats.passed++; \
        } else { \
            std::cout << "FAILED" << std::endl; \
        } \
    } while(0)

// Read file into string
std::string ReadFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return "";
    
    return std::string((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
}

// Generate random data
std::string GenerateRandomData(size_t size, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    
    std::string data;
    data.reserve(size);
    for (size_t i = 0; i < size; i++) {
        data.push_back(static_cast<char>(dist(rng)));
    }
    return data;
}

// Generate compressible data (repeated patterns)
std::string GenerateCompressibleData(size_t size, int pattern_len) {
    std::string pattern;
    for (int i = 0; i < pattern_len; i++) {
        pattern.push_back(static_cast<char>('a' + (i % 26)));
    }
    
    std::string data;
    data.reserve(size);
    while (data.size() < size) {
        data += pattern;
    }
    data.resize(size);
    return data;
}

// Generate HTML-like data
std::string GenerateHTMLData(size_t size) {
    const char* tags[] = {"<html>", "<body>", "<div>", "<span>", "<p>", 
                          "</p>", "</span>", "</div>", "</body>", "</html>"};
    std::string data;
    data.reserve(size);
    
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> tag_dist(0, 9);
    std::uniform_int_distribution<int> char_dist(32, 126);
    
    while (data.size() < size) {
        // Add tag
        const char* tag = tags[tag_dist(rng)];
        data += tag;
        
        // Add some text
        int text_len = rng() % 50;
        for (int i = 0; i < text_len && data.size() < size; i++) {
            data.push_back(static_cast<char>(char_dist(rng)));
        }
    }
    data.resize(size);
    return data;
}

// Test 1: Empty input
bool TestEmptyInput() {
    const char* input = "";
    size_t input_len = 0;
    
    char compressed[256];
    size_t compressed_len = sizeof(compressed);
    
    Status s = Compress(input, input_len, compressed, &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Empty compression failed");
    TEST_ASSERT(compressed_len > 0, "Empty compression produced no output");
    
    char uncompressed[256];
    size_t uncompressed_len = sizeof(uncompressed);
    
    s = Uncompress(compressed, compressed_len, uncompressed, &uncompressed_len);
    TEST_ASSERT(s == Status::kOk, "Empty decompression failed");
    TEST_ASSERT(uncompressed_len == 0, "Empty decompression produced non-empty output");
    
    return true;
}

// Test 2: Simple literal
bool TestSimpleLiteral() {
    const char* input = "Hello, World!";
    size_t input_len = strlen(input);
    
    char compressed[256];
    size_t compressed_len = sizeof(compressed);
    
    Status s = Compress(input, input_len, compressed, &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Simple literal compression failed");
    
    char uncompressed[256];
    size_t uncompressed_len = sizeof(uncompressed);
    
    s = Uncompress(compressed, compressed_len, uncompressed, &uncompressed_len);
    TEST_ASSERT(s == Status::kOk, "Simple literal decompression failed");
    TEST_ASSERT(uncompressed_len == input_len, "Length mismatch");
    TEST_ASSERT(memcmp(input, uncompressed, input_len) == 0, "Content mismatch");
    
    return true;
}

// Test 3: Repeating pattern (highly compressible)
bool TestRepeatingPattern() {
    std::string input = GenerateCompressibleData(10000, 100);
    
    std::vector<char> compressed(MaxCompressedLength(input.size()));
    size_t compressed_len = compressed.size();
    
    Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Repeating pattern compression failed");
    TEST_ASSERT(compressed_len < input.size(), "Compression did not reduce size");
    
    std::vector<char> uncompressed(input.size());
    size_t uncompressed_len = uncompressed.size();
    
    s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
    TEST_ASSERT(s == Status::kOk, "Repeating pattern decompression failed");
    TEST_ASSERT(uncompressed_len == input.size(), "Length mismatch");
    TEST_ASSERT(memcmp(input.data(), uncompressed.data(), input.size()) == 0, "Content mismatch");
    
    std::cout << " (compressed " << input.size() << " -> " << compressed_len 
              << ", ratio " << (double)input.size() / compressed_len << "x)";
    
    return true;
}

// Test 4: Random data (hard to compress)
bool TestRandomData() {
    std::string input = GenerateRandomData(10000, 12345);
    
    std::vector<char> compressed(MaxCompressedLength(input.size()));
    size_t compressed_len = compressed.size();
    
    Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Random data compression failed");
    // Random data may not compress well - that's OK
    
    std::vector<char> uncompressed(input.size());
    size_t uncompressed_len = uncompressed.size();
    
    s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
    TEST_ASSERT(s == Status::kOk, "Random data decompression failed");
    TEST_ASSERT(uncompressed_len == input.size(), "Length mismatch");
    TEST_ASSERT(memcmp(input.data(), uncompressed.data(), input.size()) == 0, "Content mismatch");
    
    std::cout << " (compressed " << input.size() << " -> " << compressed_len << ")";
    
    return true;
}

// Test 5: Various sizes
bool TestVariousSizes() {
    std::vector<size_t> sizes = {1, 10, 100, 1000, 10000, 100000};
    
    for (size_t size : sizes) {
        std::string input = GenerateCompressibleData(size, 50);
        
        std::vector<char> compressed(MaxCompressedLength(input.size()));
        size_t compressed_len = compressed.size();
        
        Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
        TEST_ASSERT(s == Status::kOk, "Compression failed for size " + std::to_string(size));
        
        std::vector<char> uncompressed(input.size());
        size_t uncompressed_len = uncompressed.size();
        
        s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
        TEST_ASSERT(s == Status::kOk, "Decompression failed for size " + std::to_string(size));
        TEST_ASSERT(uncompressed_len == input.size(), "Length mismatch for size " + std::to_string(size));
        TEST_ASSERT(memcmp(input.data(), uncompressed.data(), input.size()) == 0, 
                    "Content mismatch for size " + std::to_string(size));
    }
    
    return true;
}

// Test 6: Buffer too small
bool TestBufferTooSmall() {
    std::string input = "Hello, World!";
    
    char compressed[1];  // Too small
    size_t compressed_len = sizeof(compressed);
    
    Status s = Compress(input.data(), input.size(), compressed, &compressed_len);
    TEST_ASSERT(s == Status::kBufferTooSmall, "Should have returned buffer too small");
    
    return true;
}

// Test 7: GetUncompressedLength
bool TestGetUncompressedLength() {
    std::string input = GenerateCompressibleData(1000, 50);
    
    std::vector<char> compressed(MaxCompressedLength(input.size()));
    size_t compressed_len = compressed.size();
    
    Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Compression failed");
    
    size_t uncompressed_len = 0;
    bool ok = GetUncompressedLength(compressed.data(), compressed_len, &uncompressed_len);
    TEST_ASSERT(ok, "GetUncompressedLength returned false");
    TEST_ASSERT(uncompressed_len == input.size(), "Length mismatch");
    
    return true;
}

// Test 8: IsValidCompressedBuffer
bool TestIsValidCompressedBuffer() {
    std::string input = GenerateCompressibleData(1000, 50);
    
    std::vector<char> compressed(MaxCompressedLength(input.size()));
    size_t compressed_len = compressed.size();
    
    Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
    TEST_ASSERT(s == Status::kOk, "Compression failed");
    
    bool valid = IsValidCompressedBuffer(compressed.data(), compressed_len);
    TEST_ASSERT(valid, "Valid buffer marked as invalid");
    
    // Corrupt the buffer
    compressed[compressed_len / 2] ^= 0xFF;
    valid = IsValidCompressedBuffer(compressed.data(), compressed_len);
    TEST_ASSERT(!valid, "Corrupted buffer should be invalid");
    
    return true;
}

// Test 9: Compare with reference Snappy
#ifdef HAVE_REFERENCE_SNAPPY
bool TestReferenceCompatibility() {
    std::vector<std::string> test_cases = {
        "",
        "a",
        "Hello, World!",
        GenerateCompressibleData(10000, 100),
        GenerateRandomData(10000, 42),
        GenerateHTMLData(50000)
    };
    
    for (size_t i = 0; i < test_cases.size(); i++) {
        const auto& input = test_cases[i];
        
        // Compress with reference Snappy
        std::string ref_compressed;
        snappy::Compress(input.data(), input.size(), &ref_compressed);
        
        // Decompress with CUDA
        std::vector<char> cuda_uncompressed(input.size() + 100);
        size_t cuda_uncompressed_len = cuda_uncompressed.size();
        Status s = Uncompress(ref_compressed.data(), ref_compressed.size(),
                             cuda_uncompressed.data(), &cuda_uncompressed_len);
        if (s != Status::kOk) {
            std::cerr << "Debug: case " << i << " failed with status " << (int)s 
                      << ", input_size=" << input.size() 
                      << ", compressed_size=" << ref_compressed.size()
                      << ", output_buffer=" << cuda_uncompressed.size() << std::endl;
        }
        TEST_ASSERT(s == Status::kOk, "Reference->CUDA decompression failed for case " + std::to_string(i));
        TEST_ASSERT(cuda_uncompressed_len == input.size(), "Length mismatch for case " + std::to_string(i));
        TEST_ASSERT(memcmp(input.data(), cuda_uncompressed.data(), input.size()) == 0,
                    "Content mismatch for case " + std::to_string(i));
        
        // Compress with CUDA
        std::vector<char> cuda_compressed(MaxCompressedLength(input.size()));
        size_t cuda_compressed_len = cuda_compressed.size();
        s = Compress(input.data(), input.size(), cuda_compressed.data(), &cuda_compressed_len);
        TEST_ASSERT(s == Status::kOk, "CUDA compression failed for case " + std::to_string(i));
        
        // Decompress with reference
        std::string ref_uncompressed;
        bool ok = snappy::Uncompress(cuda_compressed.data(), cuda_compressed_len, &ref_uncompressed);
        TEST_ASSERT(ok, "CUDA->Reference decompression failed for case " + std::to_string(i));
        TEST_ASSERT(ref_uncompressed.size() == input.size(), 
                    "Reference length mismatch for case " + std::to_string(i));
        TEST_ASSERT(ref_uncompressed == input,
                    "Reference content mismatch for case " + std::to_string(i));
    }
    
    std::cout << " (" << test_cases.size() << " cases)";
    
    return true;
}
#endif

// Test 11: Test data files
bool TestDataFiles() {
    std::string testdata_dir = "testdata";
    DIR* dir = opendir(testdata_dir.c_str());
    if (!dir) {
        std::cout << " (skipped - no testdata)";
        g_stats.skipped++;
        return true;  // Skip if no testdata
    }
    
    int files_tested = 0;
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string filename = entry->d_name;
        
        // Skip non-regular files and already compressed files
        if (filename.find(".snappy") != std::string::npos) continue;
        if (filename == "." || filename == "..") continue;
        
        std::string path = testdata_dir + "/" + filename;
        struct stat st;
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        
        std::string data = ReadFile(path);
        if (data.empty()) continue;
        
        std::vector<char> compressed(MaxCompressedLength(data.size()));
        size_t compressed_len = compressed.size();
        
        Status s = Compress(data.data(), data.size(), compressed.data(), &compressed_len);
        if (s != Status::kOk) {
            std::cerr << "  FAIL: Compression failed for " << filename << std::endl;
            closedir(dir);
            return false;
        }
        
        std::vector<char> uncompressed(data.size());
        size_t uncompressed_len = uncompressed.size();
        
        s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
        if (s != Status::kOk) {
            std::cerr << "  FAIL: Decompression failed for " << filename << std::endl;
            closedir(dir);
            return false;
        }
        
        if (uncompressed_len != data.size() ||
            memcmp(data.data(), uncompressed.data(), data.size()) != 0) {
            std::cerr << "  FAIL: Content mismatch for " << filename << std::endl;
            closedir(dir);
            return false;
        }
        
        files_tested++;
    }
    
    closedir(dir);
    std::cout << " (" << files_tested << " files)";
    
    if (files_tested == 0) {
        std::cout << " skipped";
        g_stats.skipped++;
    }
    
    return true;
}

// Test 12: Long literals (> 60 bytes)
bool TestLongLiterals() {
    // Test various literal sizes
    std::vector<size_t> sizes = {60, 61, 100, 256, 1000, 10000};
    
    for (size_t size : sizes) {
        // Generate data with unique bytes (no compression possible)
        std::string input;
        input.reserve(size);
        for (size_t i = 0; i < size; i++) {
            input.push_back(static_cast<char>(i % 256));
        }
        
        std::vector<char> compressed(MaxCompressedLength(input.size()));
        size_t compressed_len = compressed.size();
        
        Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
        TEST_ASSERT(s == Status::kOk, "Long literal compression failed for size " + std::to_string(size));
        
        std::vector<char> uncompressed(input.size());
        size_t uncompressed_len = uncompressed.size();
        
        s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
        TEST_ASSERT(s == Status::kOk, "Long literal decompression failed for size " + std::to_string(size));
        TEST_ASSERT(uncompressed_len == input.size(), "Long literal length mismatch");
        TEST_ASSERT(memcmp(input.data(), uncompressed.data(), input.size()) == 0, 
                    "Long literal content mismatch");
    }
    
    return true;
}

// Test 13: Copy operations
bool TestCopyOperations() {
    // Test copy-1 (offset < 2048, length 4-11)
    {
        std::string input(100, 'a');
        input += input;  // Copy of previous 100 bytes
        
        std::vector<char> compressed(MaxCompressedLength(input.size()));
        size_t compressed_len = compressed.size();
        
        Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
        TEST_ASSERT(s == Status::kOk, "Copy-1 compression failed");
        
        std::vector<char> uncompressed(input.size());
        size_t uncompressed_len = uncompressed.size();
        
        s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
        TEST_ASSERT(s == Status::kOk, "Copy-1 decompression failed");
        TEST_ASSERT(uncompressed_len == input.size(), "Copy-1 length mismatch");
    }
    
    // Test copy-2 (offset < 65536)
    {
        std::string input(1000, 'b');
        input += std::string(500, 'b');  // Should use copy-2
        
        std::vector<char> compressed(MaxCompressedLength(input.size()));
        size_t compressed_len = compressed.size();
        
        Status s = Compress(input.data(), input.size(), compressed.data(), &compressed_len);
        TEST_ASSERT(s == Status::kOk, "Copy-2 compression failed");
        
        std::vector<char> uncompressed(input.size());
        size_t uncompressed_len = uncompressed.size();
        
        s = Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
        TEST_ASSERT(s == Status::kOk, "Copy-2 decompression failed");
        TEST_ASSERT(uncompressed_len == input.size(), "Copy-2 length mismatch");
    }
    
    return true;
}

int main(int argc, char** argv) {
    std::cout << "============================================" << std::endl;
    std::cout << "Kimi CUDA Snappy Test Suite" << std::endl;
    std::cout << "============================================" << std::endl;
    std::cout << std::endl;
    
    // Check CUDA availability
    int device_count = GetDeviceCount();
    if (device_count == 0) {
        std::cerr << "ERROR: No CUDA devices found!" << std::endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    GetDeviceProperties(&prop, 0);
    std::cout << "CUDA Device: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << std::endl;
    
    // Run tests
    RUN_TEST(TestEmptyInput);
    RUN_TEST(TestSimpleLiteral);
    RUN_TEST(TestRepeatingPattern);
    RUN_TEST(TestRandomData);
    RUN_TEST(TestVariousSizes);
    RUN_TEST(TestBufferTooSmall);
    RUN_TEST(TestGetUncompressedLength);
    RUN_TEST(TestIsValidCompressedBuffer);
    RUN_TEST(TestLongLiterals);
    RUN_TEST(TestCopyOperations);
    RUN_TEST(TestDataFiles);
    
#ifdef HAVE_REFERENCE_SNAPPY
    RUN_TEST(TestReferenceCompatibility);
#else
    std::cout << "TestReferenceCompatibility... SKIPPED (no reference snappy)" << std::endl;
    g_stats.skipped++;
#endif
    
    // Summary
    std::cout << std::endl;
    std::cout << "============================================" << std::endl;
    std::cout << "Test Summary:" << std::endl;
    std::cout << "  Passed:  " << g_stats.passed << std::endl;
    std::cout << "  Failed:  " << g_stats.failed << std::endl;
    std::cout << "  Skipped: " << g_stats.skipped << std::endl;
    std::cout << "============================================" << std::endl;
    
    return (g_stats.failed > 0) ? 1 : 0;
}
