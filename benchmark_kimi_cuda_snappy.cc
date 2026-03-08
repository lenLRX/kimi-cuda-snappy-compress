// Copyright 2025 - Kimi CUDA Snappy Implementation
// Performance benchmark suite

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
#include <iomanip>
#include <algorithm>

#ifdef HAVE_REFERENCE_SNAPPY
#include "snappy.h"
#endif

using namespace kimi_cuda_snappy;

// Timer class
class Timer {
public:
    using Clock = std::chrono::high_resolution_clock;
    using TimePoint = Clock::time_point;
    using Duration = std::chrono::duration<double>;
    
    void Start() { start_ = Clock::now(); }
    void Stop() { end_ = Clock::now(); }
    double ElapsedMicroseconds() const {
        return std::chrono::duration_cast<std::chrono::microseconds>(end_ - start_).count();
    }
    double ElapsedMilliseconds() const {
        return ElapsedMicroseconds() / 1000.0;
    }
    double ElapsedSeconds() const {
        return ElapsedMicroseconds() / 1000000.0;
    }
    
private:
    TimePoint start_;
    TimePoint end_;
};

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

// Generate compressible data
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
        const char* tag = tags[tag_dist(rng)];
        data += tag;
        
        int text_len = rng() % 50;
        for (int i = 0; i < text_len && data.size() < size; i++) {
            data.push_back(static_cast<char>(char_dist(rng)));
        }
    }
    data.resize(size);
    return data;
}

// Benchmark result structure
struct BenchmarkResult {
    std::string name;
    size_t input_size;
    size_t compressed_size;
    double compress_time_ms;
    double decompress_time_ms;
    double throughput_compress_mbps;
    double throughput_decompress_mbps;
    double ratio;
    
#ifdef HAVE_REFERENCE_SNAPPY
    double ref_compress_time_ms;
    double ref_decompress_time_ms;
    double ref_throughput_compress_mbps;
    double ref_throughput_decompress_mbps;
    double speedup_compress;
    double speedup_decompress;
#endif
};

// Run benchmark on a dataset
BenchmarkResult BenchmarkDataset(const std::string& name, const std::string& data, int iterations) {
    BenchmarkResult result;
    result.name = name;
    result.input_size = data.size();
    
    // Warmup CUDA
    {
        std::vector<char> compressed(MaxCompressedLength(data.size()));
        size_t compressed_len = compressed.size();
        Compress(data.data(), data.size(), compressed.data(), &compressed_len);
        
        std::vector<char> uncompressed(data.size());
        size_t uncompressed_len = uncompressed.size();
        Uncompress(compressed.data(), compressed_len, uncompressed.data(), &uncompressed_len);
    }
    
    // CUDA Compression benchmark
    {
        std::vector<char> compressed(MaxCompressedLength(data.size()));
        
        Timer timer;
        timer.Start();
        for (int i = 0; i < iterations; i++) {
            size_t compressed_len = compressed.size();
            Status s = Compress(data.data(), data.size(), compressed.data(), &compressed_len);
            if (s != Status::kOk) {
                std::cerr << "CUDA compression failed: " << (int)s << std::endl;
            }
            if (i == 0) {
                result.compressed_size = compressed_len;
            }
        }
        timer.Stop();
        
        result.compress_time_ms = timer.ElapsedMilliseconds() / iterations;
        result.throughput_compress_mbps = (result.input_size / (1024.0 * 1024.0)) / 
                                          (result.compress_time_ms / 1000.0);
        result.ratio = (double)result.input_size / result.compressed_size;
    }
    
    // CUDA Decompression benchmark
    {
        // First compress
        std::vector<char> compressed(MaxCompressedLength(data.size()));
        size_t compressed_len = compressed.size();
        Compress(data.data(), data.size(), compressed.data(), &compressed_len);
        
        std::vector<char> uncompressed(data.size());
        
        Timer timer;
        timer.Start();
        for (int i = 0; i < iterations; i++) {
            size_t uncompressed_len = uncompressed.size();
            Status s = Uncompress(compressed.data(), compressed_len, 
                                  uncompressed.data(), &uncompressed_len);
            if (s != Status::kOk) {
                std::cerr << "CUDA decompression failed: " << (int)s << std::endl;
            }
        }
        timer.Stop();
        
        result.decompress_time_ms = timer.ElapsedMilliseconds() / iterations;
        result.throughput_decompress_mbps = (result.input_size / (1024.0 * 1024.0)) / 
                                            (result.decompress_time_ms / 1000.0);
    }
    
#ifdef HAVE_REFERENCE_SNAPPY
    // Reference Compression benchmark
    {
        std::string compressed;
        
        Timer timer;
        timer.Start();
        for (int i = 0; i < iterations; i++) {
            snappy::Compress(data.data(), data.size(), &compressed);
        }
        timer.Stop();
        
        result.ref_compress_time_ms = timer.ElapsedMilliseconds() / iterations;
        result.ref_throughput_compress_mbps = (result.input_size / (1024.0 * 1024.0)) / 
                                               (result.ref_compress_time_ms / 1000.0);
    }
    
    // Reference Decompression benchmark
    {
        std::string compressed;
        snappy::Compress(data.data(), data.size(), &compressed);
        
        std::string uncompressed;
        
        Timer timer;
        timer.Start();
        for (int i = 0; i < iterations; i++) {
            snappy::Uncompress(compressed.data(), compressed.size(), &uncompressed);
        }
        timer.Stop();
        
        result.ref_decompress_time_ms = timer.ElapsedMilliseconds() / iterations;
        result.ref_throughput_decompress_mbps = (result.input_size / (1024.0 * 1024.0)) / 
                                                 (result.ref_decompress_time_ms / 1000.0);
    }
    
    // Calculate speedups
    result.speedup_compress = result.ref_compress_time_ms / result.compress_time_ms;
    result.speedup_decompress = result.ref_decompress_time_ms / result.decompress_time_ms;
#endif
    
    return result;
}

// Print results table
void PrintResults(const std::vector<BenchmarkResult>& results) {
    std::cout << std::endl;
    std::cout << "================================================================================" << std::endl;
    std::cout << "BENCHMARK RESULTS" << std::endl;
    std::cout << "================================================================================" << std::endl;
    
    // Print header
    std::cout << std::left << std::setw(20) << "Dataset"
              << std::right << std::setw(12) << "Size"
              << std::setw(10) << "Ratio"
              << std::setw(12) << "CUDA-C"
              << std::setw(12) << "CUDA-D"
#ifdef HAVE_REFERENCE_SNAPPY
              << std::setw(12) << "CPU-C"
              << std::setw(12) << "CPU-D"
              << std::setw(10) << "Speedup-C"
              << std::setw(10) << "Speedup-D"
#endif
              << std::endl;
    
    std::cout << std::left << std::setw(20) << ""
              << std::right << std::setw(12) << "(bytes)"
              << std::setw(10) << ""
              << std::setw(12) << "(MB/s)"
              << std::setw(12) << "(MB/s)"
#ifdef HAVE_REFERENCE_SNAPPY
              << std::setw(12) << "(MB/s)"
              << std::setw(12) << "(MB/s)"
              << std::setw(10) << ""
              << std::setw(10) << ""
#endif
              << std::endl;
    
    std::cout << "--------------------------------------------------------------------------------" << std::endl;
    
    // Calculate averages
    double avg_ratio = 0;
    double avg_cuda_c = 0;
    double avg_cuda_d = 0;
#ifdef HAVE_REFERENCE_SNAPPY
    double avg_cpu_c = 0;
    double avg_cpu_d = 0;
    double avg_speedup_c = 0;
    double avg_speedup_d = 0;
#endif
    
    for (const auto& r : results) {
        std::cout << std::left << std::setw(20) << r.name.substr(0, 20)
                  << std::right << std::setw(12) << r.input_size
                  << std::setw(10) << std::fixed << std::setprecision(2) << r.ratio
                  << std::setw(12) << std::setprecision(1) << r.throughput_compress_mbps
                  << std::setw(12) << std::setprecision(1) << r.throughput_decompress_mbps
#ifdef HAVE_REFERENCE_SNAPPY
                  << std::setw(12) << std::setprecision(1) << r.ref_throughput_compress_mbps
                  << std::setw(12) << std::setprecision(1) << r.ref_throughput_decompress_mbps
                  << std::setw(10) << std::setprecision(2) << r.speedup_compress
                  << std::setw(10) << std::setprecision(2) << r.speedup_decompress
#endif
                  << std::endl;
        
        avg_ratio += r.ratio;
        avg_cuda_c += r.throughput_compress_mbps;
        avg_cuda_d += r.throughput_decompress_mbps;
#ifdef HAVE_REFERENCE_SNAPPY
        avg_cpu_c += r.ref_throughput_compress_mbps;
        avg_cpu_d += r.ref_throughput_decompress_mbps;
        avg_speedup_c += r.speedup_compress;
        avg_speedup_d += r.speedup_decompress;
#endif
    }
    
    std::cout << "--------------------------------------------------------------------------------" << std::endl;
    
    int n = results.size();
    std::cout << std::left << std::setw(20) << "AVERAGE"
              << std::right << std::setw(12) << ""
              << std::setw(10) << std::fixed << std::setprecision(2) << (avg_ratio / n)
              << std::setw(12) << std::setprecision(1) << (avg_cuda_c / n)
              << std::setw(12) << std::setprecision(1) << (avg_cuda_d / n)
#ifdef HAVE_REFERENCE_SNAPPY
              << std::setw(12) << std::setprecision(1) << (avg_cpu_c / n)
              << std::setw(12) << std::setprecision(1) << (avg_cpu_d / n)
              << std::setw(10) << std::setprecision(2) << (avg_speedup_c / n)
              << std::setw(10) << std::setprecision(2) << (avg_speedup_d / n)
#endif
              << std::endl;
    
    std::cout << "================================================================================" << std::endl;
}

int main(int argc, char** argv) {
    std::cout << "============================================" << std::endl;
    std::cout << "Kimi CUDA Snappy Benchmark" << std::endl;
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
    std::cout << "Memory: " << (prop.totalGlobalMem / (1024*1024)) << " MB" << std::endl;
    std::cout << std::endl;
    
    int iterations = 10;
    if (argc > 1) {
        iterations = std::atoi(argv[1]);
    }
    std::cout << "Iterations per test: " << iterations << std::endl;
    std::cout << std::endl;
    
    std::vector<BenchmarkResult> results;
    
    // Define test datasets - use larger sizes to amortize GPU transfer overhead
    struct Dataset {
        std::string name;
        std::string data;
    };
    
    std::vector<Dataset> datasets = {
        {"random_1MB", GenerateRandomData(1000000, 1)},
        {"random_10MB", GenerateRandomData(10000000, 2)},
        {"repeat_1MB", GenerateCompressibleData(1000000, 100)},
        {"repeat_10MB", GenerateCompressibleData(10000000, 100)},
        {"html_1MB", GenerateHTMLData(1000000)},
        {"html_10MB", GenerateHTMLData(10000000)},
    };
    
    // Run benchmarks
    for (const auto& ds : datasets) {
        std::cout << "Benchmarking " << ds.name << "..." << std::flush;
        results.push_back(BenchmarkDataset(ds.name, ds.data, iterations));
        std::cout << " Done" << std::endl;
    }
    
    // Print results
    PrintResults(results);
    
    return 0;
}
