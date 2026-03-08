# CMakeLists.txt for Kimi CUDA Snappy

cmake_minimum_required(VERSION 3.18)

# Find CUDA
set(CMAKE_CUDA_COMPILER $ENV{CUDA_PATH}/bin/nvcc)
if(NOT EXISTS ${CMAKE_CUDA_COMPILER})
    set(CMAKE_CUDA_COMPILER /etc/alternatives/cuda/bin/nvcc)
endif()
if(NOT EXISTS ${CMAKE_CUDA_COMPILER})
    find_program(CMAKE_CUDA_COMPILER nvcc)
endif()

if(NOT EXISTS ${CMAKE_CUDA_COMPILER})
    message(FATAL_ERROR "CUDA compiler (nvcc) not found. Please set CUDA_PATH environment variable.")
endif()

message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")

project(kimi_cuda_snappy LANGUAGES CXX CUDA)

# C++ standard
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# CUDA architecture settings
set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86)

# Include CUDA directories
include_directories(${CUDAToolkit_INCLUDE_DIRS})
link_directories(${CUDAToolkit_LIBRARY_DIR})

# Source files
set(CUDA_SOURCES
    kimi_cuda_snappy_decompress.cu
    kimi_cuda_snappy_compress.cu
)

set(CPP_SOURCES
    kimi_cuda_snappy.cc
)

set(HEADERS
    kimi_cuda_snappy.h
    kimi_cuda_snappy_internal.cuh
)

# Create static library
add_library(kimi_cuda_snappy STATIC ${CUDA_SOURCES} ${CPP_SOURCES} ${HEADERS})

# Set CUDA properties
target_compile_options(kimi_cuda_snappy PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

# Include directories
target_include_directories(kimi_cuda_snappy 
    PUBLIC 
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
)

# Link CUDA libraries
target_link_libraries(kimi_cuda_snappy PUBLIC 
    CUDA::cudart
)

# Set properties for CUDA compilation
set_target_properties(kimi_cuda_snappy PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# Build test executable if tests are enabled
option(KIMI_CUDA_SNAPPY_BUILD_TESTS "Build tests" ON)

if(KIMI_CUDA_SNAPPY_BUILD_TESTS)
    # Find Google Snappy for comparison
    find_library(SNAPPY_LIB snappy PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../snappy/build)
    find_path(SNAPPY_INCLUDE snappy.h PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../snappy)
    
    # Test executable
    add_executable(kimi_cuda_snappy_test
        test_kimi_cuda_snappy.cc
    )
    
    target_link_libraries(kimi_cuda_snappy_test PRIVATE
        kimi_cuda_snappy
        CUDA::cudart
    )
    
    if(SNAPPY_LIB AND SNAPPY_INCLUDE)
        target_include_directories(kimi_cuda_snappy_test PRIVATE ${SNAPPY_INCLUDE})
        target_include_directories(kimi_cuda_snappy_test PRIVATE ${SNAPPY_INCLUDE}/build)
        target_link_libraries(kimi_cuda_snappy_test PRIVATE ${SNAPPY_LIB})
        target_compile_definitions(kimi_cuda_snappy_test PRIVATE HAVE_REFERENCE_SNAPPY=1)
        message(STATUS "Found reference Snappy: ${SNAPPY_LIB}")
    else()
        message(WARNING "Reference Snappy not found. Tests will run without CPU comparison.")
    endif()
    
    # Copy test data
    file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../snappy/testdata 
         DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

# Benchmark executable
option(KIMI_CUDA_SNAPPY_BUILD_BENCHMARK "Build benchmark" ON)

if(KIMI_CUDA_SNAPPY_BUILD_BENCHMARK)
    add_executable(kimi_cuda_snappy_benchmark
        benchmark_kimi_cuda_snappy.cc
    )
    
    target_link_libraries(kimi_cuda_snappy_benchmark PRIVATE
        kimi_cuda_snappy
        CUDA::cudart
    )
    
    if(SNAPPY_LIB AND SNAPPY_INCLUDE)
        target_include_directories(kimi_cuda_snappy_benchmark PRIVATE ${SNAPPY_INCLUDE})
        target_include_directories(kimi_cuda_snappy_benchmark PRIVATE ${SNAPPY_INCLUDE}/build)
        target_link_libraries(kimi_cuda_snappy_benchmark PRIVATE ${SNAPPY_LIB})
        target_compile_definitions(kimi_cuda_snappy_benchmark PRIVATE HAVE_REFERENCE_SNAPPY=1)
    endif()
endif()

# Installation
install(TARGETS kimi_cuda_snappy
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES kimi_cuda_snappy.h DESTINATION include)

# Print configuration
message(STATUS "")
message(STATUS "Kimi CUDA Snappy Configuration:")
message(STATUS "  CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "  CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Build Tests: ${KIMI_CUDA_SNAPPY_BUILD_TESTS}")
message(STATUS "  Build Benchmark: ${KIMI_CUDA_SNAPPY_BUILD_BENCHMARK}")
message(STATUS "")
