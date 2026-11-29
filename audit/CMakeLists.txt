cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Audit CUDA architecture")
endif()
project(gemm_independent_audit LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
find_package(CUDAToolkit REQUIRED)

# Recompile the original kernel sources with equivalent Release/architecture flags.
# No existing timer, CUDA owner, CPU oracle, validator or cuBLAS wrapper is used
# by the independent audit executable. gemm_cpu.cpp supplies GemmShape methods.
add_library(audited_kernels STATIC ../src/gemm_cpu.cpp ../src/gemm_naive.cu ../src/gemm_kernels.cu)
target_include_directories(audited_kernels PUBLIC ../include)
target_link_libraries(audited_kernels PUBLIC CUDA::cudart)
target_compile_options(audited_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ptxas-options=-v>)
add_executable(gemm_performance_audit audit_benchmark.cpp)
target_link_libraries(gemm_performance_audit PRIVATE audited_kernels CUDA::cublas)
target_compile_options(gemm_performance_audit PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off;-Wall;-Wextra>)

# This separate probe deliberately calls the OLD validator to test its strength.
# It is not used for independent benchmark validation.
add_executable(original_validator_probe validator_probe.cpp legacy_validation/gemm_validation.cpp)
target_include_directories(original_validator_probe BEFORE PRIVATE legacy_validation)
target_link_libraries(original_validator_probe PRIVATE audited_kernels)
