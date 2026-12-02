cmake_minimum_required(VERSION 3.24)

# Set this before enabling CUDA so compiler defaults do not override our GPU.
# Override with -DCMAKE_CUDA_ARCHITECTURES=<architecture>.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures to compile")
endif()

project(cuda_kernel_lab VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)
if(NOT TARGET CUDA::cublas)
    message(FATAL_ERROR "The CUDA toolkit must provide cuBLAS")
endif()
get_target_property(CUBLAS_LIBRARY CUDA::cublas IMPORTED_LOCATION)
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_LIBRARIES CUDA::cublas)
check_cxx_source_compiles([=[
    #include <cublas_v2.h>
    int main() {
        return cublasGetStatusString(CUBLAS_STATUS_SUCCESS) == nullptr;
    }
]=] CUDA_LAB_CUBLAS_LINKS)
cmake_pop_check_state()
if(NOT CUDA_LAB_CUBLAS_LINKS)
    message(FATAL_ERROR "cuBLAS header and library compile/link check failed")
endif()
message(STATUS "CUDA toolkit version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "cuBLAS library: ${CUBLAS_LIBRARY}")

add_executable(cuda_smoke_test tests/cuda_smoke_test.cu)
target_include_directories(cuda_smoke_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cuda_smoke_test PRIVATE CUDA::cudart)

add_library(cuda_lab_gemm STATIC src/gemm_cpu.cpp src/gemm_naive.cu src/gemm_cublas.cpp src/gemm_kernels.cu)
target_include_directories(cuda_lab_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cuda_lab_gemm PUBLIC CUDA::cudart CUDA::cublas)
# Keep the scalar CPU oracle's multiplication and accumulation distinct.
target_compile_options(cuda_lab_gemm PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>)
target_compile_options(cuda_lab_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ptxas-options=-v>)

add_library(gemm_validation STATIC src/gemm_validation.cpp src/gemm_reference.cu)
target_link_libraries(gemm_validation PUBLIC cuda_lab_gemm)
target_compile_options(gemm_validation PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>)
target_compile_options(gemm_validation PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(gemm_test tests/gemm_test.cpp)
target_link_libraries(gemm_test PRIVATE gemm_validation)
add_executable(gemm_optimized_test tests/gemm_optimized_test.cpp)
target_link_libraries(gemm_optimized_test PRIVATE gemm_validation)
add_executable(gemm_validation_regression tests/gemm_validation_regression.cu)
target_link_libraries(gemm_validation_regression PRIVATE gemm_validation)
add_executable(gemm_large_validation tests/gemm_large_validation.cpp)
target_link_libraries(gemm_large_validation PRIVATE gemm_validation)

add_executable(gemm_benchmark benchmarks/gemm_benchmark.cpp)
target_link_libraries(gemm_benchmark PRIVATE gemm_validation)
string(REPLACE ";" "," CUDA_LAB_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(gemm_benchmark PRIVATE
    CUDA_LAB_NVCC_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
    CUDA_LAB_HOST_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    CUDA_LAB_BUILD_TYPE="$<CONFIG>"
    CUDA_LAB_ARCHITECTURES="${CUDA_LAB_ARCHITECTURES}")

find_path(CUDA_LAB_CUB_INCLUDE_DIR cub/device/device_reduce.cuh
    HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl)
if(NOT CUDA_LAB_CUB_INCLUDE_DIR)
    message(FATAL_ERROR "CUB headers not found in the selected CUDA toolkit; set CUDA_LAB_CUB_INCLUDE_DIR")
endif()
message(STATUS "CUB header root: ${CUDA_LAB_CUB_INCLUDE_DIR}")
add_library(cuda_lab_reduction STATIC
    src/reduction_cpu.cpp src/reduction_baseline.cu src/reduction_shared.cu
    src/reduction_warp.cu src/reduction_two_stage.cu src/reduction_cub.cu)
target_include_directories(cuda_lab_reduction PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(cuda_lab_reduction SYSTEM PRIVATE ${CUDA_LAB_CUB_INCLUDE_DIR})
target_link_libraries(cuda_lab_reduction PUBLIC CUDA::cudart)
target_compile_options(cuda_lab_reduction PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--ftz=false>)
add_executable(reduction_test tests/reduction_test.cpp)
target_link_libraries(reduction_test PRIVATE cuda_lab_reduction)
add_executable(reduction_benchmark benchmarks/reduction_benchmark.cpp)
target_link_libraries(reduction_benchmark PRIVATE cuda_lab_reduction)
target_compile_definitions(reduction_benchmark PRIVATE
    CUDA_LAB_NVCC_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
    CUDA_LAB_HOST_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    CUDA_LAB_BUILD_TYPE="$<CONFIG>"
    CUDA_LAB_ARCHITECTURES="${CUDA_LAB_ARCHITECTURES}")

include(CTest)
if(BUILD_TESTING)
    add_test(NAME reduction_baseline_correctness COMMAND reduction_test --variant atomic_block)
    set_tests_properties(reduction_baseline_correctness PROPERTIES TIMEOUT 180)
    add_test(NAME reduction_shared_correctness COMMAND reduction_test --variant shared_tree)
    set_tests_properties(reduction_shared_correctness PROPERTIES TIMEOUT 180)
    add_test(NAME reduction_warp_correctness COMMAND reduction_test --variant warp_shuffle)
    set_tests_properties(reduction_warp_correctness PROPERTIES TIMEOUT 180)
    add_test(NAME reduction_two_stage_correctness COMMAND reduction_test --variant two_stage)
    set_tests_properties(reduction_two_stage_correctness PROPERTIES TIMEOUT 300)
    add_test(NAME reduction_cub_correctness COMMAND reduction_test --variant cub)
    set_tests_properties(reduction_cub_correctness PROPERTIES TIMEOUT 300)
    add_test(NAME cuda_smoke_test COMMAND cuda_smoke_test)
    set_tests_properties(cuda_smoke_test PROPERTIES TIMEOUT 60)
    add_test(NAME gemm_correctness COMMAND gemm_test)
    set_tests_properties(gemm_correctness PROPERTIES TIMEOUT 180)
    add_test(NAME gemm_optimized_correctness COMMAND gemm_optimized_test)
    set_tests_properties(gemm_optimized_correctness PROPERTIES TIMEOUT 300)
    add_test(NAME gemm_validation_regression COMMAND gemm_validation_regression)
    set_tests_properties(gemm_validation_regression PROPERTIES TIMEOUT 300)
endif()
