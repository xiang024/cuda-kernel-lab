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

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cuda_smoke_test COMMAND cuda_smoke_test)
    set_tests_properties(cuda_smoke_test PROPERTIES TIMEOUT 60)
endif()
