cmake_minimum_required(VERSION 3.24)

# Target NVIDIA Blackwell DGX Spark GB10 (sm_121a) and RTX PRO 6000 (sm_120a)
set(HY41_CUDA_ARCH "121a" CACHE STRING "CUDA SM architecture(s) (121a=DGX Spark GB10, 120a=RTX PRO)")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${HY41_CUDA_ARCH}")
endif()

project(hy41 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

find_library(IBVERBS_LIB ibverbs)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
if(IBVERBS_LIB AND IBVERBS_INCLUDE_DIR)
  set(HY41_HAS_IBVERBS ON)
  message(STATUS "hy41: libibverbs found (${IBVERBS_LIB}) - 2x/4x DGX Spark ConnectX-7 RoCEv2 ENABLED")
else()
  set(HY41_HAS_IBVERBS OFF)
  message(STATUS "hy41: libibverbs not found - TP=1 only")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -Wall -Wextra -Wno-unused-parameter")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter -Xptxas=-v")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

set(HY41_CORE_SRCS
  src/comm/hy41_comm.cpp
  src/comm/hy41_comm_kernels.cu
  src/engram/hy41_engram.cpp
  src/weights/hy41_weights.cpp
  src/kernels/hy41_core_ops.cu
  src/kernels/hy41_bf16_gemm.cu
  src/kernels/hy41_mxfp8.cu
  src/kernels/hy41_nvfp4_moe.cu
  src/kernels/hy41_janght_moe.cu
  src/kernels/hy41_mla_index.cu
  src/model/hy41_dfly2.cu
  src/model/hy41_engine.cu
  src/server/hy41_tokenizer.cpp
)

add_library(hy41 STATIC ${HY41_CORE_SRCS})
set_target_properties(hy41 PROPERTIES
  CUDA_ARCHITECTURES "${HY41_CUDA_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(hy41 PUBLIC HY41_WITH_CUDA=1)
target_link_libraries(hy41 PUBLIC
  CUDA::cudart
  CUDA::cuda_driver
  CUDA::cublasLt
  CUDA::cublas
  Threads::Threads
)
if(HY41_HAS_IBVERBS)
  target_compile_definitions(hy41 PUBLIC HY41_HAS_IBVERBS=1)
  target_link_libraries(hy41 PUBLIC ${IBVERBS_LIB})
endif()

# Single-pass multi-threaded safetensors -> rank{0..TP-1}.hy41 + engram_L{1,11,21,31}.bin packer
add_executable(hy41_pack src/packer/hy41_pack.cpp)
target_link_libraries(hy41_pack PRIVATE Threads::Threads)

# Headless distributed worker for Ranks 1..TP-1 on 2x / 4x DGX Spark
add_executable(hy41_worker src/hy41_worker.cpp)
target_link_libraries(hy41_worker PRIVATE hy41 CUDA::cudart Threads::Threads)

# Comprehensive parity, NIAH, AR, DFly2.1, and prefill benchmark harness
add_executable(hy41_bench src/hy41_bench.cpp)
target_link_libraries(hy41_bench PRIVATE hy41 CUDA::cudart Threads::Threads)

# Word probabilities of a pack on fixed text, and the comparison of two packs
add_executable(hy41_logprobs src/hy41_logprobs.cpp)
target_link_libraries(hy41_logprobs PRIVATE hy41 CUDA::cudart Threads::Threads)

# Zero-dependency OpenAI + Anthropic HTTP/1.1 + SSE server
add_executable(hy41_serve src/server/hy41_server.cpp)
target_link_libraries(hy41_serve PRIVATE hy41 CUDA::cudart Threads::Threads)

# JANGHT expert kernels against a CPU FP64 oracle, plus per-layer timing next to NVFP4 (needs a GPU, no model)
add_executable(test_janght_moe tests/test_janght_moe.cu)
set_target_properties(test_janght_moe PROPERTIES CUDA_ARCHITECTURES "${HY41_CUDA_ARCH}")
target_link_libraries(test_janght_moe PRIVATE hy41 CUDA::cudart Threads::Threads)

add_executable(test_logprobs tests/test_logprobs.cpp)
