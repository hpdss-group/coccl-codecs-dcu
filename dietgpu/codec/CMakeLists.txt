# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the MIT-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(dietgpu VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

# Standalone mode drops every optional dependency (PyTorch, glog, googletest)
# and builds just the codec libraries plus a self-contained benchmark. This is
# the mode used to bring the codec up on a new backend.
# This tree carries no third_party/ and no PyTorch dependency: it is built as a
# plain codec library (e.g. to be loaded as a COCCL/RCCL compressor plugin).
# The upstream full build, which adds the PyTorch extension, is opt-in.
option(DIETGPU_STANDALONE "Build only codec + bench; no torch/glog/gtest" ON)
option(DIETGPU_BUILD_BENCH "Build the codec benchmark" ON)

# Default build type.
if(NOT CMAKE_BUILD_TYPE)
  message(STATUS "Setting build type to 'RelWithDebInfo' as none was specified.")
  set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING
    "Choose the type of build, options are: Debug Release RelWithDebInfo MinSizeRel."
    FORCE
  )
endif()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# GPU backend selection
#
# hipcc present  -> HIP (AMD). The .cu sources are compiled as HIP: the only
#                   CUDA-isms left in the tree are names, mapped in
#                   dietgpu/utils/CudaCompat.h, plus the warp/PTX layer in
#                   dietgpu/utils/PtxUtils.cuh which is written portably.
# otherwise      -> CUDA, as upstream.
# ---------------------------------------------------------------------------
find_program(HIPCC_EXECUTABLE NAMES hipcc)

if(HIPCC_EXECUTABLE)
  set(DIETGPU_BACKEND "HIP")

  # CMake refuses to drive the hipcc wrapper; it wants the clang that hipcc
  # wraps, plus --rocm-path. Derive both from where hipcc lives.
  get_filename_component(_dietgpu_rocm_root "${HIPCC_EXECUTABLE}" DIRECTORY)
  get_filename_component(_dietgpu_rocm_root "${_dietgpu_rocm_root}/.." ABSOLUTE)
  find_program(DIETGPU_HIP_CLANG
    NAMES clang++ clang
    PATHS "${_dietgpu_rocm_root}/llvm/bin"
    NO_DEFAULT_PATH)
  if(DIETGPU_HIP_CLANG)
    set(CMAKE_HIP_COMPILER "${DIETGPU_HIP_CLANG}" CACHE FILEPATH "")
  endif()
  if(NOT DEFINED CMAKE_HIP_FLAGS)
    set(CMAKE_HIP_FLAGS "--rocm-path=${_dietgpu_rocm_root}" CACHE STRING "")
  endif()
  # This DTK clang emits a spurious "void function is missing a return
  # statement" for *every* __host__ __device__ void function (the upstream code
  # is full of them: ~700 hits, all false positives). Unsuppressed, they bury
  # every real warning in the build log.
  if(NOT CMAKE_HIP_FLAGS MATCHES "Wno-return-type")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wno-return-type"
      CACHE STRING "" FORCE)
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    # BW150 / K100-AI. Override with -DCMAKE_HIP_ARCHITECTURES=gfxXXX
    set(CMAKE_HIP_ARCHITECTURES "gfx936" CACHE STRING "HIP offload arch")
  endif()
  if(NOT DEFINED CMAKE_HIP_STANDARD)
    set(CMAKE_HIP_STANDARD 14)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
  endif()
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  set(DIETGPU_GPU_SOURCE_EXT "cu")
  message(STATUS "dietgpu: backend=HIP  compiler=${HIPCC_EXECUTABLE}")
  message(STATUS "dietgpu: arch=${CMAKE_HIP_ARCHITECTURES}")
else()
  set(DIETGPU_BACKEND "CUDA")
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 14)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  endif()
  find_package(CUDA REQUIRED)
  if(${CMAKE_VERSION} VERSION_LESS_EQUAL "3.13.4")
    cuda_select_nvcc_arch_flags(ARCH_FLAGS "Auto")
    string(REPLACE "-gencode;" "--generate-code=" ARCH_FLAGS "${ARCH_FLAGS}")
    string(APPEND CMAKE_CUDA_FLAGS "${ARCH_FLAGS}")
  else()
    include(FindCUDA/select_compute_arch)
    CUDA_DETECT_INSTALLED_GPUS(INSTALLED_GPU_CCS_1)
    string(STRIP "${INSTALLED_GPU_CCS_1}" INSTALLED_GPU_CCS_2)
    string(REPLACE " " ";" INSTALLED_GPU_CCS_3 "${INSTALLED_GPU_CCS_2}")
    string(REPLACE "." "" CUDA_ARCH_LIST "${INSTALLED_GPU_CCS_3}")
    set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})
  endif()
  message(STATUS "dietgpu: backend=CUDA")
endif()

# Marks the given .cu files as GPU-language sources (a no-op on CUDA, where the
# extension already decides).
macro(dietgpu_gpu_sources)
  if(DIETGPU_BACKEND STREQUAL "HIP")
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE HIP)
  endif()
endmacro()

# The GPU runtime target: hip::host carries the include dirs + libamdhip64;
# on CUDA the runtime comes in through CUDA::cudart or ${CUDA_LIBRARIES}.
if(DIETGPU_BACKEND STREQUAL "HIP")
  set(DIETGPU_GPU_RUNTIME hip::host)
else()
  set(DIETGPU_GPU_RUNTIME ${CUDA_LIBRARIES})
endif()

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
set(DIETGPU_HAVE_GLOG OFF)
if(NOT DIETGPU_STANDALONE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/glog)
  add_subdirectory(third_party/glog)
  set(DIETGPU_HAVE_GLOG ON)
endif()

set(DIETGPU_HAVE_GTEST OFF)
if(NOT DIETGPU_STANDALONE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/googletest)
  add_subdirectory(third_party/googletest)
  set(DIETGPU_HAVE_GTEST ON)
  enable_testing()
  include(GoogleTest)
endif()

if(DIETGPU_HAVE_GLOG)
  add_compile_definitions(DIETGPU_USE_GLOG=1)
endif()

message(STATUS "dietgpu: glog=${DIETGPU_HAVE_GLOG}  gtest=${DIETGPU_HAVE_GTEST}  standalone=${DIETGPU_STANDALONE}")

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_subdirectory(dietgpu/utils)
add_subdirectory(dietgpu/ans)
add_subdirectory(dietgpu/float)
# Torch-free, NCCL-free C ABI for non-PyTorch consumers (e.g. a collective
# compression plugin). Must come after float/, it links gpu_float_compress.
add_subdirectory(dietgpu/interface)

if(DIETGPU_BUILD_BENCH)
  add_subdirectory(bench)
endif()

# The PyTorch extension is optional and only built when torch is available.
if(NOT DIETGPU_STANDALONE)
  add_subdirectory(dietgpu)
endif()
