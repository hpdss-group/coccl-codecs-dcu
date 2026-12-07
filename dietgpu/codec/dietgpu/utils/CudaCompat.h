/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Single place where the codebase touches the GPU runtime API.
//
// On CUDA this is just <cuda.h> + <cuda_runtime.h>.
//
// On HIP/ROCm the DTK deliberately does NOT provide `cuda*` names (the only
// cuda* definitions in the HIP headers live in `nvidia_detail/`, which
// implements HIP on top of CUDA -- the opposite direction). So we map the
// ~40 runtime entry points this library uses onto their hip* equivalents here.
// This is a *name* mapping only: every mapped function has the same signature
// and semantics. Anything with different semantics (warp vote/shuffle, inline
// PTX) is NOT mapped here -- see dietgpu/utils/PtxUtils.cuh.
//
// Keeping the CUDA spelling in the rest of the tree means the source stays
// bit-identical for the NVIDIA build, and it is the same shape as how rccl /
// coccl handle it (hipify-perl rewrites their sources at build time; we do the
// equivalent once, by hand, in one header).

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__) || \
    defined(__HIPCC__)
#define DIETGPU_HIP 1
#endif

#ifdef DIETGPU_HIP

#include <hip/hip_runtime.h>

// Types
#define cudaError_t hipError_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaPointerAttributes hipPointerAttribute_t

// Error values
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorNoDevice hipErrorNoDevice

// Device management
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaGetErrorName hipGetErrorName

// Memory
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaHostAlloc hipHostAlloc
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaPointerGetAttributes hipPointerGetAttributes

// Streams
#define cudaStream_t hipStream_t
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent

// Events
#define cudaEvent_t hipEvent_t
#define cudaEventDefault hipEventDefault
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaEventDestroy hipEventDestroy
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime

// Misc
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor \
  hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop

// CUDA's `__CUDACC_VER_MAJOR__ < 12` guards are true here (the macro is
// undefined), which pulls in this thrust annotation on normal member
// functions. Define it away rather than touching every guarded site.
#ifndef __thrust_exec_check_disable__
#define __thrust_exec_check_disable__
#endif

#else // CUDA

#include <cuda.h>
#include <cuda_runtime.h>

#endif
