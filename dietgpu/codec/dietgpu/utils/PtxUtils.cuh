/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "dietgpu/utils/CudaCompat.h"
#include "dietgpu/utils/DeviceDefs.cuh"

// Bit manipulation and logical-warp primitives.
//
// Upstream dietgpu implemented these with inline PTX (`bfe`, `bfi`, `shf`,
// `%laneid`, `%lanemask_*`) plus CUDA's 32-lane `__ballot_sync` /
// `__shfl_sync`. That does not survive the move to AMD:
//
//   * PTX does not exist on gfx9; the assembler rejects it.
//   * A wavefront is 64 lanes and `__ballot_sync` returns a 64-bit mask. A
//     width-less `__shfl_sync` broadcasts from lane 0 of the *wave*. Both
//     compile fine on HIP and silently give wrong results if the logical warp
//     and the hardware wave disagree.
//
// So on AMD the logical warp *is* the wave: kWarpSize == 64, each wave owns 64
// symbols per step, and the collectives take the whole-wave mask the hardware
// produces. On CUDA kWarpSize == 32 as upstream. All of that is expressed
// through kWarpSize / WarpMaskT below; the codec sources never see the width.
//
// Everything below is therefore expressed portably; the CUDA build keeps the
// same semantics it had before.

namespace dietgpu {

//
// Lane identity / masks. These are over the logical warp, matching PTX
// %lanemask_* (which are kWarpSize bits wide and independent of the active
// mask).
//

__device__ __forceinline__ int getLaneId() {
  return (int)(threadIdx.x & (kWarpSize - 1));
}

__device__ __forceinline__ WarpMaskT getLaneMaskLt() {
  return (WarpMaskT(1) << getLaneId()) - WarpMaskT(1);
}

// All kWarpSize lane bits, regardless of how wide WarpMaskT is.
constexpr WarpMaskT kAllLaneMask = kWarpSize >= (int)(sizeof(WarpMaskT) * 8)
    ? ~WarpMaskT(0)
    : ((WarpMaskT(1) << kWarpSize) - WarpMaskT(1));

__device__ __forceinline__ WarpMaskT getLaneMaskLe() {
  // all-lane-bits >> (width-1-lane), avoids the `1u << width` UB at the top lane.
  return kAllLaneMask >> (kWarpSize - 1 - getLaneId());
}

__device__ __forceinline__ WarpMaskT getLaneMaskGt() {
  return ~getLaneMaskLe();
}

__device__ __forceinline__ WarpMaskT getLaneMaskGe() {
  return ~getLaneMaskLt();
}

// Popcount of a logical-warp mask. HIP's __popc is 32-bit only; the mask is
// 64-bit when the logical warp is a full wavefront.
__device__ __forceinline__ int warpPopc(WarpMaskT mask) {
  // Both branches must compile; the width test folds at compile time.
  return (int)(sizeof(WarpMaskT) == sizeof(unsigned long long)
                   ? __popcll((unsigned long long)mask)
                   : (unsigned long long)__popc((unsigned)mask));
}

//
// Logical warp collectives.
//

// Returns the ballot mask of the logical warp this thread belongs to. When the
// logical warp is the hardware wave (the AMD default here) the hardware mask
// is used as-is; when it is a sub-group of the wave, the matching bits are
// shifted down (the group is `threadIdx.x % waveSize / kWarpSize`).
__device__ __forceinline__ WarpMaskT warpBallot(bool predicate) {
#ifdef DIETGPU_HIP
  auto waveMask = (unsigned long long)__ballot((int)predicate);
  if (kWarpSize == warpSize) {
    return (WarpMaskT)waveMask;
  } else {
    const int group = (int)(threadIdx.x & (warpSize - 1)) / kWarpSize;
    return (WarpMaskT)(waveMask >> (kWarpSize * group));
  }
#else
  return (WarpMaskT)__ballot_sync(0xffffffffu, predicate);
#endif
}

// Broadcast from `srcLane` within the logical warp.
template <typename T>
__device__ __forceinline__ T warpShfl(T value, int srcLane) {
#ifdef DIETGPU_HIP
  return __shfl(value, srcLane, kWarpSize);
#else
  return __shfl_sync(0xffffffffu, value, srcLane, kWarpSize);
#endif
}

// Exchange with lane `laneMask ^ laneId` within the logical warp.
template <typename T>
__device__ __forceinline__ T warpShflXor(T value, int laneMask) {
#ifdef DIETGPU_HIP
  return __shfl_xor(value, laneMask, kWarpSize);
#else
  return __shfl_xor_sync(0xffffffffu, value, laneMask, kWarpSize);
#endif
}

//
// Bitfield extraction / insertion, rotations.
// Semantics match the PTX instructions they replace (pos + len <= width).
//

__device__ __forceinline__ unsigned int
getBitfield(unsigned int val, int pos, int len) {
  const unsigned int mask =
      (len >= 32) ? 0xffffffffu : ((1u << len) - 1u);
  return (val >> pos) & mask;
}

__device__ __forceinline__ unsigned int
getBitfield(uint8_t val, int pos, int len) {
  return getBitfield((unsigned int)val, pos, len);
}

__device__ __forceinline__ unsigned int
getBitfield(uint16_t val, int pos, int len) {
  return getBitfield((unsigned int)val, pos, len);
}

__device__ __forceinline__ uint64_t
getBitfield(uint64_t val, int pos, int len) {
  const uint64_t mask =
      (len >= 64) ? ~(uint64_t)0 : ((((uint64_t)1) << len) - 1);
  return (val >> pos) & mask;
}

// bfi.b32: insert the low `len` bits of `toInsert` into `val` at `pos`.
__device__ __forceinline__ unsigned int setBitfield(
    unsigned int val,
    unsigned int toInsert,
    int pos,
    int len) {
  const unsigned int mask =
      ((len >= 32) ? 0xffffffffu : ((1u << len) - 1u)) << pos;
  return (val & ~mask) | ((toInsert << pos) & mask);
}

__device__ __forceinline__ uint32_t rotateLeft(uint32_t v, uint32_t shift) {
  shift &= 31;
  return shift ? ((v << shift) | (v >> (32 - shift))) : v;
}

__device__ __forceinline__ uint32_t rotateRight(uint32_t v, uint32_t shift) {
  shift &= 31;
  return shift ? ((v >> shift) | (v << (32 - shift))) : v;
}

// shf.r.clamp.b32: shift the 64-bit pair {hi, lo} right by `shift`, keeping
// the low 32 bits. Equivalent to what the PTX instruction computes.
__device__ __forceinline__ uint32_t funnelShiftRight(
    uint32_t lo,
    uint32_t hi,
    uint32_t shift) {
  shift &= 31;
  return shift ? ((lo >> shift) | (hi << (32 - shift))) : lo;
}

//
// Reductions over the 32-lane logical warp.
//

template <typename T>
__device__ inline T warpReduceAllMin(T val) {
#if !defined(DIETGPU_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = kWarpSize / 2; mask > 0; mask >>= 1) {
    val = min(val, warpShflXor(val, mask));
  }
  return val;
#endif
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllMax(T val) {
#if !defined(DIETGPU_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val = max(val, warpShflXor(val, mask));
  }
  return val;
#endif
}

template <typename T, int Width = kWarpSize>
__device__ inline T warpReduceAllSum(T val) {
#if !defined(DIETGPU_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffff, val);
#else
#pragma unroll
  for (int mask = Width / 2; mask > 0; mask >>= 1) {
    val += warpShflXor(val, mask);
  }
  return val;
#endif
}

} // namespace dietgpu
