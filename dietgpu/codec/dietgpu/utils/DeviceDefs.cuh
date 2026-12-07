/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "dietgpu/utils/CudaCompat.h"

namespace dietgpu {

// Width of the *logical* warp the codec algorithms are written for: every
// warp-level step processes kWarpSize symbols, one per lane, and the encoded
// format stores kWarpSize interleaved ANS states per block (ANSWarpState).
//
// On CUDA the hardware warp is 32 lanes, so this is 32 and everything is
// native. On AMD a wavefront is 64 lanes and the shuffle/ballot hardware
// operates on the whole wave; running a 32-lane logical warp there means every
// wave carries two independent logical warps whose LDS traffic interleaves
// (measured: ~47-49% LDS bank conflicts in the ANS encode kernel). Running a
// 64-lane logical warp uses the wave natively and halves the number of
// warp-level steps per byte.
//
// This is a *format* constant on AMD: ANSWarpState holds kWarpSize states, so
// archives written with kWarpSize=32 are not readable by a build with 64
// (and vice versa).
#if defined(DIETGPU_HIP)
// Width for the A/B experiment (64 = native wavefront): see the ledger,
// candidate d4 (see ledger §10). Flip to 32 to reproduce the previous logical-warp mapping.
constexpr int kWarpSize = 64;
// Ballot mask type: one bit per lane of the logical warp, so it must always be
// at least as wide as kWarpSize.
using WarpMaskT = unsigned long long;
#else
constexpr int kWarpSize = 32;
using WarpMaskT = unsigned;
#endif

} // namespace dietgpu
