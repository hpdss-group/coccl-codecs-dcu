/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// CUB (CUDA) / hipCUB (ROCm) selection.
//
// The library only uses the block-level primitives (BlockScan, BlockReduce,
// BlockRadixSort). hipCUB is a source-compatible port of CUB with the same
// names and signatures, so a namespace alias is enough -- this is the one
// CUDA dependency that genuinely ports by renaming.

#pragma once

#include "dietgpu/utils/CudaCompat.h"

#ifdef DIETGPU_HIP

#include <hipcub/hipcub.hpp>
namespace cub = hipcub;

#else

#include <cub/cub.cuh>

#endif
