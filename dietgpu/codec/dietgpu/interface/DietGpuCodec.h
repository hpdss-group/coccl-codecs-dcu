/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// DietGPU codec host API.
//
// This is a thin, dependency-free (no PyTorch, no NCCL, no C++ exceptions)
// C ABI on top of floatCompress / floatDecompress. It exists because the
// consumers of this library are not all PyTorch programs: in particular, a
// collective-communication compression plugin needs to
//
//   * compress a *batch of chunks* and learn each chunk's compressed size,
//   * decide where each chunk's archive lands (its own pointer, or a slot in a
//     fixed-stride matrix whose stride is negotiated at runtime),
//   * decompress rows whose *capacity* is larger than the archive (the receiver
//     of a fixed-stride transport sees padding after every archive).
//
// All of those are already expressible with floatCompress /
// floatCompressSplitSize / floatDecompressSplitSize; this layer only pins the
// semantics down, keeps the caller away from StackDeviceMemory, and makes the
// "row is longer than the archive" case an explicit, tested contract.
//
// Two invariants the caller must respect:
//
//  1. Chunk sizes are in *elements* (float words), not bytes: 2 bytes for
//     kFloat16/kBFloat16 and 4 bytes for kFloat32.
//  2. When chunks are packed with a fixed stride, the stride must be a multiple
//     of DIETGPU_ROW_ALIGNMENT (16) and the base pointer 16-byte aligned.
//     Everything inside an archive is 16-byte aligned/capacity-rounded, so a
//     16-byte stride keeps the vectorized fast paths; a misaligned stride still
//     decodes correctly but falls back to scalar loads, and every row after the
//     first is misaligned.
//
// See docs/plugin-integration.md for how this maps onto the RCCL/COCCL
// ncclCompressor_t ABI and for the two supported integration plans.

#pragma once

#include "dietgpu/utils/CudaCompat.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Alignment required for both the row stride of a packed batch and the base
// pointer of every archive row.
#define DIETGPU_ROW_ALIGNMENT 16

// Default temporary workspace size used by dietgpu_workspace_create when the
// caller passes 0.
#define DIETGPU_DEFAULT_WORKSPACE_BYTES (64 * 1024 * 1024)

typedef enum {
  DIETGPU_OK = 0,
  // NULL pointer, non-positive chunk count, zero-sized chunk, element count
  // that does not fit in uint32_t, ...
  DIETGPU_ERR_INVALID_ARG = -1,
  // A CUDA call failed; the failing call has been reported to stderr.
  DIETGPU_ERR_CUDA = -2,
  // A chunk compressed to more than the fixed stride it was given. The caller
  // must renegotiate a larger stride (or fall back to uncompressed).
  DIETGPU_ERR_STRIDE_TOO_SMALL = -3,
  // The archive header was invalid or a checksum did not match.
  DIETGPU_ERR_DECOMPRESS = -4,
  // Unsupported float type / prob bits.
  DIETGPU_ERR_UNSUPPORTED = -5,
} dietgpu_status;

typedef enum {
  DIETGPU_DTYPE_UNDEFINED = 0,
  DIETGPU_DTYPE_F16 = 1,
  DIETGPU_DTYPE_BF16 = 2,
  DIETGPU_DTYPE_F32 = 3,
} dietgpu_dtype;

typedef struct {
  // Which floating point format is being compressed. Must match the data.
  dietgpu_dtype dtype;

  // ANS probability quantization bits: 9, 10 or 11. 10 is the default and the
  // best general-purpose choice. Higher = better ratio, slower.
  int32_t prob_bits;

  // If non-zero, a checksum of the uncompressed data is stored in each archive
  // and verified on decompression. This costs an extra kernel + a host sync
  // inside the decompressor, so it is off by default.
  int32_t use_checksum;

  // Optional hint: 1 if every chunk start (input on compress, output on
  // decompress) is 16-byte aligned. The compressor recomputes this when it can
  // (it knows all the offsets); 0 is always safe.
  int32_t is16b_aligned;

  int32_t reserved[4];
} dietgpu_config;

typedef struct dietgpu_workspace dietgpu_workspace;

//
// Configuration
//

// Fills `config` with defaults for `dtype`. Environment overrides
// (DIETGPU_PROB_BITS, DIETGPU_CHECKSUM) are applied last and win.
void dietgpu_config_init(dietgpu_config* config, dietgpu_dtype dtype);

// Parses a "key: value" / "key=value" text blob (one key per line, or
// separated by ',' or ';'). Unknown keys are ignored (they may belong to
// another compressor sharing the same config file). Recognized keys:
//
//   prob_bits / probBits / dietgpu_prob_bits     9|10|11
//   checksum / use_checksum / dietgpu_checksum   0|1
//   dtype / float_type                           f16|bf16|fp16|bfloat16|f32|fp32
//
// Returns DIETGPU_OK, or DIETGPU_ERR_INVALID_ARG if a recognized key has an
// unparsable value. Environment overrides are applied after the text.
int dietgpu_config_set_text(dietgpu_config* config, const char* text);

// Same as dietgpu_config_set_text, reading the file at `path` (typically the
// YAML file handed to the plugin's parseConfig callback). Returns
// DIETGPU_ERR_INVALID_ARG if the file cannot be read.
int dietgpu_config_set_file(dietgpu_config* config, const char* path);

//
// Sizing helpers
//

// Bytes per element (2 for F16/BF16, 4 for F32). Returns 0 for an invalid type.
size_t dietgpu_element_bytes(dietgpu_dtype dtype);

// Worst-case archive size in bytes for `num_elems` elements. This is an upper
// bound: incompressible data expands, so this is strictly larger than
// num_elems * element_bytes().
// Returns 0 if the size does not fit the codec's uint32_t limits.
size_t dietgpu_max_compressed_bytes(dietgpu_dtype dtype, size_t num_elems);

// Rounds a byte count up to the row alignment required for a packed batch.
// Use this on a negotiated stride: free-function form of
// ((bytes + 15) & ~15).
size_t dietgpu_round_up_stride(size_t bytes);

//
// Workspace
//

// Creates a temporary-memory arena for one device. `bytes` may be 0 for
// DIETGPU_DEFAULT_WORKSPACE_BYTES. `device` < 0 means "the current device".
// Returns NULL if the device cannot be selected; an allocation failure inside
// the codec aborts the process (CHECK), like the rest of this library. The
// workspace is *not* thread safe; create one per stream/thread. It is safe to
// use from a non-default stream. Allocate it on the device you will run on and
// keep using it from that device.
dietgpu_workspace* dietgpu_workspace_create(int device, size_t bytes);

void dietgpu_workspace_destroy(dietgpu_workspace* ws);

//
// Compress
//

// Compresses `num_chunks` consecutive chunks of the contiguous buffer `in`.
// Chunk i starts at element offset sum(in_chunk_elems[0..i-1]); the word size
// is implied by config->dtype. `in_chunk_elems` is a *host* array.
//
// Output routing:
//   out_chunk_ptrs != NULL : chunk i is written to out_chunk_ptrs[i], which
//                            must be a device pointer with room for
//                            dietgpu_max_compressed_bytes(dtype, n_i). Rows
//                            need not be contiguous or equally spaced -- this
//                            is the "compress to scratch" path.
//   out_chunk_ptrs == NULL : chunk i is written to
//                            (uint8_t*)out_base + i * out_stride. This is the
//                            "compress straight into the negotiated slot" path
//                            and costs no extra copy. out_stride must be a
//                            multiple of DIETGPU_ROW_ALIGNMENT.
//
// Sizes come back one of three ways:
//   out_chunk_bytes     host array, written before return; implies a D2H copy
//                       and a stream synchronize. Pass NULL to avoid the sync.
//   out_chunk_bytes_dev device array (uint32_t), written by the kernels with no
//                       host involvement; suitable for a device-side
//                       all-reduce(max) negotiation.
//   both NULL           allowed only on the pointer path (nothing to check).
//
// On the stride path, if out_chunk_bytes is provided and any chunk overflowed
// its slot, DIETGPU_ERR_STRIDE_TOO_SMALL is returned. With only the device
// array there is no way to notice without a sync, so the caller is responsible
// for checking (e.g. by folding max(out_chunk_bytes_dev) <= stride into the
// negotiation it has to run anyway).
//
// SAFETY: the codec does not bound-check its writes. An archive that does not
// fit its slot is already written when DIETGPU_ERR_STRIDE_TOO_SMALL is
// reported, so with more than one chunk it will have clobbered its neighbour.
// Only use the stride path when `out_stride` is a *proven* upper bound on every
// chunk's archive (e.g. dietgpu_max_compressed_bytes()), or when the inputs are
// known to reproduce sizes you have already measured. To compress into a
// smaller, negotiated stride, use the pointer path into a scratch buffer and
// copy each archive into its slot afterwards; the allocation feeding the codec
// must always have room for the worst case.
int dietgpu_compress_v(
    dietgpu_workspace* ws,
    const dietgpu_config* config,
    const void* in,
    const uint64_t* in_chunk_elems,
    // Exactly one of the next two must be set; see above.
    void* const* out_chunk_ptrs,
    void* out_base,
    size_t out_stride,
    uint64_t* out_chunk_bytes,
    uint32_t* out_chunk_bytes_dev,
    int32_t num_chunks,
    cudaStream_t stream);

//
// Decompress
//

// Decompresses `num_chunks` archives. `in_chunk_ptrs[i]` points at row i of the
// compressed data on device; rows may be packed with any stride (e.g.
// base + i * S) and a row's *capacity* may exceed the archive it holds: the
// decoder reads the archive's own header and never looks past it. Trailing
// padding is never read, so it does not need to be zeroed.
//
// Output is the concatenation of the chunks in `out`, using the exact element
// counts in out_chunk_elems (host array). These must match what was compressed:
// the decoder uses them to place and bound each row.
//
// `config` must agree with the one used to compress: dtype and prob_bits are
// stored in the archive but only checked with device-side asserts, so a
// mismatch is a silent-outside-sync failure. is16b_aligned is ignored here (the
// decompressor derives it from the output pointer and sizes).
//
// Returns DIETGPU_ERR_DECOMPRESS on a checksum mismatch. Everything else about
// this call is asynchronous: without use_checksum, a corrupt archive trips a
// device-side assertion that only becomes visible at the next synchronization,
// and is not reported here. The caller-provided element counts are what place
// and bound each row, so they must be exactly right.
int dietgpu_decompress_v(
    dietgpu_workspace* ws,
    const dietgpu_config* config,
    const void* const* in_chunk_ptrs,
    void* out,
    const uint64_t* out_chunk_elems,
    int32_t num_chunks,
    cudaStream_t stream);

#ifdef __cplusplus
} // extern "C"
#endif
