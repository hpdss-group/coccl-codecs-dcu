/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Self-contained benchmark + round-trip check for the dietgpu codec ABI.
//
// No gtest, no torch, no glog: `dietgpu_bench` builds and runs on any machine
// where the library builds, which is what makes it useful when bringing the
// codec up on a new backend.
//
//   ./dietgpu_bench                 # default sweep
//   ./dietgpu_bench --elems 4194304 --chunks 8 --dtype f16
//   ./dietgpu_bench --csv           # machine-readable
//
// Every configuration is verified (compress -> decompress -> memcmp). A
// mismatch exits non-zero; timing is printed for both directions.

#include "dietgpu/interface/DietGpuCodec.h"

#include "dietgpu/utils/CudaCompat.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define BENCH_CHECK(cond)                                                  \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "bench: check failed: %s (%s:%d)\n", #cond,     \
                   __FILE__, __LINE__);                                    \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

#define CUDA_CHECK(expr)                                                   \
  do {                                                                     \
    auto err__ = (expr);                                                   \
    if (err__ != cudaSuccess) {                                            \
      std::fprintf(stderr, "bench: %s failed: %s (%s:%d)\n", #expr,        \
                   cudaGetErrorString(err__), __FILE__, __LINE__);         \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

namespace {

// ---------------------------------------------------------------------------
// Deterministic data patterns. We work on raw bit patterns so the benchmark
// does not need <cuda_fp16.h>/half types: a plausible float payload is a
// narrow window of bit patterns around 1.0.
// ---------------------------------------------------------------------------

uint32_t splitmix32(uint64_t& s) {
  s += 0x9E3779B97F4A7C15ull;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return (uint32_t)(z ^ (z >> 31));
}

enum class Pattern {
  // Values within +-2^-8 of 1.0: what an entropy coder sees in activations
  // after normalization. Compresses well.
  kNarrow,
  // Uniform across the whole mantissa/exponent: incompressible; exercises the
  // expansion path.
  kUniform,
};

// Fills `data` (numElems * elemBytes) with the given pattern.
void fillPattern(
    std::vector<uint8_t>& data,
    dietgpu_dtype dtype,
    Pattern pattern,
    uint64_t seed) {
  uint64_t s = seed;
  const size_t ew = dietgpu_element_bytes(dtype);
  const size_t n = data.size() / ew;

  if (dtype == DIETGPU_DTYPE_F32) {
    auto* p = reinterpret_cast<uint32_t*>(data.data());
    for (size_t i = 0; i < n; ++i) {
      uint32_t r = splitmix32(s);
      if (pattern == Pattern::kNarrow) {
        // 1.0f is 0x3F800000. Restrict the low 15 mantissa bits: ~2^-8 relative
        // resolution, which is roughly fp16-grade noise.
        p[i] = 0x3F800000u | (r & 0x00007FFFu) | ((r >> 15 & 0x1u) << 30);
      } else {
        p[i] = r;
      }
    }
  } else {
    // f16 / bf16 are both "16-bit float"; only the field layout differs.
    auto* p = reinterpret_cast<uint16_t*>(data.data());
    const uint16_t base =
        (dtype == DIETGPU_DTYPE_F16) ? 0x3C00u : 0x3F80u; // 1.0 in f16 / bf16
    for (size_t i = 0; i < n; ++i) {
      uint32_t r = splitmix32(s);
      if (pattern == Pattern::kNarrow) {
        p[i] = (uint16_t)(base | (r & 0xFFu));
      } else {
        p[i] = (uint16_t)r;
      }
    }
  }
}

float timeMs(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

} // namespace

int main(int argc, char** argv) {
  std::vector<uint64_t> elemSizes;
  int numChunks = 8;
  dietgpu_dtype dtype = DIETGPU_DTYPE_F16;
  bool csv = false;
  bool quick = false;
  // -1 = both
  int wantPattern = -1;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "bench: %s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--elems") {
      elemSizes.push_back(std::strtoull(next(), nullptr, 0));
    } else if (a == "--chunks") {
      numChunks = std::atoi(next());
    } else if (a == "--dtype") {
      std::string d = next();
      if (d == "f16" || d == "fp16") {
        dtype = DIETGPU_DTYPE_F16;
      } else if (d == "bf16") {
        dtype = DIETGPU_DTYPE_BF16;
      } else if (d == "f32" || d == "fp32") {
        dtype = DIETGPU_DTYPE_F32;
      } else {
        std::fprintf(stderr, "bench: unknown dtype %s\n", d.c_str());
        return 2;
      }
    } else if (a == "--csv") {
      csv = true;
    } else if (a == "--quick") {
      quick = true;
    } else if (a == "--pattern") {
      std::string p = next();
      if (p == "narrow") {
        wantPattern = 0;
      } else if (p == "uniform") {
        wantPattern = 1;
      } else {
        std::fprintf(stderr, "bench: unknown pattern %s\n", p.c_str());
        return 2;
      }
    } else {
      std::fprintf(stderr, "bench: unknown arg %s\n", a.c_str());
      return 2;
    }
  }

  if (elemSizes.empty()) {
    // Per-chunk element counts. With 8 chunks this covers 4 MiB .. 512 MiB of
    // f16 input, i.e. the range where a compression plugin actually engages.
    elemSizes = quick ? std::vector<uint64_t>{1u << 20, 1u << 22}
                      : std::vector<uint64_t>{
                            1u << 18, 1u << 20, 1u << 22, 1u << 23};
  }

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  if (!csv) {
    std::printf(
        "device: %s  (compute %d.%d, %d SMs, warpSize %d)\n",
        prop.name,
        prop.major,
        prop.minor,
        prop.multiProcessorCount,
        prop.warpSize);
  }

  dietgpu_config cfg;
  dietgpu_config_init(&cfg, dtype);

  // Size the scratch workspace for the largest configuration we will run, so
  // the codec never falls back to cudaMalloc mid-run. The encoder needs room
  // for one uncoalesced copy of every block it is about to coalesce, which is
  // ~1.25x the input; keep some headroom on top.
  size_t maxInBytes = 0;
  for (uint64_t e : elemSizes) {
    maxInBytes = std::max(
        maxInBytes, (size_t)e * dietgpu_element_bytes(dtype) * numChunks);
  }
  const size_t wsBytes = maxInBytes + maxInBytes / 2 + (size_t)(64u << 20);

  dietgpu_workspace* ws = dietgpu_workspace_create(device, wsBytes);
  BENCH_CHECK(ws != nullptr);

  cudaStream_t stream = nullptr;
  cudaEvent_t evA, evB;
  CUDA_CHECK(cudaEventCreate(&evA));
  CUDA_CHECK(cudaEventCreate(&evB));

  if (!csv) {
    std::printf(
        "%9s %8s %12s %10s %10s %9s %9s %9s\n",
        "elems/ch",
        "chunks",
        "input MiB",
        "comp MiB",
        "ratio",
        "comp ms",
        "dec ms",
        "GB/s");
  }

  for (uint64_t elemsPerChunk : elemSizes) {
    for (int pi = 0; pi < 2; ++pi) {
      if (wantPattern >= 0 && wantPattern != pi) {
        continue;
      }
      Pattern pattern = (pi == 0) ? Pattern::kNarrow : Pattern::kUniform;
      const size_t elemBytes = dietgpu_element_bytes(dtype);
      const size_t inBytes = (size_t)elemsPerChunk * elemBytes * numChunks;

      // Worst-case slot for one archive. This is the padding-free layout: each
      // row is placed at a 16-byte-aligned offset past the previous one, so a
      // larger stride would only add empty space.
      size_t slot = dietgpu_max_compressed_bytes(dtype, elemsPerChunk);
      BENCH_CHECK(slot > 0);
      slot = dietgpu_round_up_stride(slot);

      std::vector<uint8_t> hostIn(inBytes);
      fillPattern(hostIn, dtype, pattern, 0x1234567ull + elemsPerChunk);

      uint8_t* devIn = nullptr;
      uint8_t* devOut = nullptr;
      uint8_t* devDec = nullptr;
      CUDA_CHECK(cudaMalloc(&devIn, inBytes));
      CUDA_CHECK(cudaMalloc(&devOut, slot * numChunks));
      CUDA_CHECK(cudaMalloc(&devDec, inBytes));
      CUDA_CHECK(cudaMemcpy(devIn, hostIn.data(), inBytes, cudaMemcpyHostToDevice));

      std::vector<uint64_t> chunkElems(numChunks, elemsPerChunk);
      std::vector<void*> ptrs(numChunks);
      for (int i = 0; i < numChunks; ++i) {
        ptrs[i] = devOut + (size_t)i * slot;
      }
      std::vector<uint64_t> sizes(numChunks, 0);

      CUDA_CHECK(cudaMemsetAsync(devDec, 0, inBytes, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // --- compress
      CUDA_CHECK(cudaEventRecord(evA, stream));
      int rc = dietgpu_compress_v(
          ws,
          &cfg,
          devIn,
          chunkElems.data(),
          ptrs.data(),
          nullptr,
          0,
          sizes.data(),
          nullptr,
          numChunks,
          stream);
      CUDA_CHECK(cudaEventRecord(evB, stream));
      {
        auto e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
          std::fprintf(stderr, "bench: compress sync failed: %s\n", cudaGetErrorString(e));
          return 1;
        }
      }
      BENCH_CHECK(rc == DIETGPU_OK);
      const float compMs = timeMs(evA, evB);

      uint64_t compBytes = 0;
      for (auto s : sizes) {
        compBytes += s;
        BENCH_CHECK(s > 0 && s <= slot);
      }

      // --- decompress
      CUDA_CHECK(cudaEventRecord(evA, stream));
      std::vector<const void*> rowPtrs(ptrs.begin(), ptrs.end());
      rc = dietgpu_decompress_v(
          ws, &cfg, rowPtrs.data(), devDec, chunkElems.data(), numChunks, stream);
      CUDA_CHECK(cudaEventRecord(evB, stream));
      {
        auto e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
          std::fprintf(stderr, "bench: decompress sync failed: %s\n", cudaGetErrorString(e));
          return 1;
        }
      }
      BENCH_CHECK(rc == DIETGPU_OK);
      const float decMs = timeMs(evA, evB);

      // --- verify
      std::vector<uint8_t> hostDec(inBytes);
      CUDA_CHECK(cudaMemcpy(
          hostDec.data(), devDec, inBytes, cudaMemcpyDeviceToHost));
      const bool ok = std::memcmp(hostIn.data(), hostDec.data(), inBytes) == 0;
      if (!ok) {
        std::fprintf(
            stderr,
            "bench: ROUND TRIP MISMATCH  elems=%" PRIu64 " chunks=%d dtype=%d "
            "pattern=%d\n",
            elemsPerChunk,
            numChunks,
            (int)dtype,
            (int)pattern);
      }

      const double ratio = compBytes ? (double)inBytes / (double)compBytes : 0.0;
      const double gbs =
          (decMs > 0) ? (double)inBytes / (decMs * 1e6) : 0.0;

      if (csv) {
        std::printf(
            "csv,%d,%d,%" PRIu64 ",%d,%zu,%" PRIu64 ",%.4f,%.4f,%.4f,%.2f,%d\n",
            (int)dtype,
            (int)pattern,
            elemsPerChunk,
            numChunks,
            inBytes,
            compBytes,
            ratio,
            compMs,
            decMs,
            gbs,
            (int)ok);
      } else {
        std::printf(
            "%9" PRIu64 " %8d %12.2f %10.2f %10.3f %9.3f %9.3f %9.1f %s\n",
            elemsPerChunk,
            numChunks,
            inBytes / 1048576.0,
            compBytes / 1048576.0,
            ratio,
            compMs,
            decMs,
            gbs,
            ok ? "" : "<-- MISMATCH");
      }

      CUDA_CHECK(cudaFree(devIn));
      CUDA_CHECK(cudaFree(devOut));
      CUDA_CHECK(cudaFree(devDec));

      if (!ok) {
        return 1;
      }
    }
  }

  CUDA_CHECK(cudaEventDestroy(evA));
  CUDA_CHECK(cudaEventDestroy(evB));
  dietgpu_workspace_destroy(ws);
  return 0;
}
