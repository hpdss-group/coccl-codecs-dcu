/**
 * Masked-decode test: one ANS batch that mixes compressed and raw frames.
 *
 * This mirrors what the COCCL dietgpu plugin does when a frame refuses to
 * compress: that frame is transmitted verbatim (encoding = Raw), so it must be
 * skipped by the ANS decode kernels instead of being interpreted as an ANS
 * stream. Encoded frames in the same batch must still decode correctly.
 *
 * Path exercised: ansEncodeBatchStride -> [host picks per-frame raw/encoded]
 * -> ansDecodeBatchStrideMasked -> memcmp.
 *
 * Exits non-zero on any mismatch or if the batch does not actually contain
 * both kinds of frame (which would make the test vacuous).
 */

#include "dietgpu/ans/GpuANSCodec.h"
#include "dietgpu/utils/CudaCompat.h"
#include "dietgpu/utils/StackDeviceMemory.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define TEST_CHECK(cond)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(                                                        \
          stderr, "masked_decode: check failed: %s (%s:%d)\n", #cond,      \
          __FILE__, __LINE__);                                             \
      std::exit(1);                                                        \
    }                                                                      \
  } while (false)

int main() {
  constexpr uint32_t kFrames = 8;
  constexpr uint32_t kFrameBytes = 1u << 20; // 1 MiB per frame
  constexpr int kProbBits = dietgpu::kANSDefaultProbBits;

  int device = 0;
  CUDA_VERIFY(cudaSetDevice(device));
  cudaStream_t stream = nullptr;

  // Half the frames are highly compressible, half are random. The random ones
  // are the ones the encoder is expected to report as larger than the input.
  const size_t inBytes = (size_t)kFrames * kFrameBytes;
  std::vector<uint8_t> host(inBytes);
  std::mt19937 rng(0xC0CC1);
  for (uint32_t f = 0; f < kFrames; ++f) {
    uint8_t* p = host.data() + (size_t)f * kFrameBytes;
    if (f % 2 == 0) {
      // Long runs over a 4-symbol alphabet: ANS does very well here.
      for (uint32_t i = 0; i < kFrameBytes; ++i) {
        p[i] = (uint8_t)((i / 4096) & 3);
      }
    } else {
      for (uint32_t i = 0; i < kFrameBytes; ++i) {
        p[i] = (uint8_t)(rng() & 0xff);
      }
    }
  }

  void* devIn = nullptr;
  void* devOut = nullptr;
  void* devActive = nullptr;
  void* devCandidate = nullptr;
  uint32_t* devSizes = nullptr;
  CUDA_VERIFY(cudaMalloc(&devIn, inBytes));
  CUDA_VERIFY(cudaMalloc(&devOut, inBytes));
  CUDA_VERIFY(cudaMalloc(&devActive, kFrames));
  CUDA_VERIFY(cudaMalloc(&devSizes, kFrames * sizeof(uint32_t)));

  uint32_t candidateStride = dietgpu::getMaxCompressedSize(kFrameBytes);
  candidateStride = (candidateStride + 255u) / 256u * 256u;
  CUDA_VERIFY(cudaMalloc(&devCandidate, (size_t)candidateStride * kFrames));

  CUDA_VERIFY(cudaMemcpyAsync(
      devIn, host.data(), inBytes, cudaMemcpyHostToDevice, stream));

  // 256 MiB of scratch is plenty for 8 frames of 1 MiB.
  dietgpu::StackDeviceMemory stack(device, 256ull << 20);

  dietgpu::ansEncodeBatchStride(
      stack,
      dietgpu::ANSCodecConfig(kProbBits, false),
      kFrames,
      devIn,
      kFrameBytes,
      kFrameBytes,
      nullptr,
      devCandidate,
      candidateStride,
      devSizes,
      stream);
  CUDA_VERIFY(cudaStreamSynchronize(stream));

  std::vector<uint32_t> sizes(kFrames);
  CUDA_VERIFY(cudaMemcpy(
      sizes.data(),
      devSizes,
      kFrames * sizeof(uint32_t),
      cudaMemcpyDeviceToHost));

  // Per-frame decision, same rule the plugin uses: keep the compressed form
  // only if it is strictly smaller than the frame.
  std::vector<uint8_t> activeHost(kFrames);
  uint32_t encodedCount = 0;
  for (uint32_t f = 0; f < kFrames; ++f) {
    const bool encoded = sizes[f] > 0 && sizes[f] < kFrameBytes;
    activeHost[f] = encoded ? 1 : 0;
    encodedCount += encoded ? 1 : 0;
    std::printf(
        "frame %u: %-7s %8u / %8u bytes\n",
        f,
        encoded ? "encoded" : "raw",
        sizes[f],
        kFrameBytes);
  }

  const uint32_t rawCount = kFrames - encodedCount;
  TEST_CHECK(encodedCount > 0 && rawCount > 0);

  // Raw frames must already be in the output before decode: the kernel will
  // not touch them. Copying the whole input is the easiest way to guarantee
  // that, and it also proves encoded frames get overwritten correctly.
  CUDA_VERIFY(cudaMemcpyAsync(
      devOut, devIn, inBytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_VERIFY(cudaMemcpyAsync(
      devActive,
      activeHost.data(),
      kFrames,
      cudaMemcpyHostToDevice,
      stream));

  const dietgpu::ANSDecodeStatus status = dietgpu::ansDecodeBatchStrideMasked(
      stack,
      dietgpu::ANSCodecConfig(kProbBits, false),
      kFrames,
      devCandidate,
      candidateStride,
      static_cast<const uint8_t*>(devActive),
      devOut,
      kFrameBytes,
      kFrameBytes,
      nullptr,
      nullptr,
      stream);
  CUDA_VERIFY(cudaStreamSynchronize(stream));
  TEST_CHECK(status.error == dietgpu::ANSDecodeError::None);

  std::vector<uint8_t> result(inBytes);
  CUDA_VERIFY(
      cudaMemcpy(result.data(), devOut, inBytes, cudaMemcpyDeviceToHost));

  for (uint32_t f = 0; f < kFrames; ++f) {
    const uint8_t* a = result.data() + (size_t)f * kFrameBytes;
    const uint8_t* b = host.data() + (size_t)f * kFrameBytes;
    if (std::memcmp(a, b, kFrameBytes) != 0) {
      size_t off = 0;
      while (off < kFrameBytes && a[off] == b[off]) {
        ++off;
      }
      std::fprintf(
          stderr,
          "masked_decode: frame %u (%s) differs at byte %zu\n",
          f,
          activeHost[f] ? "encoded" : "raw",
          off);
      return 1;
    }
  }

  std::printf(
      "PASS: %u encoded + %u raw frames decoded correctly in one batch\n",
      encodedCount,
      rawCount);

  return 0;
}
