/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dietgpu/interface/DietGpuCodec.h"
#include "dietgpu/utils/DeviceUtils.h"

namespace {

using Word = uint16_t;

struct DeviceBuffer {
  explicit DeviceBuffer(size_t bytes) {
    auto err = cudaMalloc(&p, bytes);
    EXPECT_EQ(err, cudaSuccess);
  }
  ~DeviceBuffer() {
    if (p) {
      cudaFree(p);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* p = nullptr;
};

// Chunks of bf16 data with a narrow exponent range, so that the entropy coder
// actually has something to do (pure random bits would just take the raw path
// and tell us nothing about the layout).
std::vector<Word> makeChunk(uint32_t elems, uint32_t seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<Word> v(elems);
  for (auto& w : v) {
    float f = dist(gen);
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    w = (Word)(x >> 16);
  }
  return v;
}

class CodecTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ws_ = dietgpu_workspace_create(0, 32 * 1024 * 1024);
    ASSERT_NE(ws_, nullptr);
    dietgpu_config_init(&cfg_, DIETGPU_DTYPE_BF16);
  }

  void TearDown() override {
    dietgpu_workspace_destroy(ws_);
    ws_ = nullptr;
  }

  dietgpu_workspace* ws_ = nullptr;
  dietgpu_config cfg_{};
};

// Per-chunk pointer output, then decompress; bit-exact round-trip.
TEST_F(CodecTest, RoundTripPointerPath) {
  const int numChunks = 4;
  const std::vector<uint32_t> elems = {4096, 8192, 1024, 2048};

  std::vector<Word> host;
  for (int i = 0; i < numChunks; ++i) {
    auto c = makeChunk(elems[i], 1234 + i);
    host.insert(host.end(), c.begin(), c.end());
  }

  DeviceBuffer in(host.size() * sizeof(Word));
  ASSERT_EQ(
      cudaMemcpy(
          in.p, host.data(), host.size() * sizeof(Word), cudaMemcpyHostToDevice),
      cudaSuccess);

  const uint32_t maxElems =
      *std::max_element(elems.begin(), elems.end());
  const size_t maxBytes =
      dietgpu_max_compressed_bytes(DIETGPU_DTYPE_BF16, maxElems);
  ASSERT_GT(maxBytes, 0u);

  DeviceBuffer out((size_t)numChunks * maxBytes);
  std::vector<void*> outPtrs(numChunks);
  for (int i = 0; i < numChunks; ++i) {
    outPtrs[i] = (uint8_t*)out.p + (size_t)i * maxBytes;
  }

  std::vector<uint64_t> sizes(numChunks, 0);
  std::vector<uint64_t> inElems(elems.begin(), elems.end());

  ASSERT_EQ(
      dietgpu_compress_v(
          ws_,
          &cfg_,
          in.p,
          inElems.data(),
          outPtrs.data(),
          nullptr,
          0,
          sizes.data(),
          nullptr,
          numChunks,
          nullptr),
      DIETGPU_OK);

  for (int i = 0; i < numChunks; ++i) {
    EXPECT_GT(sizes[i], 0u);
    EXPECT_LE(sizes[i], (uint64_t)maxBytes);
  }

  // Decompress from the same per-chunk pointers.
  std::vector<const void*> inPtrs(outPtrs.begin(), outPtrs.end());
  DeviceBuffer dec(host.size() * sizeof(Word));
  ASSERT_EQ(
      dietgpu_decompress_v(
          ws_, &cfg_, inPtrs.data(), dec.p, inElems.data(), numChunks, nullptr),
      DIETGPU_OK);

  std::vector<Word> got(host.size());
  ASSERT_EQ(
      cudaMemcpy(
          got.data(), dec.p, got.size() * sizeof(Word), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(host, got);
}

// The plan-B shape: compress into a fixed-stride matrix, then decompress rows
// at base + i * stride while the rows still carry garbage padding.
TEST_F(CodecTest, StridedRoundTripIgnoresPadding) {
  const int numChunks = 6;
  const uint32_t chunkElems = 3000; // not a multiple of 8, exercises the
                                   // unaligned-input path as well
  auto host = makeChunk((uint32_t)numChunks * chunkElems, 77);

  DeviceBuffer in(host.size() * sizeof(Word));
  ASSERT_EQ(
      cudaMemcpy(
          in.p, host.data(), host.size() * sizeof(Word), cudaMemcpyHostToDevice),
      cudaSuccess);

  const size_t maxBytes =
      dietgpu_max_compressed_bytes(DIETGPU_DTYPE_BF16, chunkElems);
  std::vector<uint64_t> elems(numChunks, chunkElems);

  // Pass 1: measure. This is what the adapter does before it knows the stride.
  DeviceBuffer scratch((size_t)numChunks * maxBytes);
  std::vector<void*> scratchPtrs(numChunks);
  for (int i = 0; i < numChunks; ++i) {
    scratchPtrs[i] = (uint8_t*)scratch.p + (size_t)i * maxBytes;
  }
  std::vector<uint64_t> sizes(numChunks, 0);
  ASSERT_EQ(
      dietgpu_compress_v(
          ws_,
          &cfg_,
          in.p,
          elems.data(),
          scratchPtrs.data(),
          nullptr,
          0,
          sizes.data(),
          nullptr,
          numChunks,
          nullptr),
      DIETGPU_OK);

  const uint64_t maxSize = *std::max_element(sizes.begin(), sizes.end());
  const size_t stride = dietgpu_round_up_stride(maxSize + 128); // slack

  // Pass 2: writing straight into the slots is only valid because this pass
  // sees the *same* input as pass 1, so its archives are identical and fit in
  // stride by construction (plus slack). For real data you would copy from
  // scratch instead -- see the safety note in DietGpuCodec.h.
  DeviceBuffer packed((size_t)numChunks * stride);
  ASSERT_EQ(cudaMemset(packed.p, 0xAB, (size_t)numChunks * stride), cudaSuccess);

  std::vector<uint64_t> sizes2(numChunks, 0);
  ASSERT_EQ(
      dietgpu_compress_v(
          ws_,
          &cfg_,
          in.p,
          elems.data(),
          nullptr,
          packed.p,
          stride,
          sizes2.data(),
          nullptr,
          numChunks,
          nullptr),
      DIETGPU_OK);
  EXPECT_EQ(sizes, sizes2);

  // Rows are at base + i * stride and every one of them is followed by 0xAB
  // bytes that were never part of any archive.
  std::vector<const void*> rows(numChunks);
  for (int i = 0; i < numChunks; ++i) {
    rows[i] = (const uint8_t*)packed.p + (size_t)i * stride;
  }

  DeviceBuffer dec(host.size() * sizeof(Word));
  ASSERT_EQ(
      dietgpu_decompress_v(
          ws_, &cfg_, rows.data(), dec.p, elems.data(), numChunks, nullptr),
      DIETGPU_OK);

  std::vector<Word> got(host.size());
  ASSERT_EQ(
      cudaMemcpy(
          got.data(), dec.p, got.size() * sizeof(Word), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(host, got);
}

// If a chunk does not fit its slot, the caller has to be told. Note the
// ordering: the archive is already written when this is detected, so the
// destination must always be large enough for the worst case -- only the
// *stride* is wrong. That is why a single chunk is used here: with more than
// one, an overflowing archive would clobber its neighbour before the check
// ran.
TEST_F(CodecTest, StrideTooSmallIsReported) {
  const int numChunks = 1;
  const uint32_t chunkElems = 4096;
  auto host = makeChunk(chunkElems, 5);

  DeviceBuffer in(host.size() * sizeof(Word));
  ASSERT_EQ(
      cudaMemcpy(
          in.p, host.data(), host.size() * sizeof(Word), cudaMemcpyHostToDevice),
      cudaSuccess);

  const size_t maxBytes =
      dietgpu_max_compressed_bytes(DIETGPU_DTYPE_BF16, chunkElems);
  DeviceBuffer dst(maxBytes); // big enough for the archive, but...

  const size_t stride = DIETGPU_ROW_ALIGNMENT * 4; // ...this is not
  std::vector<uint64_t> elems(numChunks, chunkElems);
  std::vector<uint64_t> sizes(numChunks, 0);

  EXPECT_EQ(
      dietgpu_compress_v(
          ws_,
          &cfg_,
          in.p,
          elems.data(),
          nullptr,
          dst.p,
          stride,
          sizes.data(),
          nullptr,
          numChunks,
          nullptr),
      DIETGPU_ERR_STRIDE_TOO_SMALL);
}

// The device-side size array is what a negotiation would all-reduce; it must
// agree with the host one.
TEST_F(CodecTest, DeviceSizeArrayMatchesHost) {
  const int numChunks = 3;
  const uint32_t chunkElems = 2048;
  auto host = makeChunk((uint32_t)numChunks * chunkElems, 9);

  DeviceBuffer in(host.size() * sizeof(Word));
  ASSERT_EQ(
      cudaMemcpy(
          in.p, host.data(), host.size() * sizeof(Word), cudaMemcpyHostToDevice),
      cudaSuccess);

  const size_t maxBytes =
      dietgpu_max_compressed_bytes(DIETGPU_DTYPE_BF16, chunkElems);
  DeviceBuffer scratch((size_t)numChunks * maxBytes);
  std::vector<void*> ptrs(numChunks);
  for (int i = 0; i < numChunks; ++i) {
    ptrs[i] = (uint8_t*)scratch.p + (size_t)i * maxBytes;
  }

  uint32_t* sizesDev = nullptr;
  ASSERT_EQ(cudaMalloc(&sizesDev, numChunks * sizeof(uint32_t)), cudaSuccess);

  std::vector<uint64_t> hostSizes(numChunks, 0);
  std::vector<uint64_t> elems(numChunks, chunkElems);

  ASSERT_EQ(
      dietgpu_compress_v(
          ws_,
          &cfg_,
          in.p,
          elems.data(),
          ptrs.data(),
          nullptr,
          0,
          hostSizes.data(),
          sizesDev,
          numChunks,
          nullptr),
      DIETGPU_OK);

  std::vector<uint32_t> got(numChunks, 0);
  ASSERT_EQ(
      cudaMemcpy(
          got.data(), sizesDev, numChunks * sizeof(uint32_t),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (int i = 0; i < numChunks; ++i) {
    EXPECT_EQ(hostSizes[i], (uint64_t)got[i]);
  }

  cudaFree(sizesDev);
}

TEST_F(CodecTest, RejectsBadArguments) {
  DeviceBuffer dst(4096);
  uint64_t one = 16;
  uint64_t size = 0;
  uint16_t dummy = 0;

  // null input
  EXPECT_EQ(
      dietgpu_compress_v(
          ws_, &cfg_, nullptr, &one, nullptr, dst.p, 256, &size, nullptr, 1,
          nullptr),
      DIETGPU_ERR_INVALID_ARG);

  // zero chunks
  EXPECT_EQ(
      dietgpu_compress_v(
          ws_, &cfg_, &dummy, &one, nullptr, dst.p, 256, &size, nullptr, 0,
          nullptr),
      DIETGPU_ERR_INVALID_ARG);

  // zero-sized chunk
  one = 0;
  EXPECT_EQ(
      dietgpu_compress_v(
          ws_, &cfg_, &dummy, &one, nullptr, dst.p, 256, &size, nullptr, 1,
          nullptr),
      DIETGPU_ERR_INVALID_ARG);

  // stride not a multiple of the row alignment
  one = 16;
  EXPECT_EQ(
      dietgpu_compress_v(
          ws_, &cfg_, &dummy, &one, nullptr, dst.p, 8, &size, nullptr, 1,
          nullptr),
      DIETGPU_ERR_INVALID_ARG);

  // decompress with a null row pointer
  std::vector<const void*> rows(1, nullptr);
  EXPECT_EQ(
      dietgpu_decompress_v(ws_, &cfg_, rows.data(), dst.p, &one, 1, nullptr),
      DIETGPU_ERR_INVALID_ARG);
}

TEST(CodecConfigTest, ParsesKeysAndIgnoresForeignOnes) {
  dietgpu_config cfg;
  dietgpu_config_init(&cfg, DIETGPU_DTYPE_F16);
  EXPECT_EQ(cfg.prob_bits, 10);
  EXPECT_EQ(cfg.use_checksum, 0);

  const char* text =
      "# shared yaml-ish config\n"
      "compress:\n"
      "  dtype: bf16\n"
      "  prob_bits: 11\n"
      "  use_checksum: true\n"
      "  some_other_plugin_key: 42\n";
  ASSERT_EQ(dietgpu_config_set_text(&cfg, text), DIETGPU_OK);
  EXPECT_EQ(cfg.dtype, DIETGPU_DTYPE_BF16);
  EXPECT_EQ(cfg.prob_bits, 11);
  EXPECT_EQ(cfg.use_checksum, 1);

  // An unparsable value for a key we own is an error.
  EXPECT_EQ(
      dietgpu_config_set_text(&cfg, "prob_bits: 12"), DIETGPU_ERR_INVALID_ARG);
}

TEST(CodecConfigTest, EnvOverridesText) {
  setenv("DIETGPU_PROB_BITS", "9", 1);
  dietgpu_config cfg;
  dietgpu_config_init(&cfg, DIETGPU_DTYPE_F16);
  EXPECT_EQ(dietgpu_config_set_text(&cfg, "prob_bits: 11"), DIETGPU_OK);
  EXPECT_EQ(cfg.prob_bits, 9);
  unsetenv("DIETGPU_PROB_BITS");
}

TEST(CodecSizeTest, MaxSizeBoundsArchives) {
  for (uint32_t elems : {1u, 17u, 1024u, 4096u}) {
    auto max = dietgpu_max_compressed_bytes(DIETGPU_DTYPE_BF16, elems);
    EXPECT_GE(max, (size_t)elems * sizeof(Word));
    EXPECT_EQ(dietgpu_max_compressed_bytes(DIETGPU_DTYPE_UNDEFINED, elems), 0u);
  }
  EXPECT_EQ(dietgpu_round_up_stride(1), (size_t)DIETGPU_ROW_ALIGNMENT);
  EXPECT_EQ(dietgpu_round_up_stride(16), (size_t)DIETGPU_ROW_ALIGNMENT);
  EXPECT_EQ(dietgpu_round_up_stride(17), (size_t)32);
}

} // namespace
