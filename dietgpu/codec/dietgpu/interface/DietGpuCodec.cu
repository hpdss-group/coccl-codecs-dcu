/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cassert>

#include "dietgpu/interface/DietGpuCodec.h"

#include "dietgpu/ans/GpuANSCodec.h"
#include "dietgpu/float/GpuFloatCodec.h"
#include "dietgpu/utils/DeviceUtils.h"
#include "dietgpu/utils/StackDeviceMemory.h"
#include "dietgpu/utils/StaticUtils.h"

#include "dietgpu/utils/Logging.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

// The public entry points below are at global scope (C ABI), so the names this
// file borrows from the codec have to be visible there.
using dietgpu::ANSCodecConfig;
using dietgpu::FloatCompressConfig;
using dietgpu::FloatDecompressConfig;
using dietgpu::FloatDecompressError;
using dietgpu::FloatType;
using dietgpu::GpuMemoryReservation;
using dietgpu::StackDeviceMemory;
using dietgpu::floatCompress;
using dietgpu::floatCompressSplitSize;
using dietgpu::floatDecompressSplitSize;
using dietgpu::getCurrentDevice;
using dietgpu::getMaxFloatCompressedSize;
using dietgpu::isPointerAligned;

struct dietgpu_workspace {
  std::unique_ptr<dietgpu::StackDeviceMemory> res;
  int device = -1;

  // Pinned staging area for the (optional) D2H of the per-chunk sizes. Grown
  // on demand and reused across calls.
  void* pinned = nullptr;
  size_t pinnedBytes = 0;

  ~dietgpu_workspace() {
    if (pinned) {
      cudaFreeHost(pinned);
      pinned = nullptr;
    }
  }

  void* pinnedFor(size_t bytes) {
    if (pinnedBytes >= bytes) {
      return pinned;
    }
    if (pinned) {
      cudaFreeHost(pinned);
      pinned = nullptr;
      pinnedBytes = 0;
    }
    void* p = nullptr;
    auto err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
      LOG(WARNING) << "dietgpu: cudaHostAlloc(" << bytes
                   << ") failed: " << cudaGetErrorString(err);
      return nullptr;
    }
    pinned = p;
    pinnedBytes = bytes;
    return pinned;
  }
};

namespace {

bool validDtype(dietgpu_dtype dt) {
  return dt == DIETGPU_DTYPE_F16 || dt == DIETGPU_DTYPE_BF16 ||
      dt == DIETGPU_DTYPE_F32;
}

bool validProbBits(int32_t pb) {
  return pb == 9 || pb == 10 || pb == 11;
}

FloatType toFloatType(dietgpu_dtype dt) {
  switch (dt) {
    case DIETGPU_DTYPE_F16:
      return FloatType::kFloat16;
    case DIETGPU_DTYPE_BF16:
      return FloatType::kBFloat16;
    case DIETGPU_DTYPE_F32:
      return FloatType::kFloat32;
    default:
      CHECK(false);
  }
  return FloatType::kUndefined;
}

std::string toLower(std::string s) {
  for (auto& c : s) {
    c = (char)std::tolower((unsigned char)c);
  }
  return s;
}

std::string trim(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace((unsigned char)s[b])) {
    ++b;
  }
  while (e > b && std::isspace((unsigned char)s[e - 1])) {
    --e;
  }
  return s.substr(b, e - b);
}

void applyEnv(dietgpu_config* c) {
  if (const char* s = std::getenv("DIETGPU_PROB_BITS")) {
    int pb = std::atoi(s);
    if (validProbBits(pb)) {
      c->prob_bits = pb;
    } else {
      LOG(WARNING) << "dietgpu: ignoring DIETGPU_PROB_BITS=" << s
                   << " (expected 9, 10 or 11)";
    }
  }
  if (const char* s = std::getenv("DIETGPU_CHECKSUM")) {
    c->use_checksum = std::atoi(s) != 0 ? 1 : 0;
  }
}

// Applies one "key[:=]value" pair. Returns false only if `key` is one we own
// but `value` is unusable.
bool applyPair(dietgpu_config* c, const std::string& rawKey, std::string value) {
  auto key = toLower(rawKey);
  value = toLower(trim(value));

  if (key == "prob_bits" || key == "probbits" || key == "dietgpu_prob_bits") {
    int pb = std::atoi(value.c_str());
    if (!validProbBits(pb)) {
      return false;
    }
    c->prob_bits = pb;
    return true;
  }

  if (key == "checksum" || key == "use_checksum" || key == "dietgpu_checksum") {
    c->use_checksum = (value == "1" || value == "true" || value == "yes") ? 1 : 0;
    return true;
  }

  if (key == "dtype" || key == "float_type" || key == "dietgpu_dtype") {
    if (value == "f16" || value == "fp16" || value == "half") {
      c->dtype = DIETGPU_DTYPE_F16;
    } else if (value == "bf16" || value == "bfloat16") {
      c->dtype = DIETGPU_DTYPE_BF16;
    } else if (value == "f32" || value == "fp32" || value == "float") {
      c->dtype = DIETGPU_DTYPE_F32;
    } else {
      return false;
    }
    return true;
  }

  if (key == "aligned" || key == "is16b_aligned") {
    c->is16b_aligned = (value == "1" || value == "true" || value == "yes") ? 1 : 0;
    return true;
  }

  // Not ours. A shared config file will carry keys for other whatever plugin
  // is being configured; ignore them.
  return true;
}

bool parseText(dietgpu_config* c, const char* text) {
  std::string blob(text ? text : "");
  std::string line;
  for (size_t i = 0; i <= blob.size(); ++i) {
    char ch = (i < blob.size()) ? blob[i] : '\n';
    if (ch == '\n' || ch == '\r' || ch == ';' || ch == ',') {
      auto l = trim(line);
      line.clear();
      if (l.empty() || l[0] == '#') {
        continue;
      }
      // Strip a leading "- " from YAML lists.
      if (l.size() > 1 && l[0] == '-' && std::isspace((unsigned char)l[1])) {
        l = trim(l.substr(1));
      }
      auto colon = l.find_first_of(":=");
      if (colon == std::string::npos) {
        continue;
      }
      auto key = trim(l.substr(0, colon));
      auto value = l.substr(colon + 1);
      // Strip an inline comment.
      auto hash = value.find('#');
      if (hash != std::string::npos) {
        value = value.substr(0, hash);
      }
      if (!applyPair(c, key, value)) {
        return false;
      }
      continue;
    }
    line.push_back(ch);
  }
  return true;
}

bool readFile(const char* path, std::string& out) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    return false;
  }
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return false;
  }
  long size = std::ftell(f);
  if (size < 0 || size > (16L * 1024 * 1024)) {
    std::fclose(f);
    return false;
  }
  std::rewind(f);
  out.resize((size_t)size);
  size_t got = out.empty() ? 0 : std::fread(&out[0], 1, out.size(), f);
  std::fclose(f);
  return got == out.size();
}

} // namespace

//
// Configuration
//

extern "C" void dietgpu_config_init(dietgpu_config* c, dietgpu_dtype dtype) {
  if (!c) {
    return;
  }
  std::memset(c, 0, sizeof(*c));
  c->dtype = dtype;
  c->prob_bits = 10;
  c->use_checksum = 0;
  c->is16b_aligned = 0;
  applyEnv(c);
}

extern "C" int dietgpu_config_set_text(dietgpu_config* c, const char* text) {
  if (!c) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  if (!parseText(c, text)) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  applyEnv(c);
  return DIETGPU_OK;
}

extern "C" int dietgpu_config_set_file(dietgpu_config* c, const char* path) {
  if (!c || !path) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  std::string blob;
  if (!readFile(path, blob)) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  return dietgpu_config_set_text(c, blob.c_str());
}

//
// Sizing helpers
//

extern "C" size_t dietgpu_element_bytes(dietgpu_dtype dtype) {
  switch (dtype) {
    case DIETGPU_DTYPE_F16:
    case DIETGPU_DTYPE_BF16:
      return 2;
    case DIETGPU_DTYPE_F32:
      return 4;
    default:
      return 0;
  }
}

extern "C" size_t dietgpu_max_compressed_bytes(
    dietgpu_dtype dtype,
    size_t num_elems) {
  if (!validDtype(dtype) || num_elems == 0 ||
      num_elems > (size_t)UINT32_MAX) {
    return 0;
  }
  return (size_t)getMaxFloatCompressedSize(
      toFloatType(dtype), (uint32_t)num_elems);
}

extern "C" size_t dietgpu_round_up_stride(size_t bytes) {
  const size_t a = DIETGPU_ROW_ALIGNMENT;
  return ((bytes + (a - 1)) / a) * a;
}

//
// Workspace
//

extern "C" dietgpu_workspace* dietgpu_workspace_create(int device, size_t bytes) {
  if (bytes == 0) {
    bytes = DIETGPU_DEFAULT_WORKSPACE_BYTES;
  }
  if (device < 0) {
    device = getCurrentDevice();
  }

  auto ws = std::unique_ptr<dietgpu_workspace>(new dietgpu_workspace());
  ws->device = device;

  int prev = -1;
  if (cudaGetDevice(&prev) != cudaSuccess) {
    return nullptr;
  }

  bool ok = true;
  if (cudaSetDevice(device) != cudaSuccess) {
    ok = false;
  } else {
    try {
      ws->res.reset(new StackDeviceMemory(device, bytes));
    } catch (const std::exception& e) {
      LOG(WARNING) << "dietgpu: workspace allocation of " << bytes
                   << " bytes failed: " << e.what();
      ok = false;
    }
  }
  cudaSetDevice(prev);

  if (!ok) {
    return nullptr;
  }
  return ws.release();
}

extern "C" void dietgpu_workspace_destroy(dietgpu_workspace* ws) {
  if (!ws) {
    return;
  }
  // cudaFree has to run on the owning device.
  int prev = -1;
  bool havePrev = (cudaGetDevice(&prev) == cudaSuccess);
  if (ws->device >= 0) {
    cudaSetDevice(ws->device);
  }
  delete ws;
  if (havePrev) {
    cudaSetDevice(prev);
  }
}

//
// Compress
//

namespace {

int compressImpl(
    dietgpu_workspace* ws,
    const dietgpu_config* config,
    const void* in,
    const uint64_t* in_chunk_elems,
    void* const* out_chunk_ptrs,
    void* out_base,
    size_t out_stride,
    uint64_t* out_chunk_bytes,
    uint32_t* out_chunk_bytes_dev,
    int32_t num_chunks,
    cudaStream_t stream) {
  if (!ws || !ws->res || !config || !in || !in_chunk_elems ||
      num_chunks <= 0) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  if (!validDtype(config->dtype)) {
    return DIETGPU_ERR_UNSUPPORTED;
  }
  if (!validProbBits(config->prob_bits)) {
    return DIETGPU_ERR_UNSUPPORTED;
  }

  const bool useStride = (out_chunk_ptrs == nullptr);
  if (useStride) {
    if (!out_base || out_stride == 0 || (out_stride % DIETGPU_ROW_ALIGNMENT) ||
        ((uintptr_t)out_base % DIETGPU_ROW_ALIGNMENT) ||
        out_stride > (size_t)UINT32_MAX) {
      return DIETGPU_ERR_INVALID_ARG;
    }
  }

  const size_t wordBytes = dietgpu_element_bytes(config->dtype);

  std::vector<uint32_t> sizes((size_t)num_chunks);
  std::vector<void*> outs((size_t)num_chunks);
  std::vector<const void*> ins((size_t)num_chunks);

  uint64_t prefix = 0;
  bool aligned = isPointerAligned(in, DIETGPU_ROW_ALIGNMENT);
  for (int32_t i = 0; i < num_chunks; ++i) {
    uint64_t n = in_chunk_elems[i];
    if (n == 0 || n > (uint64_t)UINT32_MAX) {
      return DIETGPU_ERR_INVALID_ARG;
    }
    sizes[(size_t)i] = (uint32_t)n;

    // Chunk starts are element offsets, so alignment has to be judged in
    // bytes.
    if ((prefix * wordBytes) % DIETGPU_ROW_ALIGNMENT != 0) {
      aligned = false;
    }
    prefix += n;
  }

  if (!useStride) {
    prefix = 0;
    for (int32_t i = 0; i < num_chunks; ++i) {
      if (!out_chunk_ptrs[i] ||
          ((uintptr_t)out_chunk_ptrs[i] % DIETGPU_ROW_ALIGNMENT)) {
        return DIETGPU_ERR_INVALID_ARG;
      }
      ins[(size_t)i] = (const uint8_t*)in + (size_t)(prefix * wordBytes);
      outs[(size_t)i] = out_chunk_ptrs[i];
      prefix += in_chunk_elems[i];
    }
  }

  auto fcfg = FloatCompressConfig(
      toFloatType(config->dtype),
      ANSCodecConfig(config->prob_bits, false),
      aligned,
      config->use_checksum != 0);

  // The codec wants a device array to report the per-chunk sizes into. If the
  // caller did not supply one we borrow from the workspace and read it back
  // below.
  uint32_t* sizesDev = out_chunk_bytes_dev;

  int rc = DIETGPU_OK;
  {
    auto tmp = (sizesDev == nullptr)
        ? ws->res->alloc<uint32_t>(stream, (size_t)num_chunks)
        : GpuMemoryReservation<uint32_t>();
    if (sizesDev == nullptr) {
      sizesDev = tmp.data();
    }

    if (useStride) {
      floatCompressSplitSize(
          *ws->res,
          fcfg,
          (uint32_t)num_chunks,
          in,
          sizes.data(),
          out_base,
          (uint32_t)out_stride,
          sizesDev,
          stream);
    } else {
      floatCompress(
          *ws->res,
          fcfg,
          (uint32_t)num_chunks,
          ins.data(),
          sizes.data(),
          outs.data(),
          sizesDev,
          stream);
    }

    if (out_chunk_bytes) {
      void* pinned = ws->pinnedFor((size_t)num_chunks * sizeof(uint32_t));
      if (!pinned) {
        return DIETGPU_ERR_CUDA;
      }
      auto err = cudaMemcpyAsync(
          pinned,
          sizesDev,
          (size_t)num_chunks * sizeof(uint32_t),
          cudaMemcpyDeviceToHost,
          stream);
      if (err != cudaSuccess) {
        LOG(WARNING) << "dietgpu: size D2H failed: " << cudaGetErrorString(err);
        return DIETGPU_ERR_CUDA;
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return DIETGPU_ERR_CUDA;
      }
      auto host = (const uint32_t*)pinned;
      for (int32_t i = 0; i < num_chunks; ++i) {
        out_chunk_bytes[i] = host[(size_t)i];
      }

      if (useStride) {
        for (int32_t i = 0; i < num_chunks; ++i) {
          if (out_chunk_bytes[i] > (uint64_t)out_stride) {
            LOG(WARNING) << "dietgpu: chunk " << i << " compressed to "
                         << out_chunk_bytes[i] << " bytes > stride "
                         << out_stride << "; renegotiate a larger stride";
            rc = DIETGPU_ERR_STRIDE_TOO_SMALL;
            break;
          }
        }
      }
    }
  }

  if (rc != DIETGPU_OK) {
    return rc;
  }

  return DIETGPU_OK;
}

} // namespace

extern "C" int dietgpu_compress_v(
    dietgpu_workspace* ws,
    const dietgpu_config* config,
    const void* in,
    const uint64_t* in_chunk_elems,
    void* const* out_chunk_ptrs,
    void* out_base,
    size_t out_stride,
    uint64_t* out_chunk_bytes,
    uint32_t* out_chunk_bytes_dev,
    int32_t num_chunks,
    cudaStream_t stream) {
  return compressImpl(
      ws,
      config,
      in,
      in_chunk_elems,
      out_chunk_ptrs,
      out_base,
      out_stride,
      out_chunk_bytes,
      out_chunk_bytes_dev,
      num_chunks,
      stream);
}

//
// Decompress
//

extern "C" int dietgpu_decompress_v(
    dietgpu_workspace* ws,
    const dietgpu_config* config,
    const void* const* in_chunk_ptrs,
    void* out,
    const uint64_t* out_chunk_elems,
    int32_t num_chunks,
    cudaStream_t stream) {
  if (!ws || !ws->res || !config || !in_chunk_ptrs || !out ||
      !out_chunk_elems || num_chunks <= 0) {
    return DIETGPU_ERR_INVALID_ARG;
  }
  if (!validDtype(config->dtype)) {
    return DIETGPU_ERR_UNSUPPORTED;
  }
  if (!validProbBits(config->prob_bits)) {
    return DIETGPU_ERR_UNSUPPORTED;
  }

  std::vector<uint32_t> sizes((size_t)num_chunks);
  for (int32_t i = 0; i < num_chunks; ++i) {
    uint64_t n = out_chunk_elems[i];
    if (n == 0 || n > (uint64_t)UINT32_MAX) {
      return DIETGPU_ERR_INVALID_ARG;
    }
    sizes[(size_t)i] = (uint32_t)n;
    // Each archive row starts with a 16-byte aligned GpuFloatHeader that the
    // decoder loads as a whole; a row packed at base + i * S is only usable if
    // S (and the base) keep that alignment.
    if (!in_chunk_ptrs[i] ||
        ((uintptr_t)in_chunk_ptrs[i] % DIETGPU_ROW_ALIGNMENT)) {
      return DIETGPU_ERR_INVALID_ARG;
    }
  }

  auto fcfg = FloatDecompressConfig(
      toFloatType(config->dtype),
      ANSCodecConfig(config->prob_bits, false),
      false, // the callee recomputes this from the output pointers
      config->use_checksum != 0);

  // The codec's signature predates const-correctness for this array; it only
  // reads it. Copy rather than const_cast.
  std::vector<const void*> rows(in_chunk_ptrs, in_chunk_ptrs + num_chunks);

  // Note: no input sizes are passed. The decoder derives everything it needs
  // from each archive's own header, so a row may be padded past the end of
  // its archive.
  auto status = floatDecompressSplitSize(
      *ws->res,
      fcfg,
      (uint32_t)num_chunks,
      rows.data(),
      out,
      sizes.data(),
      nullptr,
      nullptr,
      stream);

  if (status.error != FloatDecompressError::None) {
    for (const auto& kv : status.errorInfo) {
      LOG(WARNING) << "dietgpu: decompress error in chunk " << kv.first << ": "
                   << kv.second;
    }
    return DIETGPU_ERR_DECOMPRESS;
  }

  return DIETGPU_OK;
}
