# sdp4bit (experimental, lossy)

COCCL ABI-9 adapter around SDP4Bit: Hadamard transform plus 4-bit (or 8-bit)
quantization before transport.

**This codec is lossy.** It is not part of the lossless path and is not
recommended for training. The intermittent NaN seen in training with earlier
runtime releases was a runtime receive-buffer aliasing bug fixed in runtime
0.2.0 (`coccl_dcu@55e2690`); the codec itself remains experimental and lossy.

## Layout

| Path | Contents |
|---|---|
| `sdp4bit_quan.cu` | COCCL compressor adapter (`COCCL_REGISTER_COMPRESSOR`) |
| `quantization/` | quantize / dequantize / fused reduction kernels |
| `hadamard/` | fast Hadamard transform (Tri Dao, BSD-3-Clause) |
| `includes/` | shared device utilities and HIP compatibility shims |

## Options

| Key | Values | Meaning |
|---|---|---|
| `groupCount` | integer | quantization group size |
| `quantBits` | `4`, `8` | quantization width |
| `quantType` | `"Symmetric"`, `"Asymmetric"` | scale layout |
| `hadamard` | bool | apply the Hadamard rotation |
| `subAdd` | bool | use the sub/add fused algorithm |
| `pipelineSize` | integer | sub/add state slots (not the COCCL pipeline depth) |

## Build

From the repository root (the runtime must already be built, e.g. via
`make new` in `rccl-coccl-dcu`):

```bash
COCCL_ROOT=/path/to/rccl-coccl-dcu/src/coccl-extend \
NCCL_INCLUDE=/path/to/rccl-coccl-dcu/build/include make -C sdp4bit
```

The plugin is written to `build/libsdp4bit.so`. Copy it into the runtime's
plugin directory (`build/plugins/` or a bundle's `plugins/`) and list `sdp4bit`
in `compressor_plugins.compressors`.

## Modifications

The upstream CUDA sources were adapted for Hygon DCU: HIP compatibility headers
(`includes/cuda_rt_compat.h`, `includes/hip_bf16_compat.h`), 64-lane wavefront
mask handling for the Hadamard shuffle, `HIP_ENABLE_WARP_SYNC_BUILTINS` usage,
and the COCCL ABI-9 adapter. See `../NOTICE` and `../UPSTREAM.md`.
