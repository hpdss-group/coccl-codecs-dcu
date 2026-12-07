# Upstream provenance

## DietGPU

- Repository: https://github.com/facebookresearch/dietgpu
- Commit: `a4d70a1`
- License: MIT (`LICENSES/MIT-dietgpu.txt`)
- Vendored at: `dietgpu/codec/`
- Modifications (HIP port, bf16 handling, glog-free) are described in the
  commit history of this repository and in `NOTICE`.

## SDP4Bit

- Origin: Microsoft, "SDP4Bit: Toward 4-bit Communication Quantization in
  Sharded Data Parallelism for LLM Training"
- License: Apache-2.0 (`LICENSES/Apache-2.0-sdp4bit.txt`), SPDX headers in the
  Microsoft-derived files
- Vendored at: `sdp4bit/`
- Modifications: DCU/HIP compatibility headers and a COCCL ABI-9 adapter.

## fast_hadamard_transform

- Origin: https://github.com/Dao-AILab/fast-hadamard-transform
- Copyright (c) 2023, Tri Dao
- License: BSD-3-Clause (`LICENSES/BSD-3-Clause-hadamard.txt`)
- Included inside `sdp4bit/hadamard/` and `sdp4bit/includes/`.

## COCCL adapters and build files

- License: BSD-3-Clause (`LICENSE`)
- Files: `dietgpu/adapter/`, `Makefile`, this file.
