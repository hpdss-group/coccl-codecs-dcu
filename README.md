# coccl-codecs-dcu

**Compressor plugins for `rccl-coccl-dcu` — lossless `dietgpu` and experimental
`sdp4bit` codecs for Hygon DCU (gfx936).** [中文](README.zh-CN.md)

This repository cannot be used by itself. It builds shared objects (`.so`) that
are loaded at runtime by the compression layer of the companion repository
`rccl-coccl-dcu` (clone it next to this repository). If you have not built that
runtime yet, start with its README, then come back here.

This repository is part of the COCCL ecosystem:

- **Upstream:** [COCCL](https://github.com/hpdss-group/COCCL), the collective communication library with pluggable compression
- **Runtime:** [R-COCCL](https://github.com/HYGON-AI/R-COCCL-das), the ROCm/HIP port of COCCL for Hygon DCUs, part of the HYGON Industry Ecological Cooperation Organization (HIECO) ecosystem; its `rccl-coccl-dcu` runtime loads these codec plugins

```
  coccl-codecs-dcu (this repo)              rccl-coccl-dcu (runtime)
  ────────────────────────────              ────────────────────────
  make  ──▶ build/libdietgpu.so  ──copy──▶  rccl/build-extend/coccl_plugins/
           build/libsdp4bit.so               (or <bundle>/plugins/)

  application ──▶ librccl.so (patched) ──dlopen──▶ libdietgpu.so
                         ▲
                         └── configured by a TOML file
```

---

## Where to start

| I want to... | Section |
|---|---|
| Build the codecs | [§4](#4-build-step-by-step) |
| Put them into the runtime | [§5](#5-install-the-plugins) |
| Turn compression on | [§6](#6-enable-compression) |
| Switch between codecs | [§7](#7-switching-codecs) |
| Choose between dietgpu and sdp4bit | [§8](#8-which-codec-should-i-use) |
| Fix a build or load error | [§10](#10-troubleshooting) |

---

## 1. What this repository contains

| Plugin | Codec | Lossless | Status |
|---|---|---|---|
| `dietgpu` | DietGPU float/integer compression (HIP port) | **yes, bytewise** | recommended |
| `sdp4bit` | 4-bit quantization with a Hadamard transform | **no, lossy** | experimental — do not use for training |

Both are ordinary shared objects implementing the runtime's **compressor ABI 9**.
They contain no RCCL internals and are loaded with `dlopen` from the directory
named in the runtime configuration (`compressor_plugins.library_path`).

The runtime also ships two zero-compression plugins (`raw`, `p2p`) that are not
part of this repository — you already have them if you built the runtime.

---

## 2. Requirements

| Component | Requirement |
|---|---|
| Hardware | Hygon DCU, gfx936 |
| Software stack | DTK 26.04 (`hipcc`), ROCm/HIP 6.3.x |
| Build tools | GNU make, `cmake` ≥ 3.21 (dietgpu uses CMake internally) |
| Runtime checkout | `rccl-coccl-dcu` — provides the public compressor SDK headers |
| RCCL build tree | a *built* RCCL tree, for the generated `nccl.h` |

Recommended layout — the default paths assume the two repositories are side by
side and the RCCL tree is next to them:

```
workspace/
├── rccl-coccl-dcu/       runtime repository (SDK headers)
├── coccl-codecs-dcu/     this repository
└── rccl/                 patched and built RCCL (build-extend/include/nccl.h)
```

Two variables are required for every build:

| Variable | Must point at |
|---|---|
| `COCCL_ROOT` | `<rccl-coccl-dcu>/src/coccl-extend` (contains `include/compressor_plugin/`) |
| `NCCL_INCLUDE` | `<rccl>/build-extend/include` (contains the generated `nccl.h`) |

> Do **not** use the CUDA compatibility headers under `/opt/dtk-*/cuda`. They
> define conflicting vector types (`int2`, `float2`, …) and the build fails.

---

## 3. Build the runtime first

The codec needs the SDK headers and a built `nccl.h`. From the runtime
repository:

```bash
./rccl-coccl-dcu/scripts/prepare.sh rccl
./rccl-coccl-dcu/scripts/build.sh rccl "$(nproc)"
```

This also produces `rccl/build-extend/coccl_plugins/`, the default plugin
directory. See the runtime README for details.

---

## 4. Build step by step

From the directory containing both repositories:

### 4.1 Build both codecs

```bash
cd coccl-codecs-dcu
COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend \
NCCL_INCLUDE=$PWD/../rccl/build-extend/include \
make -j"$(nproc)"
```

Outputs:

```text
build/libdietgpu.so
build/libsdp4bit.so
```

### 4.2 Or build one codec

```bash
make dietgpu     # only libdietgpu.so
make sdp4bit     # only libsdp4bit.so
```

The same `COCCL_ROOT` / `NCCL_INCLUDE` variables apply; export them once instead
of repeating them on every command:

```bash
export COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend
export NCCL_INCLUDE=$PWD/../rccl/build-extend/include
make -j"$(nproc)"
```

`sdp4bit` is large and compiles slowly (about 15–20 minutes with `-j8` on this
stack); the Makefile already carries the DTK-specific flag that keeps it from
taking much longer.

If a build stops with `error: NCCL_INCLUDE does not contain nccl.h`, the RCCL
tree is not built yet — go back to §3.

---

## 5. Install the plugins

The runtime looks for a codec named `NAME` at `<library_path>/libNAME.so`. Copy
the `.so` files into the plugin directory of whichever layout you use.

**Build-tree layout (development):**

```bash
cp build/libdietgpu.so ../rccl/build-extend/coccl_plugins/
```

Then point the config at that directory:

```toml
[compressor_plugins]
compressors = ["dietgpu"]
library_path = "/abs/path/to/rccl/build-extend/coccl_plugins"
```

**Packaged bundle (deployment, created by the runtime's `scripts/package.sh`):**

```bash
cp build/libdietgpu.so /opt/coccl/plugins/
```

The bundle's reference configs already use `library_path = "../plugins"`
(relative to `<bundle>/cfg/`), so no config edit is needed; just add
`"dietgpu"` to `compressors` if it is not there.

> The file name and the configured name must match exactly: `dietgpu` →
> `libdietgpu.so`. A plugin that is not listed in `compressor_plugins.compressors`
> is never loaded, even if the file exists.

You can also install the plugin at package time without touching the tree:

```bash
./rccl-coccl-dcu/scripts/package.sh rccl /opt/coccl build/libdietgpu.so
```

---

## 6. Enable compression

Compression is controlled by the runtime, not by the plugin. The two required
environment variables are:

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=/path/to/config.toml
export LD_LIBRARY_PATH=<dir-with-patched-librccl.so>:<plugin-dir>:$LD_LIBRARY_PATH
```

A minimal configuration (compress every AllGather with dietgpu):

```toml
[compressor_plugins]
compressors = ["dietgpu"]
library_path = "/abs/path/to/plugins"

[normal.all_gather]
threshold_bytes = 0
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.default.config]
probBits = 10
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"
```

Run the application exactly as before. Nothing needs to be linked against this
repository.

For a production profile, use `configs/2n8r-lossless.toml` from the runtime
repository (fixed size thresholds, calibrated for 2 nodes × 4 DCU) and the full
configuration reference in `rccl-coccl-dcu/docs/CONFIGURATION.md`.

### Environment variables that matter here

| Variable | Purpose |
|---|---|
| `COCCL_ENABLE=1` | turn the compression layer on |
| `COCCL_CONFIG_FILE` | TOML file that names the codecs and directories |
| `LD_LIBRARY_PATH` | must find the patched `librccl.so`; a plugin directory is also convenient |
| `NCCL_NCHANNELS_PER_PEER` | **must be identical on every node**; `8` matches the reference profiles |

There is no `COCCL_PLUGIN_PATH`; the plugin directory comes only from
`library_path` in the TOML file.

---

## 7. Switching codecs

Switching is a configuration change, not a rebuild:

1. make sure the target `lib<name>.so` is in the plugin directory
   (`libdietgpu.so`, `libp2p.so`, `libraw.so`, …);
2. list the name in `compressor_plugins.compressors`;
3. set `compressor = "<name>"` under the collective and scope you want.

Example — AllGather with dietgpu, AllReduce with the runtime's pass-through
plugin:

```toml
[compressor_plugins]
compressors = ["dietgpu", "p2p"]
library_path = "/abs/path/to/plugins"

[normal.all_gather]
threshold_bytes = 268435456
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"

[normal.all_reduce]
threshold_bytes = 134217728
[normal.all_reduce.default]
compressor = "p2p"
[normal.all_reduce.intra]
compressor = "p2p"
[normal.all_reduce.inter]
compressor = "p2p"
```

Scope rules in one line: `default` is the flat/oneshot path, `intra`/`inter` are
the two legs of the hierarchical (twoshot/tripleshot) path; configure `default`
as well, because the runtime falls back to it when hierarchy is unavailable.

Codec options go under `.config`, e.g. `[normal.all_gather.inter.config]` with
`probBits = 10`. Options are passed to the plugin unchanged; unknown keys are
rejected.

---

## 8. Which codec should I use?

**`dietgpu` — use this.** It is bytewise lossless, recommended, and validated
on 1 node × 4 DCU and 2 nodes × 4 DCU. For AllGather and AllToAll the received
data is byte-identical to native; integer reductions are bit-identical; float
reductions differ from native only by floating-point summation order (measured
≈2 ulp, `4.8e-7` on results of magnitude ~3). If you need bit-identical float
reductions, keep reductions on `p2p` (no compression) or native.

**`sdp4bit` — do not use in production.** It applies a Hadamard transform and
4-bit quantization before transport, which is lossy by construction. A
reproducible NaN has been observed on the training path (decompress-reduce
dispatch); it is unresolved. It is included for research and A/B experiments
only. The plugin declares no lossless capability, so integer routing is not
enabled for it.

Full validation notes are in `rccl-coccl-dcu/docs/CORRECTNESS.md`.

---

## 9. Verify the plugins

After installing them:

```bash
./rccl-coccl-dcu/scripts/check.sh ../rccl
```

The check lists every plugin under `build-extend/coccl_plugins/`, verifies its
dependencies, checks that it exports `cocclGetCompressorPlugin`, and `dlopen`s
it. Expected:

```
OK   libdietgpu.so
COCCL_CHECK: PASS
```

A quick correctness run on one node (needs an AllGather benchmark binary):

```bash
SMOKE_BIN=/path/to/allgather \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

The default 1n4r profile forces dietgpu on every call; each rank must report
`correct=yes` (CC-Bench) or `Correct: YES` and the script prints
`COCCL_SMOKE: PASS`. Single-node compression is slower than native — this is a
correctness test, not a performance test.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `int2` / `float2` redefinition errors | `NCCL_INCLUDE` points at `/opt/dtk-*/cuda`, not at `build-extend/include` | set `NCCL_INCLUDE=<rccl>/build-extend/include` |
| `error: NCCL_INCLUDE does not contain nccl.h` | RCCL tree not built | build the runtime first (§3) |
| `error: COCCL_ROOT=... has no include/compressor_plugin` | wrong runtime path | point `COCCL_ROOT` at `rccl-coccl-dcu/src/coccl-extend` |
| `error: DIETGPU_SRC_ROOT ... is not a dietgpu tree` | vendored codec tree missing or wrong path | use the repository as-is, or pass `-DDIETGPU_SRC_ROOT=` through the adapter Makefile |
| `failed to open compressor .../lib<name>.so` at run time | file not copied, name mismatch, or wrong `library_path` | install `lib<name>.so` and list `<name>` in `compressor_plugins.compressors` |
| ABI warning / plugin rejected | plugin built against another runtime (ABI ≠ 9) | rebuild with this runtime's `COCCL_ROOT` |
| `sdp4bit` build takes very long | large templated kernels; DTK optimizer | already mitigated in `sdp4bit/Makefile` (`-mllvm -disable-speculative-loop-unswitch=true`); use `make -j` |
| Compression runs but is slower | single node, small messages, or thresholds not calibrated | single node has no link to save; raise `threshold_bytes`; re-calibrate per topology |

Run with `NCCL_DEBUG=INFO` to see the first plugin-related warning; the runtime
logs every native fallback once with a reason (`threshold`, `unsupported-shape`,
`plugin-rejected`, …).

---

## 11. Writing your own codec

The public SDK is in the runtime repository:

```text
rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/coccl_compressor_plugin.h
rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/detail/coccl_compressor_abi.h
```

A plugin:

1. includes only the public SDK headers (never `core/` headers);
2. defines a `Compressor` with a strongly typed `Config`, `compress()`, and
   `decompress()`;
3. registers with `COCCL_REGISTER_COMPRESSOR("name", Compressor)`;
4. builds to `lib<name>.so` with ABI 9.

Optional interfaces: `encodedSizeBound()` (host-side upper bound),
`decompressReduce()` / `decompressReduceCompress()` (fused paths), and
`kBytewiseLossless` (enables integer routing). All GPU work must be submitted to
`Context::stream()`; codec callbacks must not allocate, register memory,
communicate, or synchronize the host.

See `rccl-coccl-dcu/docs/compressor-abi.md` for the full contract and a
minimal example.

---

## 12. Repository layout

```
dietgpu/adapter/   COCCL ABI-9 adapter + CMake build (this project, BSD-3)
dietgpu/codec/     vendored HIP-ported DietGPU sources (Meta, MIT)
sdp4bit/           SDP4Bit sources + adapter + standalone Makefile
sdp4bit/hadamard/  fast Hadamard transform (Tri Dao, BSD-3)
LICENSES/          upstream license texts
NOTICE             upstream projects and modification notice
UPSTREAM.md        where each piece came from
```

---

## 13. License and provenance

This repository contains code under **three different licenses**:

| Directory / component | Origin | License |
|---|---|---|
| `dietgpu/adapter/` | this project | BSD-3-Clause |
| `dietgpu/codec/` | Meta DietGPU (HIP port) | MIT |
| `sdp4bit/` | Microsoft sdp4bit | Apache-2.0 |
| `sdp4bit/hadamard/` | Tri Dao `fast_hadamard_transform` | BSD-3-Clause |

Redistribution requirements:

- keep the original copyright and permission notices;
- state that the code was modified (HIP port, DCU support, bf16 handling, COCCL
  adapter) — Apache-2.0 §4(b) requires a modification notice, which is in
  [`NOTICE`](NOTICE);
- the MIT and BSD notices must travel with binary distributions as well.

If you redistribute a prebuilt `libdietgpu.so` or `libsdp4bit.so`, include
`LICENSES/` and `NOTICE` in the same archive.

---

## Roadmap

- **v0.2** — _to be filled in._
