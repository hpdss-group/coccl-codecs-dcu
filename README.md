# coccl-codecs-dcu

**Compressor plugins for `rccl-coccl-dcu` — bytewise-lossless `dietgpu` and
experimental `sdp4bit` codecs for Hygon DCU (gfx936).**
[简体中文](README.zh-CN.md)

This repository builds ABI-9 shared-object plugins loaded at run time by the
companion runtime repository `rccl-coccl-dcu`. It is not usable by itself.
Clone the two repositories side by side:

```
workspace/
├── rccl-coccl-dcu/       runtime repository (patched RCCL + compressor SDK)
└── coccl-codecs-dcu/     this repository
```

This repository is part of the COCCL ecosystem:

- **Upstream:** [COCCL](https://github.com/hpdss-group/COCCL), the collective communication library with pluggable compression
- **Runtime:** [R-COCCL](https://github.com/HYGON-AI/R-COCCL-das), the ROCm/HIP port of COCCL for Hygon DCUs, part of the HYGON Industry Ecological Cooperation Organization (HIECO) ecosystem; its `rccl-coccl-dcu` runtime loads these codec plugins

The runtime also ships two pass-through plugins (`raw`, `p2p`); this repository
contains the actual codecs:

| Plugin | Codec | Lossless | Status |
|---|---|---|---|
| `dietgpu` | DietGPU float/integer compression (HIP port) | **yes, bytewise** | recommended |
| `sdp4bit` | Hadamard transform + 4-bit quantization | **no, lossy** | experimental |

Both implement **compressor ABI 9** and are loaded with `dlopen` from
`compressor_plugins.library_path` + `lib<name>.so`.

---

## Requirements

| Component | Requirement |
|---|---|
| Hardware | Hygon DCU, gfx936 |
| Stack | DTK 26.04 (`hipcc`), CMake ≥ 3.21, GNU make |
| Runtime | a built `rccl-coccl-dcu` checkout providing |
| | `COCCL_ROOT=<runtime>/src/coccl-extend` (compressor SDK headers) and |
| | `NCCL_INCLUDE=<runtime>/build/include` (generated `nccl.h`) |

Do **not** point `NCCL_INCLUDE` at `/opt/dtk*/cuda`: those CUDA compatibility
headers redefine vector types (`int2`, `float2`, …) and the build fails.

---

## Build

### Recommended: let the runtime build both repositories

From `rccl-coccl-dcu`:

```bash
export RCCL_SRC=/path/to/rccl           # RCCL 2.22.3 source tree
export CODECS_DIR=/path/to/coccl-codecs-dcu   # optional if cloned next to the repo
make new
```

`make new` builds RCCL with the COCCL runtime and invokes this repository's
Makefile with the right `COCCL_ROOT`, `NCCL_INCLUDE` and output directory, then
copies `libdietgpu.so` and `libsdp4bit.so` into `build/plugins/` of the runtime
repository. That directory is what the staged configs
(`build/cfg/*.toml`, `library_path = "../plugins"`) use.

### Standalone codec build

Build the runtime first from `rccl-coccl-dcu`: `make prepare && make rccl-build
&& make stage` (or `make new`, which stages the headers and may already have
built these plugins). Then:

```bash
export COCCL_ROOT=/path/to/rccl-coccl-dcu/src/coccl-extend
export NCCL_INCLUDE=/path/to/rccl-coccl-dcu/build/include
# or: NCCL_INCLUDE=/path/to/rccl/build-extend/include
make -j"$(nproc)"                 # both plugins
make dietgpu                      # only libdietgpu.so
make sdp4bit                      # only libsdp4bit.so
```

Outputs: `build/libdietgpu.so`, `build/libsdp4bit.so`. `sdp4bit` is large and
compiles slowly (tens of minutes); the Makefile already carries the DTK flag
that keeps it from taking much longer.

Copy the `.so` files wherever your runtime configuration points:

```bash
cp build/libdietgpu.so /path/to/runtime/build/plugins/
# or into a packaged bundle: cp build/libdietgpu.so /opt/coccl/plugins/
```

The plugin name must match the configured name exactly (`dietgpu` →
`libdietgpu.so`). Only names listed in `compressor_plugins.compressors` are
loaded, even if other `.so` files exist in the directory. A package-time copy
is also possible: `scripts/package.sh build /opt/coccl build/libdietgpu.so`.

---

## Enable compression

The runtime controls compression. Point it at a built runtime and a profile:

```bash
source /path/to/runtime/build/env.sh    # or source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/path/to/runtime/build/cfg/2n8r-lossless.toml
```

The runtime's reference configs already list `dietgpu` (and `p2p`), use
`library_path = "../plugins"` relative to the TOML file, and carry fixed
per-collective thresholds for 2 nodes × 4 DCU. For topologies other than 2n8r,
the single-node profile stays native and thresholds should be re-calibrated on
the target machine (`make calibrate-run` in the runtime repository). See
`rccl-coccl-dcu/docs/CONFIGURATION.md` for every TOML key and environment
variable.

There is **no** `COCCL_PLUGIN_PATH`; the plugin directory comes only from
`[compressor_plugins] library_path`. `COCCL_ENABLE=1` and
`NCCL_NCHANNELS_PER_PEER` (identical on all nodes, reference value `8`) apply
as described in the runtime README.

To switch codecs, change `compressor_plugins.compressors` and the per-scope
`compressor = "<name>"` entries in the TOML — no rebuild is required. Scopes:
`default` is the flat/oneshot path, `intra`/`inter` are the two legs of
hierarchical twoshot/tripleshot; always set `default` too because the runtime
falls back to it. Codec options live under `[normal.<op>.<scope>.config]`
(e.g. `probBits = 10` for dietgpu); options are passed through and unknown
keys are rejected.

---

## Which codec should I use?

**`dietgpu` — recommended.** Bytewise lossless: AllGather/AllToAll are
byte-identical to native; integer ReduceScatter/AllReduce are bit-identical;
float reductions differ from native only by floating-point summation order
(measured ≈2 ulp, `4.8e-7` on values of magnitude ~3). bf16 is bit-identical
when built with bf16 support. If you need bit-identical float reductions, keep
reductions on `p2p` or native. `dietgpu` was verified on full 32-bit
adversarial patterns (NaNs, denormals, infinities, every exponent) with zero
bit errors.

**`sdp4bit` — experimental, lossy; do not use in production.** It quantizes to
4 or 8 bits after a Hadamard rotation, so it is lossy by construction and is
not part of the lossless path. The intermittent NaN seen in training with
`sdp4bit` was a runtime receive-buffer aliasing bug fixed in runtime 0.2.0
(`coccl_dcu@55e2690`); the codec itself remains experimental and is not
recommended for training. It declares no lossless capability, so integer
routing is not enabled for it.

---

## Verify

From the runtime repository (after `make new` / `make tests`):

```bash
make check       # checks build/lib and build/plugins (ldd, symbols, dlopen)
make smoke       # built-in 1n4r AllGather smoke using build/tests/all_gather_perf
```

`make check` must print `COCCL_CHECK: PASS` and list `libdietgpu.so` (and
`libsdp4bit.so` if built). The default 1n4r smoke profile forces `dietgpu`;
it prints `COCCL_SMOKE: PASS` when RCCL reports zero out-of-bounds values.
Single-node compression is slower than native — this is a correctness test,
not a performance test.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `int2` / `float2` redefinition | `NCCL_INCLUDE` points at `/opt/dtk*/cuda` | use `build/include` or `build-extend/include` |
| `error: NCCL_INCLUDE does not contain nccl.h` | runtime not built | run `make new` in `rccl-coccl-dcu` first |
| `error: COCCL_ROOT=... has no include/compressor_plugin` | wrong runtime path | set `COCCL_ROOT=<runtime>/src/coccl-extend` |
| `error: DIETGPU_SRC_ROOT ... is not a dietgpu tree` | vendored codec tree missing | use the repository as-is |
| `failed to open compressor .../lib<name>.so` | plugin not copied, name mismatch, wrong `library_path` | install `lib<name>.so` and list `<name>` in `compressors` |
| ABI warning / plugin rejected | plugin built against another runtime | rebuild against this runtime's `COCCL_ROOT` (ABI 9) |
| `sdp4bit` build takes very long | large templated kernels | use `make -j`; DTK flag already set in `sdp4bit/Makefile` |
| Compression is slower | single node, small messages, uncalibrated thresholds | single node has no link to save; raise thresholds; calibrate per topology |

Run with `NCCL_DEBUG=INFO` to see the first plugin warning. The runtime logs
each native fallback once with a reason (`threshold`, `unsupported-shape`,
`plugin-rejected`, …).

---

## Writing your own codec

The public SDK headers are in `rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/`.
A plugin includes only those headers, defines a `Compressor` with a typed
`Config`, `compress()` and `decompress()`, registers with
`COCCL_REGISTER_COMPRESSOR("name", Compressor)`, and builds to
`lib<name>.so` implementing ABI 9. Optional interfaces: `encodedSizeBound()`,
`decompressReduce()` / `decompressReduceCompress()`, and `kBytewiseLossless`.
All GPU work must go to `Context::stream()`; callbacks must not allocate,
register memory, communicate, or synchronize the host. Full contract and
example: `rccl-coccl-dcu/docs/compressor-abi.md`.

---

## Layout, licenses and provenance

```
dietgpu/adapter/   COCCL ABI-9 adapter + CMake build (BSD-3-Clause)
dietgpu/codec/     vendored HIP-port of Meta DietGPU (MIT)
sdp4bit/           SDP4Bit adapter + sources + HIP Makefile (Apache-2.0)
sdp4bit/hadamard/  fast Hadamard transform (Tri Dao, BSD-3-Clause)
LICENSES/          upstream license texts
NOTICE, UPSTREAM.md  modification notices and provenance
```

Keep the original notices when redistributing; state modifications as recorded
in [`NOTICE`](NOTICE). Include `LICENSES/` and `NOTICE` with binary
distributions of the plugins. See [`UPSTREAM.md`](UPSTREAM.md) for origins.
