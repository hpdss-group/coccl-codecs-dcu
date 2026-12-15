# Changelog

## 0.2.0 (2026-12-15)

- Documentation updated for the runtime 0.2.0 workflow: build both
  repositories with `make new` (or standalone with
  `<runtime>/build/include`), plugins installed into `build/plugins/`.
- `sdp4bit` NaN note updated: the intermittent training-path NaN was a
  runtime receive-buffer aliasing bug fixed in runtime 0.2.0
  (`coccl_dcu@55e2690`). The codec itself remains experimental and lossy.
- Removed stray `dietgpu/codec/.transmitter_meta.json`.
- Added `VERSION`.

## 0.1.0 (2026-12-07)

- Initial public snapshot: `dietgpu` ABI-9 plugin (bytewise lossless) and
  `sdp4bit` ABI-9 plugin (experimental, lossy), licenses and notices.
