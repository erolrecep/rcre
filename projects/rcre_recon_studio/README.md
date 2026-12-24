# RCRE Image Reconstruction Studio (`rcre-recon-studio`)

Turnkey CLI & benchmark harness exercising Phases **R0–R5** of RCRE's zero-dependency ISO C23 Image Reconstruction Engine (`include/rcre_recon.h`, `src/recon/`).

## Quickstart

```sh
# Build core RCRE archive first (from repo root)
make -j8 lib/librcre.a

# Run full 64x64 head-to-head benchmark
make -C projects/rcre_recon_studio demo

# Run verification & ASan/UBSan sanitizer gate
make -C projects/rcre_recon_studio test san
```
