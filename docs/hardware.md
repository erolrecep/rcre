# RCRE Bare-Metal Hardware & OS Testbed

This document inventories every physical machine used to build, verify, and benchmark **RCRE** across Apple Silicon, x86-64/CUDA HPC workstations, and a 6-node heterogeneous ARM64 OpenMPI edge cluster.

All specs below were collected directly from the live hosts on **2026-12-25**. *(Private overlay/Tailscale addresses are intentionally omitted; only local LAN topology is noted.)*

---

## 1. Testbed Overview

| Host | Role | Platform / Board | CPU / Architecture | Cores (T) | RAM / Swap | Storage (`/`) | GPU / Compute | OS / Kernel | C23 Compiler / `glibc` | Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **`m5max16`** | Primary dev & benchmark host | MacBook Pro (`Mac17,6`) | Apple M5 Max (ARM64) | 18 (6 Super + 12 Perf) | 128 GB unified | 7.3 TiB NVMe | Apple M5 Max 40-core (Metal 4) | macOS `27.3.1` (`26C91`) / Darwin `27.3.0` | Apple Clang `21.0.0` (Darwin libSystem) | Verified |
| **`dlbox`** | x86-64 AVX2 & CUDA workstation | ASUS ROG ZENITH EXTREME | AMD Ryzen Threadripper 2950X (`x86_64`, 3.5 GHz max) | 16 (32T) | 60 GiB / 8 GiB | 1.8 TB NVMe | NVIDIA GeForce RTX 5060 Ti (16,311 MiB, `sm_120`, CUDA `13.3`) | Ubuntu `26.04.1 LTS` / Linux `7.0.0-48-generic` | GCC `15.2.0` / `glibc 2.43` | Verified |
| **`rpi01`** | Edge cluster node (build host) | Raspberry Pi 4 Model B Rev 1.5 | Broadcom Cortex-A72 (`aarch64`, 1.8 GHz max) | 4 (4T) | 7.6 GiB / 511 MiB | 117 GB microSD | — (CPU NEON) | Debian `12 (bookworm)` / Linux `6.6.74+rpt-rpi-v8` | `clang 16.0.6` (sys `gcc 12.2.0` pre-C23) / `glibc 2.36` | Verified (`59/59`) |
| **`rpi02`** | Edge cluster node | Raspberry Pi 4 Model B Rev 1.4 | Broadcom Cortex-A72 (`aarch64`, 1.8 GHz max) | 4 (4T) | 3.7 GiB / 511 MiB | 117 GB microSD | — (CPU NEON) | Debian `12 (bookworm)` / Linux `6.6.74+rpt-rpi-v8` | runs `rpi01` `clang 16.0.6` builds / `glibc 2.36` | Verified (`59/59`) |
| **`rpi03`** | Edge cluster node (low-RAM) | Raspberry Pi 4 Model B Rev 1.5 | Broadcom Cortex-A72 (`aarch64`, 1.8 GHz max) | 4 (4T) | 907 MiB / 511 MiB | 117 GB microSD | — (CPU NEON) | Debian `12 (bookworm)` / Linux `6.6.62+rpt-rpi-v8` | runs `rpi01` `clang 16.0.6` builds / `glibc 2.36` | Verified (`59/59`) |
| **`rpi04`** | Edge cluster node (low-RAM) | Raspberry Pi 4 Model B Rev 1.5 | Broadcom Cortex-A72 (`aarch64`, 1.8 GHz max) | 4 (4T) | 907 MiB / 511 MiB | 117 GB microSD | — (CPU NEON) | Debian `12 (bookworm)` / Linux `6.6.62+rpt-rpi-v8` | runs `rpi01` `clang 16.0.6` builds / `glibc 2.36` | Verified (`59/59`) |
| **`jetson4GB`** | Edge cluster node (NFS server, build host) | NVIDIA Jetson Nano Dev Kit (`t210ref`) | ARM Cortex-A57 (`aarch64`, 1.479 GHz max) | 4 (4T) | 3.9 GiB unified / 7.9 GiB | 118 GB microSD | Tegra X1 Maxwell (`sm_53`, CUDA `10.2.300`) | Ubuntu `18.04.6 LTS` / Linux `4.9.337-tegra` (L4T `R32.7.6`) | conda-forge `gcc 13.4.0` (sys `gcc 7.5.0` pre-C23) / `glibc 2.27` | Verified (`59/59`) |
| **`jetson2GB`** | Edge cluster node (low-RAM) | NVIDIA Jetson Nano 2GB Dev Kit (`t210ref`) | ARM Cortex-A57 (`aarch64`, 1.479 GHz max) | 4 (4T) | 1.9 GiB unified / 5.0 GiB | 235 GB microSD | Tegra X1 Maxwell (`sm_53`, CUDA `10.2.300`) | Ubuntu `18.04.6 LTS` / Linux `4.9.337-tegra` (L4T `R32.7.6`) | conda-forge `gcc 13.4.0` (sys `gcc 7.5.0` pre-C23) / `glibc 2.27` | Verified (`59/59`) |
| **`rpi5ai`** | ARMv8.2 Cortex-A76 edge node (AI HAT+) | Raspberry Pi 5 Model B Rev 1.1 | Broadcom Cortex-A76 (`aarch64`, 1.5–2.4 GHz, `asimddp`) | 4 (4T) | 15 GiB / 8.0 GiB | 117 GB microSD | Hailo-8 AI Processor (PCIe) *(CPU NEON for RCRE)* | Debian `13 (trixie)` / Linux `6.18.65+rpt-rpi-2712` | GCC `14.2.0` / `glibc 2.41` | Verified (`59/59`) |

---

## 2. Detailed Machine Profiles

### 2.1 Apple Silicon Development Host (`m5max16`)

- **Model:** MacBook Pro (`Mac17,6`)
- **SoC:** Apple M5 Max (`RELEASE_ARM64_T6050`)
  - **CPU:** 18 cores (6 Super + 12 Performance), ARM64 NEON
  - **Cache / Page:** 64 KB L1d, 8 MB L2, 16 KB page size
  - **GPU:** 40-core Apple M5 Max integrated GPU (Metal 4 support)
  - **Memory:** 128 GB unified memory
- **Storage:** 7.3 TiB NVMe root volume
- **Displays:** 5120×2880 Retina + 3456×2234 Retina
- **OS & Kernel:** macOS `27.3.1` (Build `26C91`), Darwin Kernel `27.3.0` (`arm64`)
- **Toolchain:** Apple Clang `21.0.0` (`clang-2100.5.3.3`, target `arm64-apple-darwin27.3.0`)
- **RCRE Role:** Primary C23 development, ASan/UBSan/LSan gate, `make test-portable`, `make bench-regression`, Apple Metal backend testing, and single-header amalgamation (`dist/rcre.h`).

---

### 2.2 x86-64 AVX2 & CUDA Workstation (`dlbox`)

- **Motherboard:** ASUSTeK COMPUTER INC. `ROG ZENITH EXTREME`
- **CPU:** AMD Ryzen Threadripper 2950X 16-Core Processor (`x86_64`)
  - **Topology:** 16 cores / 32 threads (2 threads/core), 3.5 GHz max base
  - **Cache:** 32 KB L1d, 64 KB L1i, 512 KB L2 unified, 8 MB L3 unified (64 B cache line)
  - **ISA / SIMD Flags:** `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`, `aes`, `sha_ni`, `popcnt`, `rdseed`, `adx`, `clflushopt`, `sev`
- **Memory & Storage:** 60 GiB RAM + 8 GiB swap; 1.8 TB NVMe (`/dev/nvme0n1p2`)
- **GPU & CUDA:**
  - **Device:** NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` VRAM, compute capability `12.0` / `sm_120`)
  - **Driver:** `620.73.04`
  - **Toolkit:** CUDA `13.3` (`nvcc` V13.3.73, `Build cuda_13.3.r13.3/compiler.38244171_0`)
- **OS & Kernel:** Ubuntu `26.04.1 LTS`, Linux `7.0.0-48-generic` (`x86_64`)
- **Toolchain:** GCC `15.2.0-16ubuntu1`, `glibc 2.43` (`Ubuntu GLIBC 2.43-2ubuntu2.8`)
- **Network:** Ethernet (`enp67s0`) + Wi-Fi (`wlp3s0`, LAN `192.168.0.8/24`)
- **RCRE Role:** Bare-metal x86-64 AVX2/FMA verification, `sm_120` CUDA 13.3 compute offload (`test_gpu` 11/11 PASS / 961 assertions, `549.1 GFLOP/s` F32 `2048²` GEMM, `105.70 Gwords/s` Philox fill), and `bench_regression` baseline (`x86_64_avx2_dlbox.json`).

---

### 2.3 Six-Node Heterogeneous ARM64 Edge Cluster

The edge cluster combines **4× Raspberry Pi 4 Model B** (Cortex-A72) and **2× NVIDIA Jetson Nano** (Cortex-A57 + Maxwell `sm_53` GPU) over a flat `192.168.0.0/24` Gigabit Ethernet LAN (`eth0`, `1000Mb/s Full Duplex`).

#### Raspberry Pi 4 Nodes (`rpi01`–`rpi04`)
- **SoC / CPU:** 4× ARM Cortex-A72 (`aarch64`, 1 thread/core, 1.8 GHz max)
- **Cache (`rpi01`):** 32 KB L1d, 48 KB L1i, 1 MB L2 unified (64 B cache line)
- **CPU Flags:** `fp asimd evtstrm crc32 cpuid`
- **OS:** Debian GNU/Linux `12 (bookworm)`, `glibc 2.36` (`Debian GLIBC 2.36-9+rpt2+deb12u9`)
- **Storage:** 117 GB microSD (`/dev/mmcblk0p2`) on every node
- **Swap:** 511 MiB on every node
- **Per-node differences:**
  - `rpi01` (`192.168.0.101`): Rev 1.5, **7.6 GiB RAM**, kernel `6.6.74+rpt-rpi-v8`, installed `clang 16.0.6` (`Debian clang version 16.0.6 (15~deb12u1)`)
  - `rpi02` (`192.168.0.102`): Rev 1.4, **3.7 GiB RAM**, kernel `6.6.74+rpt-rpi-v8`
  - `rpi03` (`192.168.0.103`): Rev 1.5, **907 MiB RAM**, kernel `6.6.62+rpt-rpi-v8`
  - `rpi04` (`192.168.0.104`): Rev 1.5, **907 MiB RAM**, kernel `6.6.62+rpt-rpi-v8`
- **Compiler note:** System `gcc 12.2.0` lacks full ISO C23 support (`-std=c2x` fixed-underlying-type enums, `constexpr`, etc.); all RPi4 binaries are compiled on `rpi01` with `clang-16`.

#### NVIDIA Jetson Nano Nodes (`jetson4GB`, `jetson2GB`)
- **SoC / CPU:** 4× ARM Cortex-A57 (`aarch64`, 1 thread/core, 1.479 GHz max)
- **Cache (`jetson4GB`):** 32 KB L1d, 48 KB L1i, 2 MB L2 unified (64 B cache line)
- **CPU Flags:** `fp asimd evtstrm aes pmull sha1 sha2 crc32`
- **GPU & CUDA:** Tegra X1 Maxwell (`sm_53`), L4T `R32.7.6` (`BOARD: t210ref`, dated `2024-11-05`), CUDA `10.2` (`nvcc` V10.2.300, `Build cuda_10.2_r440.TC440_70.29663091_0`)
- **OS & Kernel:** Ubuntu `18.04.6 LTS`, Linux `4.9.337-tegra` (`aarch64`), `glibc 2.27` (`Ubuntu GLIBC 2.27-3ubuntu1.6`)
- **Per-node differences:**
  - `jetson4GB` (`192.168.0.112`): Jetson Nano Developer Kit, **3.9 GiB unified RAM** + **7.9 GiB swap**, 118 GB microSD (`/dev/mmcblk0p1`), conda-forge `rcre-c23` at `~/miniconda3/envs/rcre-c23`
  - `jetson2GB` (`192.168.0.111`): Jetson Nano 2GB Developer Kit, **1.9 GiB unified RAM** + **5.0 GiB swap**, 235 GB microSD (`/dev/mmcblk0p1`), conda-forge `rcre-c23` at `~/miniforge3/envs/rcre-c23`
- **C23 compiler note:** System `gcc 7.5.0` is too old for ISO C23. Both Jetsons use an isolated conda-forge environment (`rcre-c23`: `gcc_linux-aarch64=13`, `gxx_linux-aarch64=13`, `sysroot_linux-aarch64=2.17`, **GCC `13.4.0`**) so binaries run cleanly against system `glibc 2.27`.
- **CUDA `sm_53` note:** Maxwell GPUs require `-std=c++14 -arch=sm_53 -ccbin /usr/bin/g++` and `-Wl,-rpath,/usr/local/cuda/lib64`; `src/extras/gpu_kernels.cu` automatically falls back from `32×32×8` to `16×16×16` when `maxThreadsPerBlock < 1024`. The `gemm_f32` `2048²` benchmark hits the 5 s Tegra X1 display-GPU watchdog timer (`512²` and `1024²` run cleanly, and `test_gpu` passes 11/11 / 961 assertions on both Jetsons).

#### Shared Cluster Infrastructure
- **Shared Storage:** NFSv3 export hosted on `jetson4GB` (`192.168.0.112:/home/erolrecep/mpi_shared`, mounted at `~/mpi_shared` on all 6 nodes with `rsize=524288,wsize=524288,proto=tcp`).
- **MPI Runtime:** OpenMPI `4.1.4` on all 6 nodes (`/usr/local/bin/mpirun`).
- **Heterogeneous Execution:** All 6 nodes participate together in distributed runs (`np = 1, 2, 6, 8, 24`) with **100% bit-identical (`memcmp == 0`)** results against serial execution and up to **5.80×** speedup on `1024²` stencil at `np=6`.

---

## 3. Standalone ARMv8.2 Node (`rpi5ai`)

- **Model:** Raspberry Pi 5 Model B Rev 1.1 (with PCIe AI HAT+)
- **SoC / CPU:** 4× ARM Cortex-A76 (`aarch64`, 1 thread/core, 1.5–2.4 GHz)
  - **Cache:** 64 KB L1d, 64 KB L1i, 512 KB L2 unified, 2 MB L3 unified (64 B cache line)
  - **ISA / SIMD Flags:** `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp` (`rcre_hal` features `0x83`, DotProd active → **`80.33 GIOP/s`** INT8 GEMM)
- **Co-Processor:** Hailo Technologies Hailo-8 AI Processor (PCIe `0001:01:00.0`, rev 01; RCRE currently runs on CPU NEON)
- **Memory & Storage:** 15 GiB RAM + 8.0 GiB swap; 117 GB microSD (`/dev/mmcblk0p2`)
- **OS & Kernel:** Debian GNU/Linux `13 (trixie)`, Linux `6.18.65+rpt-rpi-2712` (`aarch64`)
- **Toolchain:** Native GCC `14.2.0-19`, `glibc 2.41` (`Debian GLIBC 2.41-12+rpt2+deb13u6`), GNU Make `4.4.1`, Python `3.13.5`
- **Network:** Gigabit Ethernet (`eth0`, `1000Mb/s Full Duplex`, LAN `192.168.0.75/24`); OpenMPI not yet installed
- **RCRE Verification:** **59/59 generic `make test` suites PASS (0 failures)** + `make test-portable` PASS (`test_hal` `634,439` assertions, `test_h9` `34s`, `test_fft_f64` `64s`, `test_nbody` `35s`, `test_emeans` `3s`, `test_h4` `1s`). Baseline saved in [`arm64_rpi5_cortex_a76.json`](../benchmarks/baselines/arm64_rpi5_cortex_a76.json).

---

## 4. Related Verification & Baseline Files

- **Benchmark Results & 6-Node `354/354` + `rpi5ai` `59/59` Test Matrix:** [`docs/benchmarks_sota.md`](benchmarks_sota.md) (see §6)
- **HPC Program & Multi-Platform Companion Suites:** [`docs/hpc.md`](hpc.md) (see §14)
- **Regression Baselines (`benchmarks/baselines/`):**
  - [`arm64_apple_m5_max.json`](../benchmarks/baselines/arm64_apple_m5_max.json) — Apple M5 Max (`m5max16`)
  - [`x86_64_avx2_dlbox.json`](../benchmarks/baselines/x86_64_avx2_dlbox.json) — Threadripper 2950X AVX2 (`dlbox`)
  - [`arm64_rpi5_cortex_a76.json`](../benchmarks/baselines/arm64_rpi5_cortex_a76.json) — Raspberry Pi 5 Cortex-A76 (`rpi5ai`)
  - [`arm64_rpi4_cortex_a72.json`](../benchmarks/baselines/arm64_rpi4_cortex_a72.json) — Raspberry Pi 4 Cortex-A72 (`rpi01`–`rpi04`)
  - [`arm64_jetson_nano_cortex_a57.json`](../benchmarks/baselines/arm64_jetson_nano_cortex_a57.json) — Jetson Nano Cortex-A57 (`jetson4GB`/`jetson2GB`)
  - [`ci_floors.json`](../benchmarks/baselines/ci_floors.json) — CI regression floors
