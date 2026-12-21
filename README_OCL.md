# MilkyWay@home N-Body: Zero-FMA CUDA, OpenCL & Runtime SIMD Fork (`v1.96` & `v1.97`, `r5`)

This fork of [`Milkyway-at-home/milkywayathome_client`](https://github.com/Milkyway-at-home/milkywayathome_client) implements strictly bit-identical (`0.0` likelihood drift, `0` CPU/user-GPU FMA instructions, `crlibm` exact transcendentals) CPU and Full GPU-Resident Phase 2 (Native CUDA PTX + Multi-Vendor OpenCL) optimizations for MilkyWay@home N-Body **`v1.96`** (`milkyway_nbody`) and **`v1.97`** (`milkyway_nbody_orbit_fitting`) on **Windows x64** and **Linux x86_64** under GPL-3.0.

Prebuilt Windows x64 and Linux x86_64 BOINC anonymous-platform kits (Unified CUDA/OpenCL + Pure CPU SIMD), the standalone zero-BOINC cross-hardware validation kit, and the PDF technical report are available on the **[Latest Release page](https://github.com/DavidSHolder/milkywayathome_client/releases/latest)**.

## What This Fork Contains (Three-Tier Portability Split)

- **Tier 1 - Portable C (zero ISA/OS/vendor assumptions):**
  - Six upstream bugfixes (`v1.97` `ctx->eps2` checkpoint serialization segfault, pre-read checkpoint header/size validation & handle hygiene, `v1.97` `eps2` bounds safety, dead `v1.97` `gammln` cache repair, Windows TxF bypass via `MoveFileExA`, and `#ifdef _OPENMP` `gauss_quad` guard).
  - Contiguous 64-byte DFS-flattened octree (`FlatNode[]`) + separate 48-byte quadrupole side array (`FlatQuad[]`) + spatial body ordering (`dfsBodyOrder[]`).
  - Single-pass top-down exact-midpoint flat-tree builder (`nbBuildFlatTreeTopDown`, 32-byte `TDBody`), skip-link/quadrupole prefetch across all 4 CPU walkers, and best-likelihood window invariant histogram/Lua caching (skipping unused acceleration syncs).
  - Dwarf-setup stencil deduplication (`29 -> 15` profile calls per quadrature node), 2-entry `gammln`/`GammaFunc` memoization, `UpperIncompleteGammaPair`, and `nbody_potential.c` exact-`pow` cleanup (`x^2`, `x^0.5`, `2^-8`).
  - Restored BOINC shared-memory graphics (`nbCreateSharedScene` / `nbUpdateDisplayedBodies`) and unified `v1.96`/`v1.97` OpenGL 3.2 visualizer fixes (WU HUD metadata, 3D Milky Way loading screen, GLFW3 startup projection, `init_data.xml` active-slot shmem attachment, responsive `waitForSceneData` event polling, initial BOINC frame push, `orbitTrace` bounds safety).
- **Tier 2 - Runtime-Dispatched SIMD & Unified Dynamic CUDA + OpenCL (Full GPU-Resident Phase 2):**
  - Scoped zero-FMA 8-wide AVX-512F (`nbGravity8`), 4-wide AVX2 (`nbGravity4`), and 2-wide baseline SSE2 (`nbGravity2`) packet walks behind runtime `CPUID`/`XGETBV` capability checks and hybrid Intel `CPUID 0x1A` P/E-core dispatch (Gracemont E-cores stay on scalar `nbGravity`), unmasked full-packet quadrupole fast paths, `v1.97` `eps2_size == 2` two-row softening precompute, AVX2/AVX-512 batched Plummer quadrature (`gauss_quad_plummer_pair`), and zero-FMA AVX2 `nbExtAcceleration` + `LMCAcceleration`.
  - **Unified Dynamic CUDA (`nvcuda.dll` / `libcuda.so.1`) + OpenCL (`OpenCL.dll` / `libOpenCL.so.1`)** built with `-DNBODY_OPENCL=OFF` and `-DNBODY_DYNAMIC_OCL=ON` (zero static CUDA/OpenCL linkage; Pure CPU builds use `-DNBODY_DYNAMIC_OCL=OFF`).
  - **Full GPU-Resident Phase 2:** Exact-midpoint GPU octree build (with 64-iter + `isfinite` TDR guard and depth-62 tail guard), bottom-up `CofM`/`Quad`, top-down `FlatNode`/`FlatQuad` with single-WG `Range` fusion (`~87 -> 58` launches/step), and zero-FMA GPU `nbExtAndLmcAdd` (Stage-2 double-double `cr_log` refinement `< 2^-100.5`) fused with `nbLeapfrogVel` — eliminating per-step PCIe tree uploads.
  - **Native NVIDIA CUDA PTX:** Embedded dual zero-FMA CUDA 11.5 (`.version 7.5`) `sm_61` + `sm_75` PTX (`0` FP64 FMA/MAD, `0 B` spills) with `CU_CTX_SCHED_BLOCKING_SYNC` (cutting host CPU usage by `2.0–3.6×` on `v1.97` and up to `16×` on `v1.96 110k`), PCI BDF deduplication against OpenCL, automatic OpenCL fallback for `cc < 60`, and delayed 80% background GPU pre-init.
  - **OpenCL 1.2 Hardening & 3-Stage Fail-Closed Verification Gate:** Standardizes on `-cl-std=CL1.2` with a `CL_DEVICE_VERSION >= 2.0` runtime floor (`NBODY_OCL_ALLOW_LEGACY_12=1` opt-in), automated Mesa `rusticl` and non-LC AMD driver auto-skip, Stage A (16-WI arithmetic canary), Stage B (64-body skewed deep-tree `d=31` canary), Stage C (2-step live `pos4/vel4/acc4` check with clean CPU rollback and deferred atomic `.hsaco` commit), and standalone `--gpu-probe` diagnostic CLI mode (`NBODY_GPU_PROBE=1`).
- **Tier 3 - Local Windows & Linux BOINC Scaffolding (anonymous platform):**
  - Leak-proof Win32 Named Mutex (`Local\MilkyWayNBody_GPU<d>_Slot<s>`) and Linux per-UID `flock` (`/tmp/MilkyWayNBody_u<uid>_GPU<d>_Slot<s>.lock`) multi-GPU slot pools configured via `gpu_slots.cfg`, cooperative BOINC Global Suspend/Quit handler (`options.direct_process_action = 0` with clean GPU slot release/re-acquire), Windows + Linux `feeder_pcores=2` SMT sibling sharing (with automatic non-SMT fallback), E-core overflow quarantine, 64-step live release, and 16-step overflow auto-promotion.

## Driver Requirements & Operator Notes (`r5`)

- **NVIDIA CUDA Driver Floor:** Requires NVIDIA driver **`>= 495.29.05` (Linux)** or **`>= 496.04` (Windows)** (`>= 496.13` for CUDA 11.5 Update 1/2) for embedded `.version 7.5` `sm_61`/`sm_75` PTX. Note that NVIDIA R580 is the **last supporting** driver branch for Maxwell/Pascal/Volta GPUs (newer R590+ branches drop them); older `cc < 60` (Kepler/Maxwell) cards automatically fall through to OpenCL/CPU.
- **Mixed-Vendor (`NVIDIA + AMD`) `r3 -> r5` Upgrade Callout:** Native CUDA and OpenCL devices are enumerated dynamically and ranked by FP64 capability/compute units, so slot indices (`gpu0`, `gpu1`) may change on upgrade (do not assume NVIDIA is always `gpu0`). Run `milkyway_nbody --gpu-probe` after upgrading and verify your slot IDs against any preserved `gpu_slots.cfg`.
- **CUDA Sync Mode & VRAM:** Default `CU_CTX_SCHED_BLOCKING_SYNC` minimizes host CPU usage (optional `NBODY_CUDA_SYNC=spin` on Windows WDDM trades higher host CPU for ~3.5% solo latency). Budget ~300–400 MB VRAM per active Windows WDDM NVIDIA slot. On Blackwell (`sm_120`), expect a one-time ~1–2 s first-run PTX JIT (`CUDA_FORCE_PTX_JIT=1` supported).
- **Linux NVIDIA MPS & SMT Feeder:** On multi-slot Linux NVIDIA hosts, enabling NVIDIA MPS lifts concurrency (`A100 8× MPS` = `1,505 WUs/hr`; ensure `CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps` is readable by user `boinc` and note the shared MPS daemon context). Setting `feeder_pcores=2` in `gpu_slots.cfg` shares P-core SMT siblings across GPU feeders (automatically degrades to `1` on non-SMT CPUs).

## Branches & Tags (GPL-3.0 Source Reproduction)

| Target Binary | Build Flag | `r5` Source Tag |
|---|---|---|
| `v1.96` Unified CUDA/OpenCL + Runtime SIMD (+ Win Graphics) | `-DNBODY_DYNAMIC_OCL=ON` | `v1.96-ocl-simd-r5` |
| `v1.96` Pure CPU Runtime SIMD (+ Win Graphics) | `-DNBODY_DYNAMIC_OCL=OFF` | `v1.96-cpu-simd-r5` |
| `v1.97` Unified CUDA/OpenCL + Runtime SIMD | `-DNBODY_DYNAMIC_OCL=ON` | `v1.97-ocl-simd-r5` |
| `v1.97` Pure CPU Runtime SIMD | `-DNBODY_DYNAMIC_OCL=OFF` | `v1.97-cpu-simd-r5` |

*(The embedded CUDA 11.5 `.version 7.5` PTX header `nbody/src/nbody_grav_cuda_ptx.h` can be reproduced verbatim from `nbody/src/nbody_phase2_cuda.cu` using `python3 nbody/src/build_cuda_ptx.py --variant v197` or `--variant v196`. Exact SHA-256 digests and commit SHAs for all Windows and Linux binaries are recorded in `SHA256SUMS.txt` and `RELEASE_NOTES.md` on the release page.)*

## Reproducing All Windows x64 Binaries from Source

All Windows compute binaries were built with **MSYS2 `MINGW64` GCC 16.2.0** (linking `msvcrt.dll` for exact CRT `atan2`/`erf` parity with Stock):

```bash
cmake -S . -B build_mingw -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -std=gnu++17" \
  -DCMAKE_EXE_LINKER_FLAGS="-static -static-libgcc -static-libstdc++" \
  -DNBODY_OPENMP=OFF \
  -DNBODY_OPENCL=OFF \
  -DNBODY_DYNAMIC_OCL=ON \
  -DDOUBLEPREC=ON \
  -DNBODY_CRLIBM=ON \
  -DBOINC_APPLICATION=ON \
  -DBOINC_RELEASE_NAMES=OFF \
  -DSEPARATION=OFF \
  -DNBODY_GL=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON

cmake --build build_mingw --target milkyway_nbody -j
```

Pass `-DNBODY_DYNAMIC_OCL=OFF` to build the Pure CPU Runtime SIMD binary. To also build the unified Windows BOINC graphics app (`milkyway_nbody_graphics.exe`, supports both `v1.96` & `v1.97`), configure with `-DNBODY_GL=ON` and build `--target milkyway_nbody_graphics`.

## Reproducing All Linux x86_64 Binaries from Source

All Linux compute binaries were built on **Ubuntu 22.04 LTS (`glibc 2.35`, GCC 11.4.0, Ninja)** linking only `libc.so.6` and `libm.so.6` (`-static-libgcc -static-libstdc++`, zero static `libOpenCL.so` / `libcuda.so` linkage):

```bash
cmake -S . -B build_linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -std=gnu++17" \
  -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
  -DNBODY_OPENMP=OFF \
  -DNBODY_OPENCL=OFF \
  -DNBODY_DYNAMIC_OCL=ON \
  -DDOUBLEPREC=ON \
  -DNBODY_CRLIBM=ON \
  -DBOINC_APPLICATION=ON \
  -DBOINC_RELEASE_NAMES=OFF \
  -DSEPARATION=OFF \
  -DNBODY_GL=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON

cmake --build build_linux --target milkyway_nbody -j
```

*(Disassembly audit confirms `0` CPU FP64 FMA instructions, all `%zmm` instructions isolated inside `nbGravity8` and `gauss_quad_plummer_pair_avx512`, exact Stock 6-DLL static imports on Windows, and only `libc.so.6` + `libm.so.6` on Linux.)*

## License

This project inherits the **GNU General Public License v3.0 (GPL-3.0)** from upstream `Milkyway-at-home/milkywayathome_client`. See `COPYING` for full license terms.
