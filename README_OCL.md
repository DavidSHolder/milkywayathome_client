# MilkyWay@home N-Body: Zero-FMA OpenCL & Runtime SIMD Fork (`v1.96` & `v1.97`)

This fork of [`Milkyway-at-home/milkywayathome_client`](https://github.com/Milkyway-at-home/milkywayathome_client) implements strictly bit-identical (`0.0` likelihood drift, `0` CPU/user-GPU FMA instructions) CPU and OpenCL GPU optimizations for MilkyWay@home N-Body **`v1.96`** (`milkyway_nbody`) and **`v1.97`** (`milkyway_nbody_orbit_fitting`) on **Windows x64** and **Linux x86_64** under GPL-3.0.

Prebuilt Windows x64 and Linux x86_64 BOINC anonymous-platform kits (Unified OpenCL + Pure CPU SIMD), the standalone zero-BOINC cross-hardware validation kit, and the PDF technical report are available on the **[Latest Release page](https://github.com/DavidSHolder/milkywayathome_client/releases/latest)**.

## What This Fork Contains (Three-Tier Portability Split)

- **Tier 1 - Portable C (zero ISA/OS/vendor assumptions):**
  - Six upstream bugfixes (`v1.97` `ctx->eps2` checkpoint serialization segfault, pre-read checkpoint header/size validation & handle hygiene, `v1.97` `eps2` bounds safety, dead `v1.97` `gammln` cache repair, Windows TxF bypass via `MoveFileExA`, and `#ifdef _OPENMP` `gauss_quad` guard).
  - Contiguous 64-byte DFS-flattened octree (`FlatNode[]`) + separate 48-byte quadrupole side array (`FlatQuad[]`) + spatial body ordering (`dfsBodyOrder[]`).
  - Chunked 4096-cell slab pool + fused `hackQuad`/`nbBuildFlatTree` pass + previous-step `dfsBodyOrder` spatial tree insertion (`nbMakeTreeNoThreadOrdered`, `-12%` to `-22%` tree build).
  - Dwarf-setup stencil deduplication (`29 -> 15` profile calls per quadrature node), 2-entry `gammln`/`GammaFunc` memoization, `UpperIncompleteGammaPair`, and `nbody_potential.c` exact-`pow` cleanup (`x^2`, `x^0.5`, `2^-8`; `-34%` external potential time).
  - Restored BOINC shared-memory graphics (`nbCreateSharedScene` / `nbUpdateDisplayedBodies`) and unified `v1.96`/`v1.97` OpenGL 3.2 visualizer fixes (GLFW3 startup projection, `init_data.xml` active-slot shmem attachment, responsive `waitForSceneData` event polling, initial BOINC frame push, `orbitTrace` bounds safety).
- **Tier 2 - Runtime-Dispatched SIMD & Multi-Vendor OpenCL:**
  - Scoped zero-FMA 8-wide AVX-512F (`nbGravity8`), 4-wide AVX2 (`nbGravity4`), and 2-wide baseline SSE2 (`nbGravity2`) packet walks behind runtime `CPUID`/`XGETBV` capability checks and hybrid Intel `CPUID 0x1A` P/E-core dispatch (Gracemont E-cores stay on scalar `nbGravity`), plus a runtime-guarded 4-wide AVX2 (`no-fma`) Plummer stencil in `fun()`.
  - Dynamically loaded `OpenCL.dll` (Windows) / `libOpenCL.so.1` (Linux `dlopen`, `-DNBODY_OPENCL=OFF`, zero static OpenCL linkage) running an embedded `#pragma OPENCL FP_CONTRACT OFF` `nbGravity_flat` kernel with a 32-entry bank-conflict-free LDS interaction list, asynchronous CPU external-potential overlap (`clFlush`), on-disk HSACO/PTX binary caching, vendor-agnostic `allow_igpu=auto` policy, and default Mesa `rusticl` auto-skip (`NBODY_OCL_ALLOW_RUSTICL=1` opt-in). Validated bit-identical (`0.0` drift, `0 / 40,000` mismatches) across AMD RDNA 2/3/4 (Windows Adrenalin & Linux ROCm) and NVIDIA Pascal/Turing/Ada/Blackwell GPUs (`0` PTX FP64 FMA/MAD).
- **Tier 3 - Local Windows & Linux BOINC Scaffolding (anonymous platform):**
  - Leak-proof Win32 Named Mutex (`Local\MilkyWayNBody_GPU<d>_Slot<s>`) and Linux per-UID `flock` (`/tmp/MilkyWayNBody_u<uid>_GPU<d>_Slot<s>.lock`) multi-GPU slot pools configured via `gpu_slots.cfg` (hardware-neutral fallback `gpu0=2, gpu1=0`), hybrid-topology P-core feeder pinning + E-core overflow quarantine, 64-step live release, and 16-step overflow auto-promotion.

## Branches & Tags (GPL-3.0 Source Reproduction)

| Target Binary | Branch | Release Tag (`r3`) |
|---|---|---|
| `v1.96` Unified OpenCL + Runtime SIMD (+ Win Graphics) | `v1.96-ocl-simd` | `v1.96-ocl-simd-r3` |
| `v1.96` Pure CPU Runtime SIMD (+ Win Graphics) | `opt-13600kf-v196` | `v1.96-cpu-simd-r3` |
| `v1.97` Unified OpenCL + Runtime SIMD | `v1.97-ocl-simd` | `v1.97-ocl-simd-r3` |
| `v1.97` Pure CPU Runtime SIMD | `opt-13600kf-v197` | `v1.97-cpu-simd-r3` |

*(Exact commit hashes and SHA-256 digests for all Windows and Linux binaries are recorded in `SHA256SUMS.txt` on the release page.)*

## Reproducing All Windows x64 Binaries from Source

All Windows compute binaries were built with **MSYS2 `MINGW64` GCC 16.2.0** (linking `msvcrt.dll` for exact CRT `atan2`/`erf` parity with Stock):

```bash
cmake -S . -B build_mingw -G "MinGW Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -std=gnu++17" \
  -DCMAKE_EXE_LINKER_FLAGS="-static -static-libgcc -static-libstdc++" \
  -DNBODY_OPENMP=OFF \
  -DNBODY_OPENCL=OFF \
  -DDOUBLEPREC=ON \
  -DNBODY_CRLIBM=ON \
  -DBOINC_APPLICATION=ON \
  -DBOINC_RELEASE_NAMES=OFF \
  -DSEPARATION=OFF \
  -DNBODY_GL=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON

cmake --build build_mingw --target milkyway_nbody -j
```

To also build the unified Windows BOINC graphics app (`milkyway_nbody_graphics.exe`, supports both `v1.96` & `v1.97`), configure with `-DNBODY_GL=ON` and build `--target milkyway_nbody_graphics`.

## Reproducing All Linux x86_64 Binaries from Source

All Linux compute binaries were built on **Ubuntu 22.04 LTS (`glibc 2.35`, GCC 11.4.0, Ninja)** linking only `libc.so.6` and `libm.so.6` (`-static-libgcc -static-libstdc++`, zero static `libOpenCL.so` linkage):

```bash
cmake -S . -B build_linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math" \
  -DCMAKE_CXX_FLAGS="-O3 -DNDEBUG -mno-fma -ffp-contract=off -fno-fast-math -std=gnu++17" \
  -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++" \
  -DNBODY_OPENMP=OFF \
  -DNBODY_OPENCL=OFF \
  -DDOUBLEPREC=ON \
  -DNBODY_CRLIBM=ON \
  -DBOINC_APPLICATION=ON \
  -DBOINC_RELEASE_NAMES=OFF \
  -DSEPARATION=OFF \
  -DNBODY_GL=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON

cmake --build build_linux --target milkyway_nbody -j
```

*(Disassembly audit confirms `0` CPU FMA instructions, all `%zmm` instructions isolated inside `nbGravity8`, exact Stock 6-DLL static imports on Windows, and only `libc.so.6` + `libm.so.6` on Linux.)*

## License

This project inherits the **GNU General Public License v3.0 (GPL-3.0)** from upstream `Milkyway-at-home/milkywayathome_client`. See `COPYING` for full license terms.
