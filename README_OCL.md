# MilkyWay@home N-Body — Zero-FMA OpenCL & Runtime SIMD Fork (`v1.96` & `v1.97`)

This fork of [`Milkyway-at-home/milkywayathome_client`](https://github.com/Milkyway-at-home/milkywayathome_client) implements strictly bit-identical (`0.0` likelihood drift, `0` FMA instructions) CPU and OpenCL GPU optimizations for MilkyWay@home N-Body **`v1.96`** (`milkyway_nbody`) and **`v1.97`** (`milkyway_nbody_orbit_fitting`) under GPL-3.0.

Prebuilt Windows x64 BOINC anonymous-platform kits (Unified OpenCL + Pure CPU SIMD), the standalone zero-BOINC cross-hardware validation kit, and the full 10-page PDF technical report are available on the **[Releases page](https://github.com/DavidSHolder/milkywayathome_client/releases)**.

## What This Fork Contains (Three-Tier Portability Split)

- **Tier 1 — Portable C (zero ISA/OS/vendor assumptions):**
  - Six upstream bugfixes (`v1.97` `ctx->eps2` checkpoint serialization segfault, pre-read checkpoint header/size validation & handle hygiene, `v1.97` `eps2` bounds safety, dead `v1.97` `gammln` cache repair, Windows TxF bypass via `MoveFileExA`, and `#ifdef _OPENMP` `gauss_quad` guard).
  - Contiguous 64-byte DFS-flattened octree (`FlatNode[]`) + separate 48-byte quadrupole side array (`FlatQuad[]`) + spatial body ordering (`dfsBodyOrder[]`).
  - Chunked 4096-cell slab pool + fused `hackQuad`/`nbBuildFlatTree` pass.
  - Dwarf-setup stencil deduplication (`29 -> 15` profile calls per quadrature node), 2-entry `gammln`/`GammaFunc` memoization, and `UpperIncompleteGammaPair`.
- **Tier 2 — Runtime-Dispatched SIMD & Multi-Vendor OpenCL:**
  - Scoped zero-FMA 4-wide AVX2 (`nbGravity4`) and 8-wide AVX-512F (`nbGravity8`) packet walks behind runtime `CPUID`/`XGETBV` capability checks and hybrid Intel `CPUID 0x1A` P/E-core dispatch, plus a 4-wide AVX2 (`no-fma`) Plummer stencil in `fun()`.
  - Dynamically loaded `OpenCL.dll` (`-DNBODY_OPENCL=OFF`, zero `OpenCL.lib` static linkage) running an embedded `#pragma OPENCL FP_CONTRACT OFF` `nbGravity_flat` kernel with asynchronous CPU external-potential overlap (`clFlush`), on-disk HSACO/PTX binary caching, and vendor-agnostic `allow_igpu=auto` policy (validated bit-identical across AMD RDNA 2/3/4 and NVIDIA Pascal GPUs).
- **Tier 3 — Local Windows BOINC Scaffolding (anonymous platform):**
  - Leak-proof Win32 Named Mutex multi-GPU slot pool (`Local\MilkyWayNBody_GPU<d>_Slot<s>`) configured via `gpu_slots.cfg`, dynamic Win32 hybrid-topology P-core feeder pinning (`GetLogicalProcessorInformationEx`) + E-core overflow quarantine, 64-step live release, and 16-step overflow auto-promotion.

## Branches & Tags (GPL-3.0 Source Reproduction)

| Target Binary | Branch / Tag | Exact Audited Commit |
|---|---|---|
| `v1.96` Unified OpenCL + Runtime SIMD | `v1.96-ocl-simd` / `v1.96-ocl-simd-r1` | `9b4dc25b` |
| `v1.96` Pure CPU Runtime SIMD | `v1.96-cpu-simd-r1` | `65ce0736` |
| `v1.97` Unified OpenCL + Runtime SIMD | `v1.97-ocl-simd` / `v1.97-ocl-simd-r1` | `f214b016` |
| `v1.97` Pure CPU Runtime SIMD | `v1.97-cpu-simd-r1` | `a39f91ea` |

## Reproducing All Four Windows x64 Binaries from Source

All four release binaries were built with **MSYS2 `MINGW64` GCC 16.2.0** (linking `msvcrt.dll` for exact CRT `atan2`/`erf` parity with Stock) using the exact flags below:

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
  -DNBODY_GL=OFF

cmake --build build_mingw --target milkyway_nbody -j
```

*(Check out each tag above to build its corresponding `v1.96` or `v1.97` CPU-only or Unified OpenCL executable. Disassembly audit confirms `0` CPU FMA instructions, all `%zmm` instructions isolated inside `nbGravity8`, and exact Stock 6-DLL static imports: `ADVAPI32`, `KERNEL32`, `msvcrt`, `SHELL32`, `USER32`, `WINMM`.)*

## License

This project inherits the **GNU General Public License v3.0 (GPL-3.0)** from upstream `Milkyway-at-home/milkywayathome_client`. See `COPYING` for full license terms.
