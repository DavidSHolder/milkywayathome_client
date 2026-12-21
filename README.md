# MilkyWay@home N-Body: Unofficial Zero-FMA CUDA, OpenCL & Runtime SIMD Fork (`r5`)

> **Unofficial community fork** of [`Milkyway-at-home/milkywayathome_client`](https://github.com/Milkyway-at-home/milkywayathome_client) implementing **bit-identical (`0.0`-drift, `0`-FMA)** CPU runtime SIMD (`AVX-512` / `AVX2` / `SSE2` / scalar) and **Full GPU-Resident Phase 2** FP64 offload via a unified single-binary **Native NVIDIA CUDA PTX + Multi-Vendor OpenCL** backend for MilkyWay@home N-Body **`v1.96`** (`milkyway_nbody`) and **`v1.97`** (`milkyway_nbody_orbit_fitting`) on **Windows x64** and **Linux x86_64**, plus six upstream bugfixes and restored Windows BOINC "Show Graphics" / screensaver support (with WU HUD & 3D Milky Way loading screen).
>
> Originally started as a personal custom-app optimization project for a single machine, and published openly after uncovering broader CPU/GPU speedups and upstream bugs that may be useful to other volunteers and developers.

- **Prebuilt Windows x64 & Linux x86_64 Kits, Standalone Test Kit & Technical Report (PDF):** [Latest Release (`v1.96-1.97-ocl-r5`)](https://github.com/DavidSHolder/milkywayathome_client/releases/latest)
- **Fork Architecture, Three-Tier Portability Split & Exact Build Flags:** [`README_OCL.md`](https://github.com/DavidSHolder/milkywayathome_client/blob/v1.96-ocl-simd/README_OCL.md)
- **Source Branches:** [`v1.96-ocl-simd`](https://github.com/DavidSHolder/milkywayathome_client/tree/v1.96-ocl-simd) (N-Body v1.96, default) | [`v1.97-ocl-simd`](https://github.com/DavidSHolder/milkywayathome_client/tree/v1.97-ocl-simd) (N-Body Orbit Fitting v1.97, current branch)
- **Support & Feedback:** Please report any issues or cross-hardware `test_report.txt` results in [this fork's Issues](https://github.com/DavidSHolder/milkywayathome_client/issues) rather than official MilkyWay@home support threads.

### `r5` Highlights (`Stock -> r1 -> r2 -> r3 -> r5`, 100% `0.0` Drift)

- **Full GPU-Resident Phase 2 (OpenCL + Native Dynamic CUDA PTX):** Moves octree construction, external potential + LMC, and Leapfrog integration onto the GPU (zero per-step PCIe tree uploads). Accelerates `v1.97 34241` Solo RX 7900 XTX to **`11.12 s`** (`19.4×` Stock 1T, `2.0×` vs `r3`), Dual-GPU `6×` to **`1,292 WUs/hr`** (`+67%` vs `r3`), and Whole-Rig SMT `15×` to **`1,571 WUs/hr`** (`19.5×` Stock `16×`, `+103.5%` vs `r3`).
- **Native NVIDIA CUDA PTX (`nvcuda.dll` / `libcuda.so.1`, zero static CUDA linkage):** Dual zero-FMA CUDA 11.5 (`sm_61`/`sm_75`) PTX with `CU_CTX_SCHED_BLOCKING_SYNC` cuts host CPU usage by **`2.0–3.6×`** on `v1.97` (`24.2%` vs `87.8%` OpenCL on GTX 1070; `36.7%` vs `96.9%` on T4; `48.6%` vs `97.7%` on L4) and up to **`16×`** on `v1.96 110k` while delivering **`13.4 s`** solo / **`1,505 WUs/hr`** (`8×` MPS) on A100.
- **Pure CPU SIMD Upgrades (`r3 -> r5`):** Top-down exact-midpoint flat-tree builder, vectorized AVX2 external potential + LMC, AVX2/AVX-512 batched Plummer quadrature, full-packet quadrupole fast path, `eps2_size==2` precompute, and skip-link/quad prefetch boost `16×` throughput by **`+23%` to `+27%` vs `r3`** (`v1.97` `492.5 WUs/hr` / `6.12×` Stock, `v1.96 40k` `2,211/hr` / `3.90×` Stock, `v1.96 110k` `1,687/hr` / `6.59×` Stock; `v1.97` 1T **`54.97 s`**; `i5-1145G7` 4-tier SIMD: `1.32×` SSE2 / `2.34×` AVX2 / `2.79×` AVX-512).
- **Hardening & Usability:** Standalone `--gpu-probe` diagnostic CLI, fail-closed 3-stage OpenCL verification gate (Stage A/B/C + deferred atomic `.hsaco` commit), cooperative BOINC Global Suspend/Quit, and Windows + Linux `feeder_pcores=2` SMT sibling sharing.

> **Important (`v1.97` Checkpoints):** Our `v1.97` `ctx->eps2` checkpoint-segfault fix uses a fork-specific checkpoint binary layout that is not binary-compatible with Stock `v1.97` or upstream PR #253. Always drain queued tasks before installing `app_info.xml` or switching between `v1.97` builds.
>
> **Mixed-Vendor (`NVIDIA + AMD`) `r3 -> r5` Upgrade Note:** Because `r5` enumerates native CUDA and OpenCL devices dynamically (ordering discrete GPUs by FP64 capability/compute units rather than hardcoding vendor order), device indices (`gpu0`, `gpu1`) can change on upgrade. Run `--gpu-probe` and verify any preserved `gpu_slots.cfg` after upgrading.

### Quick Install (Windows x64 BOINC)

1. **Download a kit** from the [Latest Release](https://github.com/DavidSHolder/milkywayathome_client/releases/latest) and extract it:
   - **`milkyway_nbody_win64_ocl_kit.zip`** - Unified Native CUDA PTX + OpenCL FP64 GPU + runtime CPU SIMD (`AVX-512` / `AVX2` / `SSE2` / scalar) + unified `v1.96`/`v1.97` BOINC graphics.
   - **`milkyway_nbody_win64_cpu_kit.zip`** - Pure CPU runtime SIMD only (zero GPU probing) + unified `v1.96`/`v1.97` BOINC graphics.
   - **`milkyway_cross_hw_test_kit.zip`** - Optional standalone benchmark & exact-validation kit (no BOINC changes; extract and run `run_test.bat`).
2. **Drain existing stock tasks first:** In BOINC Manager, set MilkyWay@home to **No new tasks** and let queued stock workunits finish and report (installing `app_info.xml` while stock tasks are queued causes BOINC to discard them). Upgrading from `r3` is an in-place swap.
3. **Exit BOINC completely:** *File -> Exit BOINC* (check **Stop running tasks**).
4. **Run the 1-click installer:** Right-click **`install_ocl.bat`** (or **`install_cpu.bat`** for the Pure CPU kit) inside the extracted folder -> **Run as administrator**. The `r5` installer defaults to installing **both `v1.96` and `v1.97`**, runs `--gpu-probe` to verify active CUDA/OpenCL GPUs before configuring `gpu_slots.cfg`, backs up existing files, preserves any existing `gpu_slots.cfg` on upgrade, and verifies every binary's SHA-256 automatically.
5. **Restart BOINC Manager** and click **Allow new tasks**.
6. **Optional live GPU toggle / multi-GPU / uninstall:**
   - Right-click **`gpu_mode.bat`** -> **Run as administrator** to check status, switch between default crunch, custom multi-GPU slot counts (`gpu0` / `gpu1`; on integrated GPUs like Radeon 680M/780M/890M/Vega, `gpu0=1` is recommended), or gaming / CPU-only mode without restarting BOINC.
   - To uninstall later: exit BOINC, right-click `install_ocl.bat` (or `install_cpu.bat`) -> **Run as administrator**, and pick **Uninstall**.

### Quick Install (Linux x86_64 BOINC, `glibc >= 2.35`)

1. **Download a kit** from the [Latest Release](https://github.com/DavidSHolder/milkywayathome_client/releases/latest) and extract it:
   - **`milkyway_nbody_linux64_ocl_kit.tar.gz`** - Unified Native CUDA PTX (`libcuda.so.1`, driver `>= 495.29.05`) + OpenCL GPU (AMD ROCm / NVIDIA ICD; Mesa `rusticl` auto-skipped to preserve `0.0` FP64 drift) + runtime CPU SIMD (`v1.96` & `v1.97`).
   - **`milkyway_nbody_linux64_cpu_kit.tar.gz`** - Pure CPU runtime SIMD (`v1.96` & `v1.97`, links only `libc.so.6` + `libm.so.6`).
2. **Drain queued tasks and stop BOINC:** `sudo systemctl stop boinc-client`
3. **Install:** `sudo ./install_to_boinc.sh` (runs `--gpu-probe` to verify detected GPUs; for OpenCL/CUDA GPU access, ensure `sudo usermod -aG render,video boinc`).
4. **Start BOINC:** `sudo systemctl start boinc-client` (use `./gpu_mode.sh status|on|off|set <gpu0> [gpu1]` for live no-restart GPU control).

*Note: Prebuilt Windows binaries are unsigned (Windows SmartScreen may prompt on first run). You can verify every archive and executable against `SHA256SUMS.txt` on the release page or compile from source using the exact GPL-3.0 instructions in [`README_OCL.md`](https://github.com/DavidSHolder/milkywayathome_client/blob/v1.96-ocl-simd/README_OCL.md).*

---

# Milkyway@Home Client

[![Linux Build](https://travis-ci.org/Milkyway-at-home/milkywayathome_client.svg?branch=master)](https://travis-ci.org/Milkyway-at-home/milkywayathome_client)
[![MinGW Build](https://travis-ci.org/Milkyway-at-home/milkywayathome_client.svg?branch=travis-xcompile)](https://travis-ci.org/Milkyway-at-home/milkywayathome_client)

> **Note:** CMake version 4.0 and later are **not currently supported**.

---

## Table of Contents

- [N-body](#n-body)
- [Compiling N-body](#instructions-for-compiling-nbody)
- [Running N-body](#running-n-body-options)
- [Input Lua File Dwarf Model Options](#input-lua-file-dwarf-model-options)
- [N-Body CMAKE Flags](#n-body-cmake-flags)
- [Tests](#tests)
- [Separation](#separation)
- [TAO](#tao)
- [Random Notes](#random-notes)

N-body
---
- Simulations are described with Lua input files which can be used
  to produce an arbitrary initial configuration of particles. 

- Number of particles can be indicated in the Lua input file as 
  a total number of bodies where half will be baryons and half 
  will be dark matter particles or as the total number of bodies
  with the number of baryons as an extra parameter  

- Various options are available for applying external potentials
  to a system.

- Graphics can be run separately and attach to existing simulations,
  or can be launched at the same time with the --visualizer argument
  to the main process.

- N-body videos can be produced by using a separate program to
  record OpenGL. A wrapper script that uses this can be used as
  the --visualizer-bin argument to record a video of the
  visualization. An example script is at tools/RecordNBodyVideo.sh

- Consistent N-body results between different systems require crlibm
  and SSE2 (at least on x86, not sure about other architectures)

- Returning nil from makePotential() for N-body will run the
  simulation without an external potential

- Device information is exposed to the workunit through the
  deviceInfo table if it is used.

- **Checkpoint test does not always pass. Do not be concerned with an occasional failure**


Instructions for Compiling Nbody
---
Step 0.  Ensure proper packages are installed

    (For Ubuntu) sudo apt-get install mingw-w64 cmake
    (OpenGL)     sudo apt-get install libglu1-mesa-dev freeglut3-dev mesa-common-dev
    (NCurses)    sudo apt-get install libncurses5-dev libncursesw5-dev
    (OpenSSL)    sudo apt-get install libssl-dev

Step 1.  Download all necessary files (Only need to git submodule if cross compiling with BOINC)
```
git clone https://github.com/Milkyway-at-home/milkywayathome_client.git
cd milkywayathome_client
git submodule update --init --recursive
```
NOTE: If you are running on WSL (Windows Subsystem Linux), you may need to run the following commands
```
git submodule sync
git submodule init
git submodule update
```
Step 2.  Compile Nbody
```
./build_client
```
Step 3.  Run a Nbody Simulation
```
./run_nbody
```

Running N-Body Options
---
The type of run is set by setting one of the following flags to `true`:  
`run`, `run_compare`, `compare_only`, or `get_flag_list`.

### Command-Line Options

| Option | Description |
|--------|-------------|
| `-f`   | Path to input LUA file |
| `-o`   | Path to bodies output file |
| `-z`   | Path to histogram output file |
| `-h`   | Path to histogram input file (used with `run_compare` only) |
| `-e`   | Seed |
| `-n`   | Number of threads to use for simulation |
| `-P`   | Print the percentage of progress of the simulation to standard output |
| `-u`   | Runs the visualizer (may require additional packages and compilation with OpenGL) |
| `-p`   | Simulation paramters list (6, 7, 8, 12, 13 or 14 arguments)

#### `-p` Options

- **Required 6 arguments:**  
  `[1] Forward Time, [2] Time Ratio, [3] Baryon Scale Radius, [4] Radius Ratio, [5] Baryon Mass, [6] Mass Ratio`
- **If 7 arguments:**  
  - If `manual_bodies = true`: `[7] Manual Bodies Input File`  
  - Else: `[7] LMC_mass`
- **If 8 arguments:**  
  `[7] LMC Mass, [8] Manual Bodies Input File`
- **If 12 arguments:**  
  `[7] l, [8] b, [9] r, [10] vx, [11] vy, [12] vz`
- **If 13 arguments:**  
  - If `manual_bodies = true`: `[13] Manual Bodies Input File`  
  - Else: `[13] LMC_mass`
- **If 14 arguments:**  
  `[13] LMC Mass, [14] Manual Bodies Input File`

For the ratio arguments `[4]` and `[6]`, ratios are `baryons/(baryons + dark matter)`.

#### Likelihood Comparison Flags

| Flag | Description |
|------|-------------|
| `-s` | Histogram to input for comparison. Will compare with EMD and cost components by default |
| `-S` | Adds beta dispersion to comparison |
| `-V` | Adds velocity dispersion to comparison |
| `-B` | Adds beta average to comparison |
| `-Q` | Adds line of sight velocity to comparison |
| `-U` | Adds proper motions to comparsion |
| `-L` | Adds momentum to comparison |

---

## Input Lua File Dwarf Model Options

### Double Component Model

- **Plummer:** `{mass, scaleLength}`
- **NFW:** `{mass, scaleLength[, rcut]}`  - input mass is M200 | rcut is an optional cutoff radius; ignored if not set
- **General Hernquist:** `{mass, scaleLength}`
- **Cored:** `{mass, scaleLength, r1, rc[, rcut]}` - input mass is M200 of NFW profile | scaleLength is rs of the NFW profile | rcut is an optional cutoff radius; ignored if not set
- **Single component King** `{mass, scaleLength, W0}` - scaleLength is the model's tidal radius (where density vanishes)
- **Einasto:** `{mass, scaleLength, n},` - n is the Einasto index 

**The double component mixed dwarf code can be used as a single component dwarf generator.** 
To do this set the number of baryons equal to the total number of particles in your `.lua`, set the mass ratio to 1.0 in `run_nbody.sh`, set radius ratio to any number between but not including 0.0 and 1.0.
The parameters used will be that of the baryons. 

King model only works as single component for now since the density and potentials must be solved numerically and the current methods are too computationally expensive to allow double component. A future update will allow double component functionality for this model after it is made more efficient.

### Single Component Model

- **Plummer:** `{nbody, mass, scaleRadius, position, velocity, ignore, prng}`
- **NFW:** `{nbody, mass, rho_0, scaleRadius, position, velocity, ignore, prng}`
- **Hernquist:** `{nbody, mass, radius, a, position, velocity, ignore, prng}`

Only the plummer model is really useful since it can be calculated analytically. 

---

## N-Body CMAKE Flags

| Flag | Values | Description |
|------|--------|-------------|
| `DCMAKE_BUILD_TYPE`      | Debug, Release, RelWithDebInfo, MinSizeRel | Set to `Release` for a normal build. Other options include debugging information. |
| `DNBODY_DEV_OPTIONS`     | ON, OFF | Set to `ON` for developer options. `OFF` to use client-side parameter files. |
| `DNBODY_GL`              | ON, OFF | Builds the visualizer. Requires additional OpenGL packages. |
| `DBOINC_APPLICATION`     | ON, OFF | Cross-compile with BOINC. |
| `DSEPARATION`            | ON, OFF | Option for building the Separation code. Defaults to `OFF`. |
| `DDOUBLEPREC`            | ON, OFF | Enable double-precision floating point calculation. |
| `DNBODY_OPENMP`          | ON, OFF | Build the algorithm single-threaded (`OFF`) or multithreaded (`ON`). |
| `DNBODY_OPENCL`          | ON, OFF | Build with OpenCL libraries to support running N-Body on GPUs. |

## N-Body Units 

- Mass: Structure Mass Units (SMU)
- Distance: kiloparsec (kpc) 
- Time: Gigayear (Gyr)
- Velocity: kpc/Gyr
- Acceleration: kpc/Gyr<sup>2</sup>

Units Choosen such that:
- G = 1 kpc<sup>3</sup> · SMU<sup>-1</sup> · Gyr<sup>-2</sup>

Unit Conversions:
- 1 SMU = 222288.47 M<sub>☉</sub> 
- 1 kpc/Gyr = 0.97789439 km/s

Tests
---
  After building the client run
  ```
  $ ./build_test_env
  ```
  Tests can be run by running:
  ```
  $ make test
  ```
  However this runs all of the tests, which takes forever. You can run
  (from the tests directory) some core functionality tests with:
  ```
  $ make check
  ```
  Other tests  can be run with a certain number of bodies depending on
  how long you want to wait with:
  ```
  $ make test_${n}
  ```
  Currently n = 100, 1024, 10000 are available, but only n = 10000 are used.

  Single tests can be run with:
  ```
  $ ctest -R <Test_Name> 
  ```
  Get a more versbose output with:
  ```
  $ ctest -R <Test_Name> -VV
  ```
  If only 21  tests are running instead of 53 tests, you are missing libraries (check Step 0 for compiling N-body)

  **NOTE**: all `make` and `ctest` commands must be done under the `test_env` directory to work.

  Test results can be seen either in the terminal or under `test_env/Testing/Temporary/LastTest.log`. A consise list of failed test names can be seen under `test_env/Testing/Temporary/LastTestsFailed.log`.

Separation
---
- separation will do a separation after the integration if given an
  output file. There is also an argument to set the random number seed.

TAO
---
TODO: update for latest tao version

- Maximum Likelihood Evaluation Code for running milkyway separation program

- Note: Lua files for TAO searches are different from those used by the separation code.

- The terminal output from this program appears confusing since it mixes the output of each separation run with that of TAO.  Using the linux ">" operator to port output to a file only takes the TAO output, making it much clearer.

To run call:
```
  $ ./TAO <options>

  General required options:
    --separation "<path/to/separation_binary>"
    --stars "<path/to/stars_file>"
    --params "<path/to/search_paramaters_file>"
    --search_type <options>
      search type options:
        de    - differential evolution
        ps    - particle swarm
        snm   - synchronous newton method
        gd    - gradient descent
        cgd   - conjugate gradient descent
        sweep - paramater sweep

  Search Specific Options:
    de:
      optional:
        --population_size <int>         (default:200)
        --maximum_iterations <int>        (default:will run forever - Ctrl-C to kill)
        --maximum_created <int>         (default:will run forever - Ctrl-C to kill)
        --maximum_reported <int>        (default:will run forever - Ctrl-C to kill)
        --parent_scaling_factor <float>     (default:1.0)
        --differential_scaling_factor <float> (default:1.0)
        --crossover_rate <float>        (default:0.5)
        --int_pairs <int>           (default:1)
        --parent_selection <option>       (defualt:best)
          options:
            best
            random
            current-to-best
            current-to-random
        --recombination_selection <option>    (default:binary)
          options:
            binary
            exponential
            sum
            none
    ps:
      optional:
        --population_size <int>       (default:200)
        --maximum_iterations <int>      (default:will run forever - Ctrl-C to kill)
        --maximum_created <int>       (default:will run forever - Ctrl-C to kill)
        --maximum_reported <int>      (default:will run forever - Ctrl-C to kill)
        --inertia <float>         (default:0.75)
        --global_best_weight <float>    (default:1.5)
        --local_best_weight <float>     (default:1.5)
        --initial_velocity_scale <float>  (default:0.25)
    snm:
      required:
        --iterations <int>
      optional:
        --rand <double>     (randomizes the search parameters by +- the given percent)
    gd:
      required:
        --iterations <int>
      optional:
        --loop1_max <int>   (default:300 iterations)
        --loop2_max <int>   (default:300 iterations)
        --nquad <int>     (default:4 iterations for loop 3)
        --tol <double>      (default:1e-6 for tolerance of dstar in loop 3)
        --min_threshold <double_1, double_2, ... , double_n>
                    (default:line search will not quit if the input direction is very small)
        --rand <double>     (randomizes the search parameters by +- the given percent)

    gd:
      required:
        --iterations <int>
        --cgd_reset <int> **roughly speaking this should be the number of paramaters...
      optional:
        --loop1_max <int>   (default:300 iterations)
        --loop2_max <int>   (default:300 iterations)
        --nquad <int>     (default:4 iterations for loop 3)
        --tol <double>      (default:1e-6 for tolerance of dstar in loop 3)
        --min_threshold <double_1, double_2, ... , double_n>
                    (default:line search will not quit if the input direction is very small)
        --rand <double>     (randomizes the search parameters by +- the given percent)
```

Random notes:
---

 - All give usage with --help/-? arguments

make nbody_release and make separation_release will produce release
tarballs if git and xz are installed and found.

- Make sure when building with MSVC to set built to use Multithreaded
  (/MT) for the builds of the various libraries
