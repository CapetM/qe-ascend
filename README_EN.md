# qe-ascend

**Accelerating Quantum ESPRESSO 7.3.1 (`pw.x`) Plane-Wave DFT on Huawei Ascend 910C**

[中文 README](README.MD) | [License: MIT](LICENSE) | **QE `7.3.1`** · **CANN `9.0.0`** · **Ascend 910C (`dav-2201`)**

`qe-ascend` is a lightweight, non-intrusive Ascend CANN offload library (`libqecann_vloc.so` + custom AscendC `libqecann_scatter.so`) for Quantum ESPRESSO `7.3.1`. With three minimal Python patch scripts, it offloads the five hottest kernels of `pw.x` onto **Ascend 910C Cube Cores and Vector Cores**—without altering QE's physical algorithms—reducing CPU `fftw` calls to **`0`**.

---

## Highlights

- **Real End-to-End Speedup (Fair Baseline):** On a 128-atom graphite supercell (with `rotate_wfc_k` offload), full `PWSCF` wall time (including cold start) reaches `51.45s` vs CPU `171.56s` (**`~3.05×` 10-step normalized** / `3.33×` raw wall), cutting `wfcinit` from `14.83s` to **`7.88s`** (Host CPU `-84.9%`) and total Host CPU time by **`-66%`**.
- **Scientific Accuracy Across Physics Regimes:** Validated on insulators/semimetals, **ultrasoft pseudopotential (USPP) heavy metals (Au32)**, **multi-species catalysis slabs (Rh(111)+N 10-step BFGS relax)**, and **spin-polarized ferromagnets (Fe16, `nspin=2`)**. Total energy matches within **`-6.0` to `+3.08 µeV/atom`**, per-atom forces within **`4.2×10⁻⁷` to `4.5×10⁻⁶ Ry/bohr`**, with exact Fermi level and magnetization parity.
- **Custom 40-Core AscendC Fused Scatter:** `qecann_scatter.asc` fuses 40-core `64 KB` UB burst zero-fill with UB row-buffered MTE3 scatter into a single kernel, bypassing both `aclnnScatter` (`~250 ms`) and `aclrtMemsetAsync` (`16.2 ms`) to hit **`5.12 ms` total** (incl. compact H2D, `max_err = 0.0`).
- **Safe Fallback & Zero MPI Hang Risk:** Built-in guards for non-collinear `nspin=4`, atomic multi-tile commit, and automatic CPU fallback on any unsupported shape or runtime error.

---

## How It Works

```mermaid
flowchart LR
    QE["Quantum ESPRESSO 7.3.1 (pw.x)"] --> P1["vloc_psi_k / sum_band_k"]
    QE --> P2["calbec_k / add_vuspsi_k / cegterg"]
    P1 --> S["Custom 40-Core AscendC Fused Zero + UB Row Scatter\n(libqecann_scatter.so, 60x compact H2D)"]
    S --> C1["5D Block-MatMul 3D FFT\n(Cube Core aclnnMm, 46 -> 11 ops)"]
    C1 --> G["aclnnIndexSelect Compact Gather\n/ Device |psi|^2 Reduction (60x compact D2H)"]
    P2 --> C2["128-bit vkb Hash Cache + Split-Real ZGEMM\n(USPP-Scoped Adaptive Mixed Precision)"]
    G --> OUT["Write Back to Fortran\n(Safe Automatic CPU Fallback)"]
    C2 --> OUT
```

1. **3D FFT on Cube Cores (`46 → 11` ops):** Packs 3D complex DFT into 5D `[B, D1, D2, 2, D3]` block `aclnnMm` calls (folding the imaginary-part minus sign into `W_blk`), cutting `vloc_psi` from 46 to **11 ACL ops**, `sum_band` from 24 to **6 ops**, and HBM traffic by `3.5×`.
2. **Bidirectional `60×` Compact G-Space Transfer:** Input H2D sends only active G-vectors (`23.6 MB` vs `1.42 GB`) and scatters on-device via our custom 40-core AscendC kernel; output D2H uses `aclnnIndexSelect` in `vloc_psi` and on-device `|ψ|²` weighted reduction in `sum_band` (`8.8 MB` vs `1.42 GB`).
3. **USPP-Scoped Adaptive Mixed-Precision Davidson:** Keeps only the 2 USPP `spsi`/`sc` overlap sites in FP64 and gates `cegterg` offload on `ethr >= 1e-10` when `uspp = .TRUE.`, achieving exact 11-iteration parity on Au32 with zero overhead on norm-conserving (NC) systems.

---

## Headline Benchmarks

> **Testbed & Fair Baseline:** All benchmarks compare patched `pw.x` on **1× Ascend 910C (dual-die, 2×64 GiB HBM, CANN `9.0.0`; `-np 4 × OMP=4, OPENBLAS=8`, utilizing up to 32 host CPU threads for non-offloaded steps and BLAS)** against unpatched **`pw_cpu.x` (FFTW3)** on the same **40-core single-socket ARM host (240 GiB RAM)** running its **true pure-MPI optimum (`32×1`)**. Norm-conserving (NC) systems deliver **`1.40×–2.80×`** out of the box; USPP defaults to `QECANN_PROFILE=safe` (`1.00×`), while single-point SCF can select `QECANN_PROFILE=fast` (`1.02×–1.26×`).

| System | Grid & Physics | CPU `32×1` *(Optimum)* | **910C Dual-Die (`4×4`)** | **End-to-End Speedup** | **Key Kernel Speedups** | **Accuracy (Energy / Force / Mag)** |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **16-atom Graphite** (`bench_c_s16_fs.in`) | `45×45×60`, Force+Stress | `2.69 s` | `4.79 s` *(incl. cold start)* | `0.56×` *(equal-rank `2.31×`)* | `vloc_psi` steady `8.72 ms` | `-5.9 µeV/atom`, `max\|ΔF\| = 4.2e-7` |
| **32-atom Graphite** (`bench_c_super32.in`) | `45×45×120`, NC | `9.34 s` | **`6.67 s`** | **`1.40×`** | `DataCopyPad` unaligned rows `≤1e-6 Ry` parity | `-4.6 µeV/atom` *(crossover)* |
| **64-atom Graphite** (`bench_c_super64.in`) | `96×96×60`, NC | `24.85 s` | **`19.66 s`** | **`1.26×`** | `electrons 1.49×`, `c_bands 2.02×` | `-3.74 µeV/atom` (9-iter parity) |
| **128-atom Graphite** (`bench_c_super128.in`) | `96×96×120`, 512 e⁻ | `171.56 s` *(11 iters)* | **`51.45 s`** *(10 iters, incl. `rotate_wfc_k`)* | **`3.05×`** *(10-step norm.; raw `3.33×`)* | `wfcinit 14.83→7.88s`, `electrons 3.38×/iter`, `sum_band 3.65×/call` | **`-2.80 µeV/atom`** *(prior 5-kernel 61.32s / 2.80×)* |
| **32-atom FCC Au** (`bench_au_uspp_metal32.in`) | **USPP Metal** + MV smearing | `53.24 s` | **`42.36 s`** *(measured with single-point SCF `MIN_ETHR=1e-10`)* | **`1.26×`** | `electrons 1.75×`, `c_bands 1.99×`, `vloc_psi 2.48×` | `-3.50 µeV/atom`, `dEf = 0.0 meV`, `max\|ΔF\| = 4.52e-6` |
| **16-atom BCC Fe** (`bench_fe_spin16.in`) | **`nspin=2` Magnet**, 100 iters | `257.45 s` | **`245.55 s`** | **`1.05×`** | `vloc_psi 1.72×` (~7,000 calls, zero drift) | `+3.08 µeV/atom`, `26.11 / 27.16 μB` exact |
| **Rh(111)+N Catalysis Slab** (`bench_rh_n_slab_relax.in`) | **Multi-species USPP Slab**, 10-step BFGS (`45×45×144`) | `364.52 s` | `555.11 s` *(small grid + USPP FP64 guard)* | `0.66×` *(crossover bound)* | `9,568` AscendC scatter calls, zero crashes | **`+0.08 µeV/atom`**, `Δ\|F\| = 3.0e-6` *(10-step cum.)* |
| **Rh(111)-p(3×3)+N** (`bench_rh3x3_n_slab.in`) | **37-atom USPP Slab**, 545 e⁻, 4 IBZ k-pts | `258.85 s` | **`253.25 s`** *(default safe `258.76s`)* | **`1.02×`** *(default `1.00×`)* | `add_vuspsi 5.16×`, `calbec 4.06×`, `c_bands 1.20×` | **`0.00 µeV/atom`** *(8-decimal print match)*, `Total force` exact |
| **85-atom Ru-PbBiO2Cl** (`bench_ru_pbbio2cl_scf.in`) | **USPP + `nspin=2` + DFT-D3 + dipfield**, 808 e⁻, `120×216×256` | TBD | **`18m 40.57s`** *(`fast`; `safe` `24m 54.59s`)* | `fast` vs `safe` **`1.33×`** *(`-25%`)* | `calbec 8.33×` *(CPU `-93.3%`)*, `cegterg 1.71×`, `h_psi 99.54s` | `fast` vs `safe`: **`-0.53 µeV/atom`**, `Δ\|F\| = 3.0e-6`, `2.00 / 2.15 μB` exact |

![32-Atom Crossover & Hotspot Migration](docs/figs/scaling_hotspot.svg)

---

## Quick Start

### 1. Prerequisites
- Ascend 910C (`Ascend910_9362` / `dav-2201`) with CANN `9.0.0` (`source set_env.sh`)
- `cmake >= 3.16`, `g++` (`-fopenmp`), `bisheng` (bundled with CANN), `gfortran`, `OpenMPI`, `FFTW3`, `OpenBLAS`
- Quantum ESPRESSO `7.3.1` source tree and pseudopotentials under `q-e/pseudo/` (LDA/PZ: `C.UPF`, `Au.pz-rrkjus_aewfc.UPF`, `Fe.pz-n-nc.UPF`; GGA/PBE: `Rh.pbe-rrkjus_lb.UPF`, `N-PBE.upf`)

### 2. Build the Offload Libraries
```bash
cd qe_bridge/fft
cmake -S . -B build && cmake --build build -j
# Override target NPU arch if needed: -DQECANN_NPU_ARCH=dav-2201
```
> If `bisheng` is unavailable, CMake emits a warning and skips `libqecann_scatter.so`; runtime automatically falls back to `QECANN_COMPACT=1`.

### 3. Patch QE 7.3.1 & Build `pw.x`
> To keep a fair CPU baseline, build and save an unpatched binary first: `cd /path/to/q-e && make pw -j32 && cp bin/pw.x bin/pw_cpu.x`.

```bash
python3 qe_bridge/fft/patch_qe_vloc_sparse.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_sumband.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_zgemm.py /path/to/q-e

# Append to /path/to/q-e/make.inc LIBS:
# -L/path/to/qe-ascend/qe_bridge/fft/build -lqecann_vloc -Wl,-rpath,/path/to/qe-ascend/qe_bridge/fft/build -fopenmp

cd /path/to/q-e && make pw -j32
```

### 4. One-Command Repro & Manual Benchmarks
```bash
# Option A: Automated build & accuracy gate harness (recommended)
./repro.sh build && ./repro.sh smoke && ./repro.sh full

# Option B: Run a single benchmark manually
cd /path/to/q-e/test-suite/pw_vdw
cp /path/to/qe-ascend/qe_bridge/benches/*.in .

# Dual-die Ascend 910C (recommended: 2 ranks/die × OMP=4, OPENBLAS=8)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=8 \
  mpirun --bind-to none -np 4 ../../bin/pw.x -nk 4 -in bench_c_super128.in

# Fair pure-MPI CPU baseline (32×1 optimum on 40-core host)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  mpirun -np 32 ../../bin/pw_cpu.x -nk 4 -in bench_c_super128.in
```

---

## Runtime Configuration

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `QECANN_COMPACT` | `3` | G-space transfer mode: `0`=full-grid H2D/D2H, `1`=host scatter + device `aclnnIndexSelect` gather, `2`=`aclnnScatter` + gather (ablation), **`3`=40-core AscendC fused zero+scatter + device gather** |
| `QECANN_MAX_BATCH` | `160` | Max bands per NPU tile on large grids (`n3d > 200,000`), preventing multi-GB pinned allocations during `wfcinit` |
| `QECANN_PROFILE` | `safe` | Preset profile: `safe` (default: USPP `calbec`/`cegterg` stay in FP64, `vloc_min_ethr=1e-11`) or `fast` (`calbec`/`cegterg` lowered to `1e-10` for single-point SCF); explicit `MIN_ETHR` overrides always win |
| `QECANN_VLOC_MIN_ETHR` | `1e-11` | Ultra-tight CPU FP64 safety fallback threshold for USPP `vloc_psi` / `add_vuspsi` (NC always runs on 910C) |
| `QECANN_CALBEC_MIN_ETHR` / `QECANN_CEGTERG_MIN_ETHR` | `0.5` | Keeps USPP `calbec_k` (`S\|ψ⟩`) and `cegterg` rotations in FP64 under `safe` (`1e-10` under `fast`); NC always runs on 910C |
| `QECANN_ZGEMM` | `1` | Set to `0` to disable `calbec`/`add_vuspsi`/`cegterg` offload while keeping FFT offload active |
| `QECANN_DEV_ID` | Auto | Explicit device ID override; defaults to local MPI rank (`OMPI`/`MPI`/`SLURM`/`PMI`) modulo device count |
| `QECANN_VLOC_VERBOSE` | `0` | Set to `1` to log per-call `vloc_psi` timings |

---

## Detailed Benchmarks & Ablations

<details>
<summary><strong>1. 128-Atom Per-Kernel Breakdown (bench_c_super128.in, incl. rotate_wfc_k offload)</strong></summary>

| Metric | CPU `32×1` *(11 iters)* | 910C 5-Kernel (`v0.5.0`, 11 iters) | **910C 6-Kernel (`+rotate_wfc_k`, 10 iters)** | Normalized Speedup (Raw in parens) |
| :--- | ---: | ---: | ---: | :--- |
| `! total energy` | `-1468.58778355 Ry` | `-1468.58780498 Ry` | **`-1468.58780988 Ry`** | **`-2.80 µeV/atom`** (`v0.5.0` `-2.28 µeV/atom` bitwise exact to host scatter) |
| **`PWSCF`** WALL *(incl. cold start)* | `171.56 s` | `61.32 s` (`2.80×`) | **`51.45 s`** | **`~3.05×`** *(10-step norm.; raw `3.33×`, Host CPU `419s→141.1s`)* |
| **`init_run`** WALL | `17.08 s` | `16.23 s` | **`9.31 s`** | **`1.83×`** (Host CPU `64.23s → 13.21s`, **`-79.4%`**) |
| **`wfcinit`** WALL | — | `14.83 s` | **`7.88 s`** | **`-46.9%`** vs `v0.5.0` (Host CPU `60.40s → 9.12s`, **`-84.9%`**) |
| **`electrons`** WALL | `153.84 s` *(13.99s/iter)* | `44.64 s` (`3.45×`) | **`41.34 s`** *(4.13s/iter)* | **`3.38×`/iter** *(raw `3.72×`)* |
| **`c_bands`** WALL | `136.55 s` *(12.41s/iter)* | `33.15 s` (`4.12×`) | **`30.64 s`** *(3.06s/iter)* | **`4.05×`/iter** *(raw `4.46×`)* |
| **`vloc_psi`** WALL | `48.45 s` *(67 calls)* | `12.58 s` *(70 calls)* | **`11.35 s`** *(67 calls)* | **`4.27×`** *(exact 67 calls)* |
| **`sum_band`** WALL | `12.77 s` *(11 calls, 1.16s)* | `3.54 s` *(11 calls)* | **`3.18 s`** *(10 calls, 0.32s)* | **`3.65×`/call** *(raw `4.02×`)* |
| **`cdiaghg`** WALL | `15.10 s` *(69 calls)* | `6.63 s` *(69 calls)* | **`6.47 s`** *(66 calls)* | **`2.23×`/call** *(raw `2.33×`)* |

</details>

<details>
<summary><strong>2. G-Space Scatter Ablation & D3=45 DataCopyPad Verification</strong></summary>

Microbenchmark on 128-atom batch shape (`B=160, 96×96×120 = 1.42 GB, n=18,400, 1,840 active rows`):

| Method | Measured Latency | Speedup | Key Finding |
| :--- | ---: | ---: | :--- |
| `QECANN_COMPACT=2` (`aclnnScatter`) | `~200–250 ms` | `0.2×` | Severe Vector-Core scalar scatter bottleneck on `[160, 2.21M]` |
| `QECANN_COMPACT=1` (Host scatter + 1.42 GB H2D) | `~45–55 ms` | `1.0×` | Bound by host zero-fill, random scatter, and PCIe bandwidth |
| `aclrtMemsetAsync` (1.42 GB) + UB Row Scatter | `20.442 ms` | `2.4×` | `aclrtMemsetAsync` runs on SDMA at ~87 GB/s (`16.204 ms`); UB row scatter is only `3.859 ms` (vs `6.738 ms` direct GM scalar) |
| **`QECANN_COMPACT=3` (40-Core Fused Zero + UB Row Scatter)** | **`5.117 ms`** | **`~10×`** | 40-core `64 KB` UB zero-fill adds only `+0.858 ms` (~1.65 TB/s HBM write); `4.717 ms` kernel + `0.378 ms` H2D, **`max_err = 0.0e+00`** on `0x3F`-filled buffer |

- **Unaligned `DataCopyPad` Verification (`bench_c_super32.in`, `D3=45`, `2*D3=90`):** Matches within `≤ 1e-6 Ry` (accounting for OpenMP reduction order) between `QECANN_COMPACT=1` (`6.73s`) and `QECANN_COMPACT=3` (`6.67s`), with `avg_copy_ms` dropping from `2.03–2.50 ms` to `1.10–1.55 ms`.

</details>

<details>
<summary><strong>3. Operator Fusion Ladder, 40-Core CPU Thread Sweep & Roofline Notes</strong></summary>

![16-Atom vloc_psi Optimization Ladder](docs/figs/vloc_opt_ladder.svg)

![40-Core CPU Thread Sweep](docs/figs/cpu_thread_sweep.svg)

- **CPU Thread Sweep (`bench_c_s16_fs.in`):** `4×10` (`173.02s`) → `4×4` (`14.97s`) → `8×1` (`6.99s`) → `16×1` (`4.11s`) → **`32×1` (`2.69s` optimum)** → `40×1` (`3.35s`).
- **Cooley-Tukey Roofline Proof (`qecann_fft_ct.asc` vs `aclnnMm`, `M = 262,144` rows):** Our 40-core on-chip UB-fused AscendC 2D Cooley-Tukey kernel achieves `10⁻⁶–10⁻⁵` accuracy, but Cube Core dense `aclnnMm` outperforms Vector-Core UB-CT by **`61×`–`300×`** across `N = 120..360` (`N=120`: `0.618 ms vs 184.8 ms`; `N=240`: `2.976 ms vs 320.9 ms`; `N=360`: `8.420 ms vs 515.4 ms`). Dense Cube Core `aclnnMm` therefore remains optimal for all practical DFT grids (`N ≤ 360`).
- **Small-Grid USPP Relax Crossover (`Rh(111)+N`, 10-step BFGS):** Tightening `QECANN_VLOC_MIN_ETHR` from `1e-8` to `1e-11` cuts `vloc_psi` from `481.4s` to `198.6s` (`14m 03s → 9m 15s`, `-34%` wall time) with `+0.08 µeV/atom` accuracy; because `45×45×144` (0.29M points) is compact and the USPP `calbec`/`cegterg` FP64 guard runs on 4 MPI ranks (`0.66×` vs 32-rank CPU `6m 05s`), this cleanly delineates the 910C acceleration crossover (`≥ 64³` / `~1M`-point grids such as 128-atom graphite at `2.80×`).
- **16-atom 5-step BFGS `relax` (240 force components):** `max|ΔF| = 4.20e-07 Ry/bohr` (below QE's `5e-7` print floor), `|Δσ| < 1e-8 Ry/bohr³`, `|ΔP| < 0.01 kbar`.

</details>

---

## Roadmap

- [x] Five-kernel Cube Core offload (`vloc_psi`, `sum_band`, `calbec`, `add_vuspsi`, `cegterg ZGEMM`)
- [x] USPP metal (Au32) adaptive mixed-precision Davidson & `nspin=2` ferromagnet (Fe16) validation
- [x] Custom 40-core AscendC fused zero-fill + UB row-buffered MTE3 G-space scatter (`QECANN_COMPACT=3`) + `D3=45` `DataCopyPad` parity
- [x] Multi-species USPP catalysis slab (`Rh(111)+N` 10-step BFGS relax, `+0.08 µeV/atom`, zero crashes + crossover bound)
- [x] On-chip UB fused AscendC 2D Cooley-Tukey FFT (`qecann_fft_ct.asc`) Roofline proof (`aclnnMm` wins `61×–300×` up to `N=360`)
- [x] One-command `repro.sh` build & accuracy gate harness (`build` / `smoke` / `full`)

## License

Code, AscendC kernels, and patch scripts in this repository are released under the [MIT License](LICENSE). Upstream Quantum ESPRESSO `7.3.1` is distributed separately under GPLv2.
