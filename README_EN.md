# qe-ascend

**Quantum ESPRESSO 7.3.1 (`pw.x`) plane-wave DFT electronic-structure offload to Ascend 910C Cube Cores.**

[中文 README](README.MD) | [License: MIT](LICENSE)

> This repository provides an experimental Ascend CANN offload library (`libqecann_vloc.so` + custom AscendC `libqecann_scatter.so`) and minimal patch scripts for Quantum ESPRESSO `7.3.1`. Five hot kernels—`vloc_psi_k`, `sum_band_k`, `calbec_k`, `add_vuspsi_k`, and Davidson `cegterg` `ZGEMM`—are offloaded onto dual-die **Ascend 910C (`Ascend910_9362` / `dav-2201`)** Cube Cores via 5D fused block-matrix multiplication (`aclnnMm`) and a custom 40-core AscendC fused zero-fill + UB row-buffered MTE3 G-space scatter kernel, reducing CPU `fftw` calls to **`0`**.

---

## Key Results (Fair Baseline)

All benchmarks compare the patched `pw.x` on **1× Ascend 910C (dual-die, 2×64 GiB HBM)** against an unpatched **`pw_cpu.x` (FFTW3)** on the same **40-core single-socket ARM host** (`CANN 9.0.0`, `QE 7.3.1`).

### 1. Physical Accuracy & Convergence Parity
* **Energy difference (`4 / 16 / 32 / 64 / 128` atoms):** `-2.28` to `-6.0 µeV/atom` (128-atom 5-kernel + AscendC fused scatter + device `|ψ|²` reduction + `aclnnIndexSelect` compact gather: **`-2.28 µeV/atom`**, bitwise identical to host scatter), `fftw` calls = **`0`**.
* **Per-atom forces (16-atom 5-step BFGS `relax`, 240 components):** **`max_{i,α} |F_NPU - F_CPU| = 4.20e-07 Ry/bohr`** (below QE's 6-decimal printing resolution floor of `5e-7`).
* **Stress & pressure:** `|Δσ| < 1e-8 Ry/bohr³`, `|ΔP| < 0.01 kbar`.
* **USPP Metal & Spin-Polarized Magnet:** 32-atom FCC Au USPP metal (`mv` smearing, dual-grid, multi-k) converges in exact 11-iter parity with **`-3.50 µeV/atom`**, **`dEf = +0.0000 meV`**, **`max|ΔF| = 4.52e-6 Ry/bohr`** (all 96 components); 16-atom ferromagnetic BCC Fe (`nspin=2`) matches **`+3.08 µeV/atom`** and exact magnetization **`26.11 / 27.16 μB`** over 100 SCF steps.

### 2. True 40-Core Pure-MPI CPU Baseline & 32-Atom Crossover
A full CPU thread sweep revealed severe OpenMP contention in `pw_cpu.x`: **pure MPI (`OMP=1`)** is dramatically faster than hybrid runs (`4×10 = 173.02s` → `4×4 = 14.97s` → **`32×1 = 2.69s`** on 16 atoms).

![40-Core CPU Thread Sweep](docs/figs/cpu_thread_sweep.svg)

| System | CPU `32×1` *(True Optimum)* | **910C Dual-Die (`4×4`, `OB=8`)** | Speedup vs. `32×1` |
| --- | ---: | ---: | ---: |
| **16 atoms (`bench_c_s16_fs.in`)** `PWSCF` | **`2.69s`** | `4.79s` *(incl. `~1.5s` cold start)* | `0.56×` *(equal-rank `4×1=11.08s` → `2.31×`)* |
| **32 atoms (`bench_c_super32.in`)** `PWSCF` / `electrons` | `9.34s` / `8.06s` | **`8.40s` / `5.63s`** | **`1.11×` / `1.43×`** |
| **64 atoms (`bench_c_super64.in`, 5-kernel)** `PWSCF` / `electrons` / `c_bands` | `24.85s` / `21.66s` / `18.03s` | **`19.66s` / `14.54s` / `8.94s`** | **`1.26×` / `1.49×` / `2.02×`** |
| **128 atoms (`bench_c_super128.in`, 5-kernel + AscendC scatter, 11 iters)** `PWSCF` *(incl. cold start)* | `171.56s` | **`61.32s`** | **`2.80×`** *(Host CPU `-52%`)* |
| **128 atoms (5-kernel + AscendC scatter, 11 iters)** `electrons` / `c_bands` | `153.84s` / `136.55s` | **`44.64s` / `33.15s`** | **`3.45×` / `4.12×`** *(exact 11-iter parity)* |
| **128 atoms** `vloc_psi` / `sum_band` / `calbec` / `add_vuspsi` | `48.45s` / `12.77s` / `12.65s` / `12.39s` | **`12.58s` / `3.54s` / `2.24s` / `2.89s`** | **`3.85×` / `3.61×` / `5.65×` / `4.29×`** |
| **32-atom FCC Au USPP Metal (`bench_au_uspp_metal32.in`, 11 iters)** `PWSCF` / `electrons` / `c_bands` | `53.24s` / `44.96s` / `40.38s` | **`42.36s` / `25.65s` / `20.32s`** | **`1.26×` / `1.75×` / `1.99×`** (`vloc_psi 2.48×`, `sum_band 1.24×`) |
| **16-atom BCC Fe Magnet (`bench_fe_spin16.in`, `nspin=2`, 100 iters)** `PWSCF` / `vloc_psi` | `257.45s` / `88.17s` | **`245.55s` / `51.13s`** | **`1.05×` / `1.72×`** (`M_tot = 26.11 vs 26.11 μB`) |

* **Custom AscendC 40-Core Fused Zero-Fill + UB Row-Buffered MTE3 Scatter (`qecann_scatter.asc`, default `QECANN_COMPACT=3`):** Eliminates both the `1.42 GB` full-grid H2D (`~45–55 ms` with host scatter) and `aclrtMemsetAsync`'s `16.204 ms` SDMA bottleneck (`~87 GB/s`) by fusing 40-core `64 KB` UB `DataCopy` zero-fill (`+0.858 ms`, `~1.65 TB/s` HBM write bandwidth) with UB row-buffered MTE3 scatter (`3.859 ms`) into a single **`4.717 ms`** kernel (**`5.117 ms`** total incl. `23.6 MB` compact H2D, `max_err = 0.0e+00`, **`~50×`** faster than `aclnnScatter` at `QECANN_COMPACT=2`). Cuts `sum_band` by `-23.4%` (`4.62s → 3.54s`), drops Host CPU time by `-52%` (`419s → 201s`), and delivers bitwise-identical `-1468.58780498 Ry` (`-2.28 µeV/atom`).
* **Adaptive Mixed-Precision Davidson (USPP-scoped, zero NC regression):** Testing Au32 USPP metal exposed two real FP32 boundaries in `cegterg` (`sc` overlap Cholesky indefiniteness and residual cancellation below `ethr < 1e-10`). Keeping only the 2 USPP `spsi`+`sc` sites in FP64 and gating `cegterg` offload on `ethr >= 1e-10` (`QECANN_CEGTERG_MIN_ETHR`) for `uspp = .TRUE.` achieves exact 11-iter convergence parity, `max|ΔF| = 4.52e-6 Ry/bohr` across all 96 force components, and `1.99×` `c_bands` speedup on Au32, while keeping NC systems at full 910C speed.
* **64-atom accuracy (`-734.29249061 vs -734.29247304 Ry`, 9 SCF iters):** **`-3.74 µeV/atom`** (isolated `calbec + add_vuspsi` FP32 error is `+2.1e-7 Ry = 0.045 µeV/atom`).
* **Roofline verification (`bench_ct_120.cpp`):** single-die dense `N=120` runs in **`1.355 ms` (`49.6 TFLOPS` FP32)**, outperforming pure-ACL 2D Cooley-Tukey (`32.4–36.1 ms`) by `24×` due to HBM permute traffic.

![32-Atom Crossover & Hotspot Migration](docs/figs/scaling_hotspot.svg)

### 3. Operator Fusion Ladder (`46 → 11` ACL ops)
Packing 3D complex DFT into 5D `[B, D1, D2, 2, D3]` block `aclnnMm` calls (folding the imaginary-part minus sign into `W_blk`) cuts `vloc_psi` from **46 → 11 ACL ops** (`sum_band`: **24 → 6 ops**) and HBM traffic from `~7.3 → ~2.1 GB/call`. OpenMP zero-staging `qecann_vloc_psi_3d_sparse` removes all 5 Fortran staging arrays (`pack/unpack` **`4.5×`** faster).

![16-Atom vloc_psi Optimization Ladder](docs/figs/vloc_opt_ladder.svg)

---

## Quick Start

### 1. Build `libqecann_vloc.so`
```bash
cd qe_bridge/fft && cmake -B build && cmake --build build -j
```

### 2. Patch Quantum ESPRESSO `7.3.1` and Link `pw.x`
All three patch scripts accept the QE root path via CLI argument or `$QE_ROOT`:
```bash
python3 qe_bridge/fft/patch_qe_vloc_sparse.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_sumband.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_zgemm.py /path/to/q-e
# Append to q-e/make.inc LIBS:
# -L/path/to/qe_bridge/fft/build -lqecann_vloc -Wl,-rpath,/path/to/qe_bridge/fft/build -fopenmp
cd /path/to/q-e && make pw -j32
```

### 3. Run Benchmarks
Before patching QE, build an unpatched CPU baseline binary if you want side-by-side comparison (`cd /path/to/q-e && make pw -j32 && cp bin/pw.x bin/pw_cpu.x`). Place the required pseudopotentials (e.g., `C.UPF`) under `pseudo_dir='../../pseudo/'`, then copy the benchmark inputs into `q-e/test-suite/pw_vdw`:
```bash
cd /path/to/q-e/test-suite/pw_vdw
cp /path/to/qe-ascend/qe_bridge/benches/*.in .

# Dual-die Ascend 910C (recommended: 2 ranks/die × OMP=4, OPENBLAS=8)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=8 mpirun --bind-to none -np 4 ../../bin/pw.x -nk 4 -in bench_c_super128.in

# Fair pure-MPI CPU baseline (unpatched pw_cpu.x, 32×1 on 40-core host)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -np 32 ../../bin/pw_cpu.x -nk 4 -in bench_c_super128.in
```

---

## Current Limitations & Roadmap
1. **Multi-species catalysis slabs & long trajectories**: extend beyond verified Au32 USPP metal and Fe16 `nspin=2` to multi-species PAW/USPP catalysis slabs and `≥20`-step `relax` / AIMD.
2. **Fused AscendC 2D Cooley-Tukey kernel** (on-chip UB transpose) for very large grids (`N ≥ 160`), avoiding the HBM permute overhead measured in `bench_ct_120.cpp`.

## License
Code and patch scripts in this repository are released under the [MIT License](LICENSE). Upstream Quantum ESPRESSO `7.3.1` is distributed separately under GPLv2.
