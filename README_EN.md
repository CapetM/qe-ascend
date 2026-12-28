# qe-ascend

**Quantum ESPRESSO 7.3.1 (`pw.x`) plane-wave DFT electronic-structure offload to Ascend 910C Cube Cores.**

[中文 README](README.MD) | [License: MIT](LICENSE)

> This repository provides an experimental Ascend CANN offload library (`libqecann_vloc.so`) and minimal patch scripts for Quantum ESPRESSO `7.3.1`. Five hot kernels—`vloc_psi_k`, `sum_band_k`, `calbec_k`, `add_vuspsi_k`, and Davidson `cegterg` `ZGEMM`—are offloaded onto dual-die **Ascend 910C (`Ascend910_9362` / `dav-2201`)** Cube Cores via 5D fused block-matrix multiplication (`aclnnMm`), reducing CPU `fftw` calls to **`0`**.

---

## Key Results (Fair Baseline)

All benchmarks compare the patched `pw.x` on **1× Ascend 910C (dual-die, 2×64 GiB HBM)** against an unpatched **`pw_cpu.x` (FFTW3)** on the same **40-core single-socket ARM host** (`CANN 9.0.0`, `QE 7.3.1`).

### 1. Physical Accuracy & Convergence Parity
* **Energy difference (`4 / 16 / 32 / 64 / 128` atoms):** `-2.06` to `-6.0 µeV/atom` (128-atom 5-kernel: **`-2.06 µeV/atom`**), `fftw` calls = **`0`**.
* **Per-atom forces (16-atom 5-step BFGS `relax`, 240 components):** **`max_{i,α} |F_NPU - F_CPU| = 4.20e-07 Ry/bohr`** (below QE's 6-decimal printing resolution floor of `5e-7`).
* **Stress & pressure:** `|Δσ| < 1e-8 Ry/bohr³`, `|ΔP| < 0.01 kbar`.

### 2. True 40-Core Pure-MPI CPU Baseline & 32-Atom Crossover
A full CPU thread sweep revealed severe OpenMP contention in `pw_cpu.x`: **pure MPI (`OMP=1`)** is dramatically faster than hybrid runs (`4×10 = 173.02s` → `4×4 = 14.97s` → **`32×1 = 2.69s`** on 16 atoms).

![40-Core CPU Thread Sweep](docs/figs/cpu_thread_sweep.svg)

| System | CPU `32×1` *(True Optimum)* | **910C Dual-Die (`4×4`, `OB=8`)** | Speedup vs. `32×1` |
| --- | ---: | ---: | ---: |
| **16 atoms (`bench_c_s16_fs.in`)** `PWSCF` | **`2.69s`** | `4.79s` *(incl. `~1.5s` cold start)* | `0.56×` *(equal-rank `4×1=11.08s` → `2.31×`)* |
| **32 atoms (`bench_c_super32.in`)** `PWSCF` / `electrons` | `9.34s` / `8.06s` | **`8.40s` / `5.63s`** | **`1.11×` / `1.43×`** |
| **64 atoms (`bench_c_super64.in`, 5-kernel)** `PWSCF` / `electrons` / `c_bands` | `24.85s` / `21.66s` / `18.03s` | **`19.66s` / `14.54s` / `8.94s`** | **`1.26×` / `1.49×` / `2.02×`** |
| **128 atoms (`bench_c_super128.in`, 5-kernel)** `PWSCF` *(incl. cold start)* | `171.56s` | **`63.17s`** | **`2.72×`** |
| **128 atoms (5-kernel)** `electrons` / `c_bands` | `153.84s` / `136.55s` | **`46.29s` / `32.34s`** | **`3.32×` / `4.22×`** *(per-iter: `3.02×` / `3.84×`)* |
| **128 atoms (5-kernel)** `vloc_psi` / `add_vuspsi` / `calbec` / `sum_band` | `48.45s` / `12.39s` / `12.65s` / `12.77s` | **`15.01s` / `2.02s` / `1.46s` / `6.70s`** | **`3.23×` / `6.13×` / `8.66×` / `1.91×`** |

* **128-atom accuracy (`-1468.58780293 vs -1468.58778355 Ry`):** **`-2.06 µeV/atom`** (`vkb` HBM cache hit rate **`97.6%`**; split-real zero-copy transposed `cegterg` `ZGEMM` + zero-staging `sum_band` skipping empty bands).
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
cd qe_bridge/fft && mkdir -p build
g++ -O3 -shared -fPIC -fopenmp qecann_vloc.cpp -o build/libqecann_vloc.so \
  -I$ASCEND_HOME_PATH/include \
  -L$ASCEND_HOME_PATH/lib64 \
  -lascendcl -lnnopbase -lopapi -Wl,-rpath,$ASCEND_HOME_PATH/lib64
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
Place a carbon pseudopotential named `C.UPF` (e.g., from SSSP / PSlibrary) under `pseudo_dir='../../pseudo/'`:
```bash
# Dual-die Ascend 910C (recommended: 2 ranks/die × OMP=4)
OMP_NUM_THREADS=4 mpirun -np 4 ./bin/pw.x -nk 4 -in qe_bridge/benches/bench_c_super32.in

# Fair pure-MPI CPU baseline (unpatched pw_cpu.x)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -np 32 ./bin/pw_cpu.x -nk 8 -in qe_bridge/benches/bench_c_super32.in
```

---

## Current Limitations & Roadmap
1. **Fused AscendC 2D Cooley-Tukey kernel** (on-chip UB transpose) for very large grids (`N ≥ 160`), avoiding the HBM permute overhead measured in `bench_ct_120.cpp`.
2. **Subspace eigensolver (`cdiaghg`) & charge-mixing** offload to further reduce the remaining CPU fraction inside `electrons`.
3. **100–200+ atom real-world systems** (catalysis slabs, multi-step `relax` / AIMD) to characterize HBM scaling up to `2×64 GiB`.

## License
Code and patch scripts in this repository are released under the [MIT License](LICENSE). Upstream Quantum ESPRESSO `7.3.1` is distributed separately under GPLv2.
