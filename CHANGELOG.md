# Changelog

All notable changes to `qe-ascend` are documented in this file.

## [v0.5.0] - 2026-12-28

### Added
- **Custom 40-Core AscendC Fused Zero-Fill + UB Row-Buffered MTE3 Scatter (`qe_bridge/fft/qecann_scatter.asc`, `QECANN_COMPACT=3`)**:
  - Replaces slow `aclnnScatter` (`~200–250 ms`) and SDMA `aclrtMemsetAsync` (`16.204 ms`, `~87 GB/s`) with a single fused 40-core UB `64 KB` burst zero-fill (`+0.858 ms`, `~1.65 TB/s`) + UB row-buffered MTE3 scatter kernel (`4.717 ms` kernel / **`5.117 ms` total** incl. `23.6 MB` compact H2D, `max_err = 0.0e+00` on `0x3F`-filled buffers).
  - Supports unaligned `D3` grids via `DataCopyPad` (verified on `D3=45` `bench_c_super32.in`, `PWSCF 6.67s = 1.40×` vs 32-core CPU).
  - Dynamically loaded via `dladdr` + `dlopen` (`libqecann_scatter.so`) with automatic fallback to `QECANN_COMPACT=1` when `bisheng` is unavailable.
- **On-Chip UB Fused 40-Core AscendC 2D Cooley-Tukey FFT Roofline Benchmark (`qe_bridge/fft/qecann_fft_ct.asc`)**:
  - Empirically proves Cube Core dense `aclnnMm` outperforms Vector Core UB-CT by **`61×`–`300×`** across `N = 120..360` (`M = 262,144` rows: `0.618 ms vs 184.8 ms` at `N=120`, `8.420 ms vs 515.4 ms` at `N=360`), justifying retaining dense Cube Core `aclnnMm` for all practical DFT grids (`N ≤ 360`).
- **Multi-Species USPP Catalysis Slab Benchmarks**:
  - `bench_rh_n_slab_relax.in`: `Rh(111)-p(2×2)+N` (17 atoms, 10-step BFGS relax, `45×45×144`), verified zero-crash with **`+0.08 µeV/atom`** and `Δ|F| = 3.0×10⁻⁶ Ry/bohr` vs 32-core CPU (`9,568` AscendC scatter calls; `555.11s` vs `364.52s = 0.66×`, delineating the small-grid crossover).
  - `bench_rh3x3_n_slab.in`: `Rh(111)-p(3×3)+N` (37 atoms, 545 e⁻, 4 IBZ k-pts, forces), **`0.00 µeV/atom`** (8-decimal print match) in default safe mode (`258.76s = 1.00×`) and **`1.02×`** (`253.25s`, `add_vuspsi 5.16×`, `calbec 4.06×`, `c_bands 1.20×`) in `1e-10` SCF mode.
- **Automated Build & Accuracy Gate Harness (`repro.sh`)**:
  - Supports `./repro.sh build`, `./repro.sh smoke` (`D3=45` `DataCopyPad` parity within `1e-6 Ry`, `fftw=0`, `asc_scat_calls > 0`), and `./repro.sh full` (128-atom graphite, Au32 USPP, `Rh(111)+N` slab relax, and `Rh(111)-p(3×3)+N` slab with explicit energy/force/`fftw` gates).

### Fixed & Hardened
- **USPP Multi-Step BFGS Mixed-Precision Guards (`qecann_vloc.cpp`, `patch_qe_zgemm.py`)**:
  - Kept all `spsi` overlap-vector ZGEMM sites (both `sc` and `spsi` rotations) in exact FP64 inside `cegterg.f90` and added `qzeth(1.0d0)` reset before `stop_clock` plus standalone, labeled, and single-line `IF (...) RETURN` paths.
  - Added `QECANN_VLOC_MIN_ETHR` (default `1e-11`) and `QECANN_CALBEC_MIN_ETHR` / `QECANN_CEGTERG_MIN_ETHR` (default `0.5` for USPP safety; NC always passes `ethr=1.0` and stays 100% on 910C).
- **Scatter & Memory Safety (`v0.4.1` hardening)**:
  - Enforced 32B GM alignment (`srcStride = align8(2*n)`), `blkPerBand % 8 == 0` triple guard, `D3 <= 4088` UB bound, and accurate `asc_scat_calls` telemetry.
- **Documentation**: Rewrote `README.MD` and `README_EN.md` with Mermaid architecture diagram, unified 8-system headline benchmark table, runtime configuration table, and collapsible engineering ablations.

## [v0.4.0] - 2026-12-27
- Added five-kernel Ascend 910C offload (`vloc_psi`, `sum_band`, `calbec_k`, `add_vuspsi_k`, `cegterg ZGEMM`) with 128-bit `vkb` hash cache (`97.7%` hit rate) and 5D block-MatMul 3D FFT (`46 → 11` ACL ops).
- Verified 128-atom graphite **`2.80×`** end-to-end (`PWSCF 61.32s vs 171.56s`, `electrons 3.45×`, `c_bands 4.12×`, `-2.28 µeV/atom`), 32-atom FCC Au USPP **`1.26×`** (`-3.50 µeV/atom`, `max|ΔF| = 4.52e-6`), and 16-atom BCC Fe `nspin=2` ferromagnet **`1.05×`**.
