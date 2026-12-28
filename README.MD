# qe-ascend: Quantum ESPRESSO 7.3.1 × Ascend 910C 电子结构 Cube Core 卸载

[English README](README_EN.md) | [License: MIT](LICENSE)

**更新日期：** 2026-12-28  
**目标平台：** Ascend 910C（`Ascend910_9362` / `dav-2201`，双 Die，各 `64 GiB HBM`；Host：`40` 单线程物理核 / 1 socket / 1 NUMA，`240 GiB` RAM，CANN `9.0.0`）  
**软件栈：** Quantum ESPRESSO `7.3.1`（`pw.x`）+ `libqecann_vloc.so` + `libqecann_scatter.so`（五算子 Cube Core 卸载 + 定制 AscendC 40 核融合清零/G 空间散射）

---

## 0. 核心结论（公平基线口径）

* **精度与收敛门禁（全量通过）**
  * 16 原子 5 步 BFGS `relax`（`bench_c_s16_relax.in`，240 个力分量）逐原子力最大偏差 **`max_{i,α} |F_NPU - F_CPU| = 4.20e-07 Ry/bohr`**（低于 `pw.x` 6 位小数打印分辨率 `5e-7`）；应力 `|Δσ| < 1e-8 Ry/bohr³`，压强 `|ΔP| < 0.01 kbar`。
  * `4 / 16 / 32 / 64 / 128` 原子总能量差稳定收敛在 **`-2.28 ~ -6.0 µeV/atom`**（128 原子五算子 + AscendC 融合散射 + 设备端 `|ψ|²` 规约 + `aclnnIndexSelect` 紧凑 gather **`-2.28 µeV/atom`**，与 Host 散射逐位一致），`fftw` 调用归零。
  * **通用物理场景（USPP 金属 & 自旋极化磁性）**：32 原子 FCC Au USPP 金属（352 e⁻、MV smearing、双网格、多 k 点）经自适应混合精度 Davidson 收敛与 CPU 同为 11 步，**`ΔE = -3.50 µeV/atom`、`dEf = +0.0000 meV`、`max|ΔF| = 4.52e-6 Ry/bohr`**（96 个力分量）；16 原子 `nspin=2` 铁磁 BCC Fe 跑满 100 步 SCF 零漂移，**`ΔE = +3.08 µeV/atom`**，总/绝对磁矩 **`26.11 / 27.16 μB`** 与 CPU 完全一致。
* **真实 40 核纯 MPI CPU 天花板 vs 910C（16 → 32 → 64 → 128 原子演进）**
  * 在 `40` 单线程物理核上，纯 MPI（`OMP=1`）远快于混合 OpenMP（16 原子 `4×10 = 173.02s` → `4×4 = 14.97s` → **`32×1 = 2.69s`**）。
  * **16 原子（`bench_c_s16_fs.in`）**：`4×4` 910C（`4.79s` 含 `~1.5s` 冷启动）慢于 `32×1` CPU（`2.69s`），同 rank（`4×1 = 11.08s`）下 **`2.31×`**。
  * **32 原子（`bench_c_super32.in`）**：`4×4` 910C（`OPENBLAS=8`，`8.40s` 含冷启动）正式反超 `32×1` CPU（`9.34s`，**`1.11×` `PWSCF`**），`electrons` **`1.43×`（`5.63s vs 8.06s`）**。
  * **64 原子（`bench_c_super64.in`，五算子全卸载 + `QECANN_MAX_BATCH=160`）**：对比 `32×1` 最优 CPU，**`c_bands` `2.02×`（`8.94s vs 18.03s`）**、**`electrons` `1.49×`（`14.54s vs 21.66s`）**、**`PWSCF` 含冷启动 `1.26×`（`19.66s vs 24.85s`）**。
  * **128 原子（`bench_c_super128.in`，`512 e⁻`, `nbnd=320`, `grid=96×96×120`，同为 11 步 SCF）**：接入定制 **AscendC 40 核融合清零 + UB 行缓冲 MTE3 散射（`QECANN_COMPACT=3`）** 后，对比 `32×1` 最优 CPU，**`PWSCF` 含冷启动 `2.80×`（`61.32s vs 171.56s`）**、**`electrons` `3.45×`（`44.64s vs 153.84s`）**、**`c_bands` `4.12×`（`33.15s vs 136.55s`）**、**`vloc_psi` `3.85×`**、**`sum_band` `3.61×`**（`-23.4%`），且 Host CPU 总消耗腰斩（`419s → 201s`）。

---

## 1. 基准结果汇总

### 1.1 16 原子石墨超胞 `bench_c_s16_fs.in`（含力+应力，`64 e⁻`, `nbnd=40`, `grid=(45,45,60)`）

| 指标 | CPU `4×4` *(旧混合口径)* | **CPU `32×1` *(40 核纯 MPI 最优)*** | **910C 双 Die (`4×4`)** | 备注 |
| --- | ---: | ---: | ---: | --- |
| `! total energy` | `-183.57308483 Ry` | `-183.57308483 Ry` | `-183.57309174 Ry` | 差 `-6.91e-6 Ry`（`-5.9 µeV/atom`） |
| **`PWSCF`** (CPU / WALL) | `53.81s / 14.97s` | **`2.33s / 2.69s`** | `9.78s / 4.79s` | 含 `~1.5s` 首次冷启动；同 rank `4×1=11.08s` 下 **`2.31×`** |
| **`electrons`** (CPU / WALL) | `46.06s / 12.70s` | — | `6.37s / 2.59s` | 对 `4×4` `4.90×` WALL |
| **`vloc_psi` 单次稳态** | `131.0 ms/call` | — | **`8.72 ms/call`** | 70 次稳态合计 `0.62s`（对 `4×4` **`15.0×`**） |
| **`sum_band`** (8 次, CPU / WALL) | `6.48s / 1.75s` | — | **`0.66s / 0.33s`** | 6-op 融合（对 `4×4` **`5.30×`**） |
| `fftw` 调用次数 | `4,728` | `4,728` | **`0`** | 100% 脱离 FFTW3 |
| 应力 `σ_xx / σ_yy / σ_zz`（`kbar`） | `-171.61 / -171.61 / 51.58` | — | **`-171.61 / -171.61 / 51.58`** | `\|Δσ\| < 1e-8 Ry/bohr³` |
| 总压强 `P`（`kbar`） | `-97.21` | — | **`-97.21`** | `\|ΔP\| < 0.01 kbar` |

### 1.2 32 原子石墨超胞 `bench_c_super32.in`（`2×2×2`，`128 e⁻`, `nbnd=80`, `m=288`, `grid=(45,45,120)`）

| 指标 | CPU `4×4` *(旧混合口径)* | **CPU `32×1` *(40 核纯 MPI 最优)*** | **910C 双 Die (`4×4`, `OB=8`)** | **对 `32×1` 加速比** |
| --- | ---: | ---: | ---: | ---: |
| `! total energy` | `-367.14616967 Ry` | — | `-367.14618043 Ry` | 差 `-1.08e-5 Ry`（`-4.6 µeV/atom`） |
| **`PWSCF`** (CPU / WALL) | `60.72s / 16.68s` | **`8.88s / 9.34s`** | **`27.51s / 8.40s`** *(OB=4: `9.18s`)* | **`1.11×` WALL** *(含冷启动)* |
| **`electrons`** (CPU / WALL) | `53.65s / 14.60s` | **`7.81s / 8.06s`** | **`22.01s / 5.63s`** *(OB=4: `6.33s`)* | **`1.43×` WALL** |
| **`vloc_psi`** (CPU / WALL) | `37.51s / 9.27s` | **`3.08s / 3.20s`** *(57 calls)* | **`2.67s / 2.72s`** *(50 calls)* | **`1.18×` WALL**（稳态 **`17.68 vs 56.1 ms/call` = `3.17×`**） |
| **`sum_band`** (9 次, CPU / WALL) | `6.04s / 1.58s` | **`0.70s / 0.73s`** | **`1.45s / 0.70s`** | **`1.04×` WALL** |

### 1.3 64 原子石墨超胞 `bench_c_super64.in`（`4×4×1`，`256 e⁻`, `nbnd=160`, `grid=(96,96,60)`，五算子演进）

| 指标 | **CPU `32×1` *(40 核最优)*** | 910C 四合一 + `maxBatch=160` | **910C 五算子 (+`cegterg`)** | **五算子 vs `32×1`** |
| --- | ---: | ---: | ---: | :--- |
| `! total energy` | `-734.29247304 Ry` | `-734.29248944 Ry` | **`-734.29249061 Ry`** | 差 `-1.76e-5 Ry`（**`-3.74 µeV/atom`**，9 步收敛） |
| **`c_bands`** WALL | `18.03s` | `12.36s` | **`8.94s`** | **`2.02×`**（Davidson CPU 时间 `62.8s → 27.6s`） |
| **`electrons`** WALL | `21.66s` | `17.95s` | **`14.54s`** | **`1.49×`** |
| **`PWSCF`** WALL *(含冷启动)* | `24.85s` | `22.98s` | **`19.66s`** | **`1.26×`**（`init_run` 仅 `4.89s`） |
| **`vloc_psi`** WALL | `8.31s` | `5.11s` | **`5.28s`** | **`1.57×`**（`maxBatch=160` 砍掉 `wfcinit` 锁页尖峰） |
| **`calbec`** WALL | `1.37s` | `0.33s` | **`0.37s`** | **`3.70×`**（`vkb` 缓存命中 **`96.9%`**） |
| **`add_vuspsi`** WALL | `1.34s` | `0.36s` | **`0.41s`** | **`3.27×`**（`vkb` 缓存命中 **`96.9%`**） |

* **单独验证 `qecann_zgemm` 精度**：纯 CPU FP64（`-734.29247304 Ry`）vs 仅卸载 `calbec + add_vuspsi`（`-734.29247283 Ry`），总能量仅差 **`+2.1e-7 Ry`（`0.045 µeV/atom`）**。
* **Roofline 与负优化排坑实测（32 原子）**：
  * `bench_ct_120.cpp`（`M=583200, N=120`）：单 Die 稠密 `dense 120` 仅 **`1.355 ms`**（有效 **`49.6 TFLOPS` FP32**），而纯 ACL 拼接版 2D Cooley-Tukey（`12×10 / 15×8 / 20×6`）因 4 次 `aclnnPermute` HBM 往返退化至 `32.4–36.1 ms`（慢 `24×`），故 `N ≤ 120` 坚持稠密 `aclnnMm`。
  * `QECANN_CHUNKS=2 / 4` 多流切分在双 Die 2 ranks/die 下反而略慢于 `chunks=1`（`21.0 / 18.8 vs 18.1 ms`），因进程级并行已自动重叠 PCIe 与计算。

### 1.4 128 原子石墨超胞 `bench_c_super128.in`（`4×4×2`，`512 e⁻`, `nbnd=320`, `grid=(96,96,120)`，同为 11 步 SCF）

| 指标 | **CPU `32×1` *(40 核最优)*** | **910C 五算子 + AscendC 散射 (`4×4`, `OB=8`)** | **对 `32×1` 加速比** |
| --- | ---: | ---: | :--- |
| `! total energy` | `-1468.58778355 Ry` *(11 步)* | **`-1468.58780498 Ry`** *(11 步)* | 差 `-2.14e-5 Ry`（**`-2.28 µeV/atom`**，与 Host 散射逐位一致） |
| **`PWSCF`** WALL *(含冷启动)* | `171.56s` (`2m51.56s`) | **`61.32s`** (`1m 1.32s`) | **`2.80×`**（Host CPU 开销 `419s → 201s`，降 **`52%`**） |
| **`electrons`** WALL | `153.84s` (`13.99s/步`) | **`44.64s`** (`4.06s/步`) | **`3.45×`** |
| **`c_bands`** WALL | `136.55s` (`12.41s/步`) | **`33.15s`** (`3.01s/步`) | **`4.12×`** |
| **`vloc_psi`** WALL | `48.45s` *(67 calls)* | **`12.58s`** *(70 calls)* | **`3.85×`**（H2D+D2H 双向 `60×` 紧凑传输） |
| **`sum_band`** WALL | `12.77s` *(11 calls)* | **`3.54s`** *(11 calls)* | **`3.61×`**（AscendC 散射 + 设备端 `|ψ|²` 规约，较 `COMPACT=1` 再快 `23.4%`） |
| **`calbec`** WALL | `12.65s` *(67 calls)* | **`2.24s`** *(70 calls，最优 `1.92s`)* | **`5.65×`**（4-way SIMD 全量 128-bit 哈希，命中 **`97.7%`**） |
| **`add_vuspsi`** WALL | `12.39s` *(67 calls)* | **`2.89s`** *(70 calls)* | **`4.29×`**（`vkb` 缓存命中 **`97.7%`**） |
| **`cdiaghg`** WALL | `15.10s` *(69 calls)* | **`6.63s`** *(69 calls)* | **`2.28×`**（OpenBLAS `OB=8` 协同） |

* **G 空间双向紧凑传输演进（`QECANN_COMPACT=0/1/2/3`）**：
  * `QECANN_COMPACT=2`（`aclnnScatter` + `aclnnIndexSelect`）：`aclnnScatter` 在 `[160, 2.21M]` 触发 Vector Core 标量瓶颈（单次 `~200–250 ms`，`vloc_psi` 退化至 `30.47s`）；
  * `QECANN_COMPACT=1`（Host 散射 + `aclnnIndexSelect` 紧凑 gather）：D2H 压降 `60×`，`vloc_psi` 从 `15.96s`（`COMPACT=0`）降至 `12.78s`，`PWSCF = 62.66s`；
  * **`QECANN_COMPACT=3`（默认，定制 AscendC `qecann_scatter.asc`）**：微基准实测 `aclrtMemsetAsync` 清零 `1.42 GB` 仅跑出 `~87 GB/s`（`16.204 ms`），于是将 **40 核 UB `DataCopy` 64 KB 突发清零（仅 `+0.858 ms`，~1.65 TB/s HBM 写带宽）** 与 **UB 行缓冲 MTE3 突发散射（`3.859 ms`）** 融合为单 kernel——单次 **Compact H2D（`23.6 MB`）+ 融合清零散射仅 `5.117 ms`（`max_err = 0.0e+00`）**，较 `aclnnScatter` 快 **`~50×`**、较原 Host 散射+全网格 H2D（`~45–55 ms`）快 **`~10×`**，端到端同时把 `sum_band` 压至 `3.54s`、`PWSCF` 压至 **`61.32s`（`2.80×`）**。

### 1.5 通用物理场景验证（USPP 重过渡金属 Au32 & 自旋极化铁磁金属 Fe16）

| 体系与物理特性 | 指标 | **CPU `32×1`** | **910C 五算子 + AscendC 散射 (`4×4`, `OB=8`)** | 精度 / 加速比 |
| --- | --- | ---: | ---: | :--- |
| **Au32 FCC 金属 (`bench_au_uspp_metal32.in`)**（USPP 双网格 + MV smearing + 多 k 点 + 非零力） | `! total energy` / `E_F` | `-2139.06487138 Ry` / `15.6996 eV` | **`-2139.06487961 Ry` / `15.6996 eV`** | **`-3.50 µeV/atom`**，`dEf = 0.0000 meV`（均 11 步） |
| | 96 个力分量 / 压强 | `0.039620` / `-25.36 kbar` | **`0.039617` / `-25.37 kbar`** | **`max\|ΔF\| = 4.52e-06 Ry/bohr`** *(96 分量全量核对)* |
| | **`PWSCF` / `electrons` / `c_bands`** | `53.24s / 44.96s / 40.38s` | **`42.36s / 25.65s / 20.32s`** | **`1.26×` / `1.75×` / `1.99×`** |
| | `vloc_psi` / `sum_band` / `add_vuspsi` | `9.38s / 4.05s / 3.06s` | **`3.78s / 3.27s / 0.75s`** | **`2.48×` / `1.24×` / `4.08×`** |
| **Fe16 铁磁金属 (`bench_fe_spin16.in`)**（`nspin=2` 双自旋通道 + MV smearing） | 第 100 步能量 / 磁矩 | `-875.56649770 Ry` / `26.11 (27.16) μB` | **`-875.56649408 Ry` / `26.11 (27.16) μB`** | **`+3.08 µeV/atom`**，总/绝对磁矩逐位一致；双端均在 `mixing_beta=0.3` 下达 100 步上限（残差 `2.74e-6 vs 9.13e-6 Ry`，故未打印最终力） |
| | **`PWSCF` / `vloc_psi`** *(100 步)* | `257.45s / 88.17s` | **`245.55s / 51.13s`** | **`1.05×` / `1.72×`**（`~7,000` 次调用零漂移） |

* **自适应混合精度 Davidson（仅对 USPP 生效，零损 NC 性能）**：在 Au32 USPP 金属上暴露出 FP32 `cegterg` 的两个真实数值边界——重叠矩阵 `sc` 触发 `cdiaghg` Cholesky 非正定、以及末步 `ethr < 1e-10` 残差相消撞上 FP32 噪声底板。`patch_qe_zgemm.py` 现仅将 USPP 的 2 处 `spsi`+`sc` 保留在 FP64，并对 `uspp = .TRUE.` 通过 `qecann_set_ceg_ethr(ethr)` 在 `ethr >= 1e-10` 时全速走 910C、末步精修自动切回 FP64；NC 体系全程全速走 910C。

### 1.6 16 原子 5 步 BFGS `relax`（`bench_c_s16_relax.in`，`z: 0.750 → 0.765`）

| 步数 | `ΔE` (`Ry`) | `Total force` (`CPU / 910C`) | `max_{i,α} \|ΔF\|` (`Ry/bohr`) | `P` (`kbar`) |
| --- | ---: | ---: | ---: | ---: |
| step 1 | `-7.17e-6` | `0.072379 / 0.072379` | **`9.00e-08`** | `-98.31 / -98.31` |
| step 2 | `-7.03e-6` | `0.035742 / 0.035741` | **`2.30e-07`** | `-97.63 / -97.63` |
| step 3 | `-6.97e-6` | `0.016173 / 0.016173` | **`4.20e-07`** | `-97.27 / -97.27` |
| step 4 | `-6.93e-6` | `0.009799 / 0.009799` | **`1.50e-07`** | `-97.23 / -97.23` |
| step 5 | `-7.32e-6` | `0.004546 / 0.004546` | **`2.50e-07`** | `-97.21 / -97.21` |

* `4×4` 对比：`PWSCF 58.02s → 14.21s`（`4.08×` WALL），`electrons 54.08s → 10.38s`（`5.21×`），`vloc_psi 41.16s → 3.74s`（`11.01×`，稳态 `8.28 vs 148.1 ms` = **`17.9×`**）。

### 1.7 线程与并发扫描（`bench_c_s16_fs.in`）

![40 核 CPU 线程扫描与 910C 对比](docs/figs/cpu_thread_sweep.svg)

* **CPU (`pw_cpu.x`, 40 核):** `4×10` `173.02s` → `4×8` `20.85s` → `4×4` `14.97s` → `4×2` `14.20s` → `4×1` `11.08s` → `8×2` `8.10s` → `8×1` `6.99s` → `16×1` `4.11s` → `24×1` `3.08s` → **`32×1` `2.69s` (最优)** → `40×1` `3.35s`。
* **910C (`pw.x`, 双 Die):** `4×1` 退化至 `8.16s`（host `pack/unpack` 退化至 `2.28 ms`）；`8×1` 每 Die 4 rank 严重争抢（`avg_dev_ms 4 → 8.2–11.6 ms`）；`-np 2 -nk 2` 无争抢纯 NPU 达 **`2.54 ms/call`**。**`2 ranks/die × OMP=4` 为当前最优配置。**

![32 原子反超 32 核纯 MPI CPU 与热点迁移](docs/figs/scaling_hotspot.svg)

---

## 2. 算子演进记录（16 原子 `bench_c_super16.in`）

![16 原子 vloc_psi 稳态优化阶梯](docs/figs/vloc_opt_ladder.svg)

| 阶段 | ACL 算子/call | HBM 流量/call | `avg_dev_ms` | `avg_copy_ms` | `avg_tot_ms` | `PWSCF` WALL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双 Die + `v_r` 缓存 | 46 | `~7.3 GB` | `7.11–8.53` | `3.95–5.01` | `14.19–17.14` | `5.35s` |
| + Fortran `SAVE` 缓冲 | 46 | `~7.3 GB` | `7.32–8.94` | `3.22–3.97` | `14.10–16.91` | `5.11s` |
| + 零中转直写 `sparse` (`-fopenmp`) | 46 | `~7.3 GB` | `7.17–8.83` | **`0.88–1.07`** | `11.55–13.83` | `4.83s` |
| + **11-op 5D 融合 `aclnnMm`** | **11** | **`~2.1 GB`** | **`3.75–4.54`** | **`0.89–1.06`** | **`7.81–9.11`** | **`4.55s`** |

* 11-op 融合版将 3D 复数 DFT 写成 `[B, D1, D2, 2, D3]` 分块矩阵乘（负号折入 `W_blk = [[W_re, W_im], [-W_im, W_re]]`），`sum_band` 同理融合为 **6-op**（`24 → 6` ops）。
* 早期 V1 Vector Core (`qecann_fft.asc`) vs V2 Cube Core (`aclnnMm`, `cubeType=0`)：单带 3D FFT `0.335 → 0.0046 ms`（**`72.8×`**）；`cubeType=0` 比 `cubeType=1` 精度高 **`800×`**、速度差 `<1.5%`。
* 4 原子 `bench_c_dense.in` 闭环：`! total energy = -45.89336159 Ry`（CPU `-45.89335991 Ry`，差 `-1.68e-6 Ry`），`fftw` `16,442 → 0`。

---

## 3. 仓库结构

```text
qe-ascend/
├── README.MD                        # 本手册（纯 QE 主线）
└── qe_bridge/
    ├── benches/                     # 9 个基准输入文件
    │   ├── bench_c_dense.in         # 4 原子石墨 (24×24×60)
    │   ├── bench_c_super16.in       # 16 原子石墨 SCF (45×45×60)
    │   ├── bench_c_s16_fs.in        # 16 原子石墨含力+应力 (45×45×60)
    │   ├── bench_c_s16_relax.in     # 16 原子 5 步 BFGS relax
    │   ├── bench_c_super32.in       # 32 原子石墨 (45×45×120)
    │   ├── bench_c_super64.in       # 64 原子石墨 (96×96×60)
    │   ├── bench_c_super128.in      # 128 原子石墨 (96×96×120)
    │   ├── bench_au_uspp_metal32.in # 32 原子 FCC Au USPP 金属 (MV smearing + 力/应力)
    │   └── bench_fe_spin16.in       # 16 原子 BCC Fe 铁磁金属 (nspin=2)
    └── fft/                         # 卸载核心源码与补丁
        ├── CMakeLists.txt           # 自动编 libqecann_vloc.so + libqecann_scatter.so
        ├── qecann_vloc.cpp          # 双Die + v_r/vkb缓存 + 11-op vloc_psi + 6-op sum_band + calbec/add_vuspsi/cegterg ZGEMM
        ├── qecann_scatter.asc       # 定制 AscendC 40 核融合清零 + UB 行缓冲 MTE3 G 空间散射算子
        ├── patch_qe_vloc_sparse.py  # vloc_psi_k 零中转直写补丁
        ├── patch_qe_sumband.py      # sum_band_k 卸载补丁
        ├── patch_qe_zgemm.py        # calbec_k + add_vuspsi_k + cegterg ZGEMM 补丁
        ├── patch_qe_vloc.py         # 旧版非 sparse 补丁（留档）
        ├── qecann_fft.asc           # V1 Vector Core 对比基线（留档）
        ├── bench_ct_120.cpp         # N=120 稠密 vs 2D Cooley-Tukey Roofline 微基准
        ├── bench_dft_cube.cpp       # 1D/3D Cube DFT 微基准
        ├── bench_fft_vloc.cpp       # vloc_mul 微基准
        └── bench_vloc_3d_cube.cpp   # 12 带端到端 3D vloc_psi 微基准
```

---

## 4. 快速复现（Quick Start）

### 4.1 依赖与前提
* Ascend 910C（`dav-2201` / `Ascend910_9362`），CANN `9.0.0`（已 `source set_env.sh`）
* Quantum ESPRESSO `7.3.1` 源码树（默认路径 `/mnt/workspace/qe_ascend/q-e`，如不同请修改 `patch_qe_*.py` 中的路径常量）
* `g++`（支持 OpenMP `-fopenmp`）、`gfortran`、`OpenMPI`、`FFTW3`、`OpenBLAS`
* 赝势（置于 `pseudo_dir='../../pseudo/'`）：碳 `C.UPF`（NC，SSSP/PSlibrary），以及通用物理基准使用的 `Au.pz-rrkjus_aewfc.UPF`（LDA/PZ USPP）与 `Fe.pz-n-nc.UPF`（LDA/PZ NC）

### 4.2 编译 `libqecann_vloc.so`
支持 CMake 或直接 `g++` 编译：
```bash
cd qe_bridge/fft && cmake -B build && cmake --build build -j
# 或手动 g++：
# g++ -O3 -shared -fPIC -fopenmp qecann_vloc.cpp -o build/libqecann_vloc.so \
#   -I$ASCEND_HOME_PATH/include -L$ASCEND_HOME_PATH/lib64 -lascendcl -lnnopbase -lopapi -Wl,-rpath,$ASCEND_HOME_PATH/lib64
```

### 4.3 给 QE 7.3.1 打补丁并链接 `pw.x`
如需同时保留公平 CPU 基线，请先在未打补丁的 QE 源码树中编译并备份 `pw_cpu.x`（`cd /path/to/q-e && make pw -j32 && cp bin/pw.x bin/pw_cpu.x`）。三个补丁脚本均支持命令行传参或环境变量 `$QE_ROOT` 指定 QE 源码根目录（且内置非共线 `nspin=4` 防护与出错回退 CPU 路径，避免 MPI 挂死）：
```bash
python3 qe_bridge/fft/patch_qe_vloc_sparse.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_sumband.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_zgemm.py /path/to/q-e
# 在 q-e/make.inc 的 LIBS 中追加：
# -L/path/to/qe_bridge/fft/build -lqecann_vloc -Wl,-rpath,/path/to/qe_bridge/fft/build -fopenmp
cd /path/to/q-e && make pw -j32
```

### 4.4 运行基准
> **注意路径与绑核**：输入文件中 `pseudo_dir='../../pseudo/'` 相对于执行目录解析，建议先把基准 `.in` 拷贝到 `q-e/test-suite/pw_vdw` 下运行（或修改 `pseudo_dir` 为绝对路径）。多 rank 绑卡优先级：`QECANN_DEV_ID` > `OMPI_COMM_WORLD_LOCAL_RANK` > `MPI_LOCALRANKID` > `SLURM_LOCALID` > `PMI_LOCAL_RANK`。

```bash
cd /path/to/q-e/test-suite/pw_vdw
cp /path/to/qe-ascend/qe_bridge/benches/*.in .

# 910C 双 Die（推荐 2 ranks/die × OMP=4, OPENBLAS=8；建议加 --bind-to none 防止单核绑定限制 OpenBLAS 线程）
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=8 mpirun --bind-to none -np 4 ../../bin/pw.x -nk 4 -in bench_c_super128.in

# 公平 CPU 纯 MPI 基线（打补丁前备份的 pw_cpu.x，40 核机器推荐 32×1）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -np 32 ../../bin/pw_cpu.x -nk 4 -in bench_c_super128.in
```

*(注：`qe_bridge/fft/qecann_fft.asc` 为早期 V1 Vector Core 对比代码，仅供对照，不参与主线 `libqecann_vloc.so` 构建。)*

---

## 5. 下一步路线图

1. **更大规模多物种催化体系**：在已通过的 Au32 USPP 金属与 Fe16 `nspin=2` 基础上，拓展多物种 PAW/USPP 催化 slab 与长程 `relax`（`≥20` 步）。
2. **片内 UB 融合 AscendC 2D Cooley-Tukey**：针对 `N ≥ 160` 超大网格避免 `aclnnPermute` HBM 往返开销。
3. **一键复现与原始日志归档**：补齐自动化 `repro.sh` 门禁与标准 `.patch` 补丁集。
