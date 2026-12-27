# Ascend 910C 平面波 DFT 加速手册：QE 电子结构 Cube Core 卸载（主线）+ VASP DFT-D3 Ascend C 位级复现（方法论）

**更新日期：** 2026-12-28

**主线（A）载体：** Quantum ESPRESSO 7.3.1 `pw.x` × Ascend 910C（`Ascend910_9362` / `dav-2201`），`libqecann_vloc.so` 卸载电子结构热点（`vloc_psi_k` + `sum_band_k`）

**方法论验证（B）载体：** VASP 6.5.1 `IVDW=11`（DFT-D3 Zero-damping）× Ascend C `add_test` 算子流水线，8 算例 / 16 构型 / 13 元素位级对账

**当前阶段：** 主线 A 已闭环并补齐**同构 CPU 基线**：16 原子石墨超胞（`bench_c_super16.in`，`-np 4 -nk 4 × OMP=4`，16 核 CPU vs 1×910C 双 Die）实测 **`PWSCF` 墙钟 `14.57s → 4.55s`（3.20×，含冷启动）**、`electrons` `4.81×`、`vloc_psi` 单次稳态 **`131.0 → 8.85 ms/call`（14.8× 端到端墙钟）**，`fftw` 调用 `4,728 → 0`，总能量差 `-7.02e-6 Ry`（`-6.0 µeV/atom`）。主线 A 的最后一块拼图（**5D 融合 `aclnnMm` 算子从 46 → 11 ops**，`avg_tot_ms` 稳态 `14.19–17.14 → 7.81–9.11 ms`，累计 `1.88×`）也已完成。方法论验证 B（VASP `IVDW=11`：8 算例 / 16 构型 / 13 元素 16/16，`|ΔEdisp| ≤ 5e-6 eV`）维持完成态，不再作为投入重点。

> **文档权重已调整：** 本版本把真正对墙钟有意义的 **QE 电子结构卸载** 放在 Part A（§2–§3），把 **VASP DFT-D3** 降为 Part B（§4）的“方法论验证”。D3 是垫脚石——它证明了“参数提取 → Ascend C 算子 → 位级对账 → 收敛性归因”这条链路在国产 AI 芯片上走得通，但它本身不是墙钟热点（204 原子下 Disp kernel 仅 `0.058 ms`，而同期 SCF 是秒级）。

---

## 0. 一页结论

### 0.1 主线 A：QE 7.3.1 电子结构卸载（真墙钟，16 原子石墨超胞 `bench_c_super16.in`）

**最终对账（`-np 4 -nk 4 × OMP=4`，16 核 ARM CPU FFTW3 vs 1× Ascend 910C 双 Die 11-op 融合版）：**

| 指标 | CPU 基线 (`FFTW3`) | **Ascend 910C 双 Die** | **真实加速比** |
| --- | ---: | ---: | ---: |
| `! total energy` | `-183.57308483 Ry` | `-183.57309185 Ry` | 差 `-7.02e-6 Ry`（`-6.0 µeV/atom`） |
| **`PWSCF`** (CPU / WALL) | `52.70s / 14.57s` | **`8.53s / 4.55s`** | **`6.18×` CPU / `3.20×` WALL** *(含冷启动)* |
| **`electrons`** (CPU / WALL) | `46.06s / 12.70s` | **`6.22s / 2.64s`** | **`7.41×` CPU / `4.81×` WALL** *(含冷启动)* |
| **`vloc_psi`** (71 次, 含冷启动) | `38.37s / 9.30s` | **`2.27s / 2.09s`** | **`16.90×` CPU / `4.45×` WALL** |
| **`vloc_psi` 单次稳态** | `131.0 ms/call` | **`8.85 ms/call`** | **`14.8×` 端到端稳态墙钟** |
| **`sum_band`** (8 次, CPU / WALL) | `6.48s / 1.75s` | **`0.54s / 0.45s`** | **`12.00×` CPU / `3.89×` WALL** |
| `fftw` 调用次数 | `4,728`（`10.29s` WALL） | **`0`** | 100% 脱离 FFTW3 |
| **应力张量 `σ_xx / σ_yy / σ_zz`（`kbar`）** | `-171.61 / -171.61 / 51.58` | **`-171.61 / -171.61 / 51.58`** | **`0.00000000 Ry/bohr³`（全 8 位一致）** |
| **总压强 `P`（`kbar`）** | `-97.21` | **`-97.21`** | **`0.00 kbar`** |
| **含力+应力 `PWSCF` (CPU / WALL)** | `53.81s / 14.97s` | **`9.58s / 4.86s`** | **`5.62×` CPU / `3.08×` WALL** *(含冷启动)* |

**链路分层证据：**

| 层级 | 结果 | 关键数字 |
| --- | --- | --- |
| 算子：3D FFT | Vector Core → Cube Core（`aclnnMm` 块矩阵乘） | 单带 `0.335 → 0.0046 ms`（**72.8×** 纯核）；`cubeType=0` 比 `cubeType=1` 精度高 **800×**、速度差 `<1.5%` |
| 算子闭环：12 带 `vloc_psi` | H2D + 6 轴 DFT + 4 次 permute + Mul + D2H | `1.390 → 0.616 ms/call`（**2.26×**），设备侧 `0.461 ms`（**3.02×**）；全网格误差 `rel=2.66e-7` |
| 应用闭环：4 原子 `pw.x` SCF | `vloc_psi_k` + `sum_band_k` 全量迁到 Cube Core | FFTW 调用 `16,442 → 0`；6 步 SCF 收敛 `JOB DONE`；`! total energy = -45.89336159 Ry`（CPU 基线 `-45.89335991 Ry`，差 `-1.68e-6 Ry = -2.29e-5 eV`）；`electrons` CPU 时间 `2.94×` |
| 算子融合：46 → 11 ops | 6×`aclnnMm` + 4×`perm5` + 1×`mulV5`，5D 张量 `[B, D1, D2, 2, D3]` | `avg_dev_ms 7.17–8.83 → 3.75–4.54`（**1.95×**）；`avg_tot_ms 14.19–17.14 → 7.81–9.11`（**1.88×**）；HBM 流量 `~7.3 → ~2.1 GB/call` |
| 工程稳态：16 原子超胞 | 零中转直写 + 5D 融合 `aclnnMm` | 70 次稳态调用合计 **0.62 s**；稳态占比 `NPU 4.46 ms (50.4%) + PCIe 3.42 ms (38.6%, 81.9 GB/s) + pack/unpack 0.97 ms (11.0%)` |

### 0.2 方法论验证 B：VASP 6.5.1 `IVDW=11` 位级复现（已完成使命）

* **8 个真实 VASP 算例 / 16 组构型 / 13 种元素（`H/C/N/O/S/Cl/Ti/Ru/Pd/In/Au/Pb/Bi`，9～204 原子）16/16 通过**：`|ΔEdisp| <= 5e-6 eV`（正好是 `OUTCAR` 5 位小数的打印精度上限）。
* **全受力**（直接力 + CN 链式力）经 FP64 有限差分校验：`1.05e-10 ~ 1.57e-10 eV/Å`。
* 204 原子 / `1.27M` 对：`Disp Kernel` 稳态 `0.0580 ms`（`21.87 Gpairs/s`）、`H2D` `45.6 GB/s`（锁页）、NPU+PCIe 全链路 `1.518 ms`；但 **Host 侧 `58.6 ms` 比 NPU 慢 38.6×**，D3 端到端并无收益——这也是把它降为 Part B 的原因。
* 沉淀的**可复用方法论**：VASP 源码/参数逐项核对、Ascend C 动态 Tiling + UB 预算、FP32 下 `fv→1` 减法抵消的恒等变形、CN 链式力与截断收敛归因。

### 0.3 尚缺清单（按 ROI）

1. **`pw.x` 层面 `relax` 多步稳态对账** —— 当前 `PWSCF` 加速比已含一次性冷启动（`~1.47 s`），多离子步可把它摊薄，端到端倍数还会更高；这是论文/结题里唯一还需要补的测量项。
2. **查新与相关工作对比**：已有 Ascend 上 QE / 平面波 DFT 的工作清单与差异定位（决定投稿档次）。
3. **（可选、低优先）更大体系的 `ZGEMM` 卸载**（`calbec` / `add_vuspsi`，仅当 32+ 原子、`nbnd ≥ 80` 时占比抬升后再做）。

**本轮完成的工程化：** `git init`（基线快照 + 本轮提交）、README 主次对调、`qe_bridge/fft/PATCHES.md`（补丁清单与回滚）、`qe_bridge/fft/run_cpu_baseline.sh`（CPU 基线一键复现）、`qe_bridge/fft/parse_pw_timing.py`（`pw.x` 计时解析）。

---

## 1. 运行环境与文件清单

### 1.1 运行环境

* **本地 VASP 机（`capet@localhost`）**
  * 工作目录：`P`（本地项目文档目录 `E:\keyan\project\CANN-DFT\`）
  * VASP 6.5.1 源码目录：`/home/capet/vasp.6.5.1/src`（关键文件：`subdftd3.F`、`parsD3.inc`）

* **CANNLab CPU 仿真容器（`CPU_test`，`developer@436747d3153a4d7eb18571cc939aa8bd`）**
  * 架构与工具链：`aarch64`，CANN `cann-9.0.0`，编译器 `/home/developer/Ascend/cann-9.0.0/bin/bisheng`（`--asc-aicore-lang`），Host 编译器 GNU 13.3.0，CMake 3.20.5
  * 持久化工作目录：`/mnt/workspace/add_test`
  * 当前仿真后端：`NPU_ARCH=dav-3510`，`SOC_VERSION=Ascend950PR_9589`，链接 `-lruntime_camodel -lnpu_drv_camodel`（库路径 `/home/developer/Ascend/cann-9.0.0/tools/simulator/dav_3510/lib`），PEM 模型挂载 32 个 AIC

* **CANNLab A3 真机容器（`A3_iRB2f`，`developer@f17afe377f304590aba66b6cc5a88725`）**
  * 实例规格：`1×NPU 910C`（`NPU 5`，双芯 `Chip 0/1`，`Phy-ID 10/11`，各 `64 GiB HBM`，`ASCEND_VISIBLE_DEVICES=10,11`），`40vCPUs`，`240GiB` 内存
  * 芯片参数（`Ascend910_9362.ini`）：`SoC_version=Ascend910_9362`、`ai_core_cnt=20`、`cube_core_cnt=20`、`vector_core_cnt=40`、`ub_size=196608`（192 KB）
  * 模板与工具链：`cann_9.0.0_py3.11_A3_v1.4`（`aarch64`），`/home/developer/Ascend/cann-9.0.0/bin/bisheng`，Host GNU 9.4.0，`npu-smi 25.5.5`
  * 真机编译命令与产物：
    ```bash
    cd /mnt/workspace/add_test && mkdir -p build_910c && cd build_910c
    ASCEND_INSTALL_PATH=/home/developer/Ascend/cann-9.0.0 cmake -DNPU_ARCH=dav-2201 -DENABLE_ON_BOARD=ON .. && make -j8
    ```
    产物 `/mnt/workspace/add_test/build_910c/add_test` 经 `ldd` 验证仅链接真实 `libascendcl.so`、`libruntime.so`、`libascend_hal.so`，无 `camodel`
  * QE 工作区（主线 A）：`/mnt/workspace/qe_ascend/`（`q-e/` 为 QE 7.3.1 源码构建树，`qe_bridge/` 为 `libqecann_vloc.so` / `libqecann_d3.so` 构建目录，`pseudo/` 为赝势）
  * **停机提示：** 不用环境时请在 GitCode 的「我的环境」关机停表（`/mnt/workspace` 与 `/home` 持久化保留）

### 1.2 关键文件

**本仓库（`E:\keyan\project\CANN-DFT\`）**

| 文件 | 用途 |
| --- | --- |
| `README.MD` | 本手册（主线 A 在前，方法论 B 在后） |
| `qe_bridge/` | **主线 A 源码**：`qecann_vloc.cpp`（`qecann_vloc_psi_3d` / `qecann_sum_band_3d` / `qecann_vloc_psi_3d_sparse`，含 5D 融合 `aclnnMm`）、`qecann_fft.asc`（Cube 1D DFT）、`fft/bench_*.cpp`（微基准与端到端基准）、`fft/PATCHES.md`（补丁清单）、`fft/run_cpu_baseline.sh`（CPU 基线一键脚本）、`fft/parse_pw_timing.py`（`pw.x` 计时解析） |
| `qe_bridge/bench_c_dense.in` / `bench_c_super16.in` | 4 原子 / 16 原子石墨基准输入 |
| `qe_bridge/qecann_d3.asc`、`patch_qe_d3.py`、`qecann_d3_test.f90` | QE 侧 DFT-D3 联调（Layer 0/1，§3） |
| `add_test/` | **方法论 B 源码**：`add_test.asc` 主程序（`KernelD3CN`、`KernelD3Zero3D`、动态 Tiling、`pipe`/`cn`/`disp` 模式）、`.bak` / `.step1`–`.step8` 回滚备份 |
| `extract_d3.py` / `extract_d3_any.py` | 原 4 元素脚本（未改）与支持 13 元素参数化的提取脚本（自动校验 `max(mxc) <= 5`） |
| `d3_params_all13.txt` / `.json` | 13 元素统一 DFT-D3 参数表（覆盖全部 104 个 VASP 扫描算例） |
| `run_vasp_suite.py` | 读取 `manifest.csv` 并在真机上批量对账、汇总吞吐与耗时的回归脚本 |
| `datasets/` | 筛选整理的 8 个代表性 VASP `IVDW=11` 算例及 `manifest.csv` / `manifest.md`（约 `41.62 MB`） |

**本地 VASP 机目录 `P/`**

| 文件 | 用途 |
| --- | --- |
| `extract_d3.py` | 解析 `parsD3.inc` 与 `subdftd3.F`，生成 `d3_params_PbBiClO.json` |
| `d3_params_PbBiClO.json`（11 KB） | `O/Cl/Pb/Bi` 的 D3 参数 JSON（含常数、`mxc`、`r2r4`、`rcov`、`r0ab`、105 条 `c6`） |
| `verify_vasp_d3.py` | 纯 NumPy FP64 对账脚本，复现 `POSCAR` / `CONTCAR` 的 `OUTCAR` 色散能 |
| `POSCAR`、`CONTCAR`、`OUTCAR` | 初始构型、弛豫末构型与 VASP 参考输出 |

**CANNLab 目录 `/mnt/workspace/add_test/`**

| 文件 / 目录 | 用途 |
| --- | --- |
| `add_test.asc` | 当前主程序（含 `KernelD3CN`、`KernelD3Zero3D`、动态 Tiling、`pipe`/`cn`/`disp` 模式、`aclrtEvent` 与分段计时） |
| `add_test.asc.bak` / `.step1` ~ `.step8` | 历史回滚备份（含加 `CN` 核前、加 `pipe` 模式前、改动态 Tiling 前） |
| `CMakeLists.txt`、`build_910c/add_test` | 构建脚本与 `Ascend910_9362`（`dav-2201`）真机可执行产物 |
| `build/` | 原仿真器构建目录（保留未覆盖） |
| `POSCAR`、`CONTCAR` | 测试构型 |
| `d3_params_PbBiClO.json`（995 行）、`d3_params.txt`（115 行） | JSON 备份与 C++ `load_params_txt` 直接读取的纯文本参数表 |
| `d3_forces_poscar_6A_910c.txt` / `_poscar_full.txt` / `_contcar_full.txt` | A3 真机 80×3 总受力输出 |
| `export_pbbiocl.py` / `cn_op_test.py` / `check_d3_cn_force.py` / `scan_contcar_force.py` | Python 侧验证与扫描脚本（位于仿真环境） |

---

## 2. 主线 A：Quantum ESPRESSO 7.3.1 × Ascend 910C 电子结构卸载

> 整条主线的目标：把 `pw.x` 电子结构里占 80%+ 墙钟的 **3D FFT + 局域势乘法（`vloc_psi_k`）与电荷密度归约（`sum_band_k`）** 从 CPU FFTW3 迁到 910C Cube Core，做到 **零回退、同收敛、同总能量**，并把 Host/PCIe/设备侧三段开销压到 CPU 稳态之下。总结果见 §0.1 与 §2.7。

### 2.1 热点定位（无 `dft-d3` 电子结构基准）

`bench_c_dense.in`（`ecutwfc=60, ecutrho=480, K_POINTS 8×8×4, nbnd=12`，平滑网格 `24×24×60`, `-np 4 × OMP=4`）：
* `PWSCF` 总计 `7.09s CPU / 1.83s WALL`，`! total energy = -45.89335991 Ry`。
* `electrons = 1.45s WALL`：`c_bands / cegterg = 1.21s (83.4%)`、`h_psi = 1.15s (79.3%)`、**`vloc_psi = 1.10s (75.9%)`**、`cdiaghg = 0.10s (6.9%)`、`sum_band = 0.18s (12.4%)`；底层 **`fftw = 1.12s (77.2%, 16,442 次)`**（折合 **`0.068 ms / 3D FFT`**）。
* 结论：**电子结构 = FFT 主导**，`vloc_psi` 是单一最大入口，`sum_band` 是第二入口（`invFFT3D + get_rho`）。`calbec/add_vuspsi/cdiaghg` 合计不足 10%，暂不卸载。

### 2.2 非 2 幂次复数 1D DFT：V1 Vector Core vs V2 Cube Core（`aclnnMm` 单次块矩阵乘，12 带批处理）

| 实现方案 | `invFFT_z` (`6912×60`) | `invFFT_y` (`17280×24`) | `invFFT_x` (`17280×24`) | **单带 3D FFT 核耗时** | `max_abs_err` | 对比 16 核 FFTW3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 核 CPU `FFTW3` | — | — | — | `0.068 ms` | `~1e-15` | `1.0×` |
| V1 Vector Core (`KernelDFT1DBatch`) | `1.2878 ms` | `1.3641 ms` | `1.3649 ms` | `0.335 ms` | `5.25e-06` | 慢 `4.9×` |
| **V2 Cube Core (`aclnnMm`, `cubeType=0`)** | **`0.0280 ms`** | **`0.0136 ms`** | **`0.0136 ms`** | **`0.0046 ms`** | **`2.58e-06`** | **快 `14.8×`（纯核）** |
| V2 Cube Core (`aclnnMm`, `cubeType=1`) | `0.0270 ms` | `0.0137 ms` | `0.0137 ms` | `0.0045 ms` | `2.04e-03` | 误差大 `800×` |

* V2 采用块矩阵乘 `[X_re, -X_im] @ [[W_re, W_im], [W_im, -W_re]]`（每轴仅 1 次 `aclnnMm`），相比 V1 Vector 分别加速 **`46.0×` / `100.3×` / `100.4×`**（合计 **`72.8×`**）。
* `Ascend910_9362` 上 `cubeType=0`（FP32）与 `cubeType=1`（降精度）速度差 `<1.5%`，但精度高 **`800×`**，固定选用 **`cubeType=0`**。
* 独立 `vloc_mul`（`34,560` 点）：`kernel_ms=0.0138 ms`，`err=0.00e+00`。

### 2.3 端到端 12 带完整 3D `vloc_psi` 闭环（`bench_vloc_3d_cube.cpp`，含 `H2D` + 6 轴 Cube DFT + 4 次 `aclnnPermute` 转置 + `aclnnMul` + `D2H`）

| 指标 | 16 核 ARM CPU `vloc_psi` (`FFTW3`) | **Ascend 910C（Cube Core V2）** | 加速比 |
| --- | ---: | ---: | ---: |
| `H2D`（`3.32 MB`） | — | `0.078 ms` | `42.6 GB/s` |
| **`Device 3D vloc`（常驻 HBM）** | `1.390 ms/call` | **`0.461 ms`（`0.038 ms/band`）** | **`3.02×`** |
| `D2H`（`3.32 MB`） | — | `0.077 ms` | `43.1 GB/s` |
| **`Total 端到端`（含 PCIe）** | **`1.390 ms/call`** | **`0.616 ms/call`** | **`2.26×`** |
| 全网格往返误差（带 0，`34,560` 点） | `~1e-15` (FP64) | **`max=1.86e-07`, `rel=2.66e-07`** | FP32 精度极限 |

### 2.4 4 原子 `pw.x` SCF 闭环（`bench_c_dense.in`, `-np 4 -nk 4`，`vloc_psi_k` + `sum_band_k` 全量卸载至 `libqecann_vloc.so`）

| 阶段 | `! total energy` | `electrons` CPU / WALL | `sum_band` CPU / WALL | `fftw` 调用 | 加速比 (`electrons`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU 基线（`-np 4`, FFTW3） | `-45.89335991 Ry` | `5.85s` / `1.45s` | `0.77s` / `0.18s` | `16,442` | `1.00×` |
| P1：`vloc_psi_k` → 910C Cube | `-45.89336159 Ry` | `3.49s` / `1.33s` | `1.76s` / `0.43s` | `576` (`-96.5%`) | `1.68×` CPU / `1.09×` WALL |
| **P2：`vloc_psi_k` + `sum_band_k` → 910C Cube** | **`-45.89336159 Ry`** | **`1.99s` / `1.05s`** | **`0.17s` / `0.12s`** | **`0`（归零）** | **`2.94×` CPU / `1.38×` WALL** |

* **`pw.x` 同时链接 `libqecann_d3.so` + `libqecann_vloc.so`**，在 910C Cube Core 上零回退、同等 6 步 SCF 收敛至 `JOB DONE.`。
* P2 阶段 `sum_band` CPU 提速 **`10.4×`**、墙钟提速 **`3.58×`**；`electrons` **100% 电子结构 3D FFT 脱离 FFTW3**，总能量与 P1 逐位一致，仅与 CPU FP64 基线相差 **`-1.68e-6 Ry`（`-2.29e-5 eV`）**。
* `call #1`（`m=36`, `24×24×60`）打印 `dev_ms=332–370 ms` 为 4 个 rank 并发首次 `aclnn` 编译/初始化冷启动开销；`PWSCF` 总墙钟 `3.22s`（含该一次性冷启动）。

### 2.5 16 原子超胞 `bench_c_super16.in`：从零中转直写到 5D 融合 `aclnnMm`（46 → 11 ops）

**测试体系：** `2×2×1` 石墨超胞，`64` 电子，`nbnd=40`，`m=144`，`grid=(45,45,60)`，`4×4×2` k 点，`-np 4 -nk 4`。热点分布：`vloc_psi = 2.74s (80.5%)`、`sum_band = 0.42s (12.7%)`、`calbec (0.11s) + add_vuspsi (0.10s) + cdiaghg (0.10s)` 合计仅 **9%**。

**（1）`v_r` 脏检查缓存 + `SAVE` 常驻缓冲 + `atexit` 稳态分段统计**（`-np 4 -nk 4`）
* `electrons`: `6.80s / 3.35s` → **`6.78s / 3.13s`**；`vloc_psi`: `2.74s` → **`2.61s`**；`PWSCF`: `5.35s` → **`5.11s`**；`v_r` 缓存命中率 **`87.9%–90.1%`**（`58/66`–`73/81`）。
* 剔除 `call #1` `338–364 ms` 冷启动后的稳态分段均值：`avg_dev_ms = 7.32–8.94 ms`、`PCIe H2D+D2H ≈ 3.56–4.01 ms`、`avg_copy_ms = 3.22–3.97 ms`（较 `3.95–5.01 ms` 降 **~20–25%**）。

**（2）零中转直写版 `qecann_vloc_psi_3d_sparse`（`-fopenmp`）**：删掉 Fortran 全部 5 个中转数组，直接按 `igk`/`nl` 在 ACL 锁页内存里并行清零 + 散射/收集：
* 总能量 **`-183.57309169 Ry`**（逐位一致，0 精度损失）；`avg_copy/pack_ms` `3.95–5.01 → 0.88–1.07 ms`（`4.5×`）；`avg_tot_ms` `14.19–17.14 → 11.55–13.83 ms`（`-20%`）。
* `vloc_psi` `2.87s / 2.74s` → `2.28s / 2.36s`；`electrons` `6.80s / 3.35s` → `6.40s / 2.89s`；`PWSCF` `9.26s / 5.35s` → `8.61s / 4.83s`。
* 核实 `vloc_psi` 实际稳态总耗时仅 `~0.88s`（`70 × 12.6 ms`），其余 `~1.48s` 为 `call #1` 一次性 `aclInit` + `aclrtMallocHost`/`Malloc` + OpAPI 编译冷启动。

**（3）11-op 5D 融合分块 `aclnnMm`（`[B, D1, D2, 2, D3]`，负号折入 $W_{\text{blk}}$）** —— 把原本 **46 次** ACL 算子调用压缩为 **11 次**（`6` 次 `aclnnMm` + `4` 次 `perm5` + `1` 次 `mulV5`），HBM 流量从 `~7.3 GB` 降至 `~2.1 GB/call`：

| 指标 | 5D 融合前 | 5D 融合后 | 变化 | 基线口径 |
| --- | ---: | ---: | ---: | --- |
| ACL 算子调用 / call | 46 | **11** | **-76%** | 融合前 |
| HBM 流量 / call | `~7.3 GB` | **`~2.1 GB`** | **-71%** | 融合前 |
| `avg_dev_ms`（纯 NPU 稳态） | `7.17–8.83` | **`3.75–4.54`** | **1.91–1.95×** | 对零中转直写版 |
| `avg_copy/pack_ms`（H2D/D2H + pack） | `3.95–5.01` | **`0.89–1.06`** | **4.5×** | 对原始 Fortran 5 中转数组版 |
| `avg_tot_ms`（端到端稳态，含 PCIe `280 MB` + pack/unpack） | `14.19–17.14` | **`7.81–9.11`** | **1.88×** | 对原始 Fortran 5 中转数组版 |

* `pw.x` 端到端（融合前后，`-np 4 -nk 4`）：`vloc_psi` `2.74s → 2.09s`（`-0.65s`）、`electrons` `3.35s → 2.64s`（`-0.71s`）、`PWSCF` `5.35s → 4.55s`（`-0.80s`，`-15.0%`）；`! total energy` 由 `-183.57309169 Ry` 变为 `-183.57309185 Ry`（差 `-1.6e-7 Ry`，纯 FP32 累加顺序差异）。
* 稳态占比（`dev=0, calls=71`）：NPU 设备 `4.46 ms`（50.4%）+ PCIe `3.42 ms`（38.6%，有效 `81.9 GB/s`）+ OpenMP pack/unpack `0.97 ms`（11.0%）；**70 次稳态调用总计仅 `0.62s`**（`0.62/70 ≈ 8.85 ms/call`）。
* 至此 `dftAxis` 融合路线完成：设备侧不再是唯一大头，`avg_tot - avg_dev ≈ 4 ms` 来自 PCIe 与 Host 稳态开销，再压收益已进入边际区。

### 2.6 双 Die 自动负载均衡（`OMPI_COMM_WORLD_LOCAL_RANK % devCount`）

* **4 原子 `bench_c_dense.in` 双 Die 对比**（`dev=0` / `dev=1` 均已启用）：
  * 单卡 P2 (`-np 4 -nk 4`): `electrons = 1.99s / 1.05s`，`vloc_psi = 2.40s / 2.43s`，`PWSCF = 4.08s / 3.22s`（`-45.89336159 Ry`）。
  * 双卡 P2 (`-np 2 -nk 2`, 每 Die 1 rank): `electrons = 1.54s / 2.68s`，`vloc_psi = 1.15s / 2.47s`，`PWSCF = 2.64s / 4.39s`（`-45.89336169 Ry`）。
  * 双卡 P2 (`-np 4 -nk 4`, 每 Die 2 rank): `electrons = 2.05s / 1.28s`，`vloc_psi = 2.40s / 2.13s`，`PWSCF = 4.01s / 2.93s`（**`-9.0%`**，`-45.89336159 Ry`）。
* 16 原子超胞的最终加速数据（双 Die，11-op 融合版）见 §0.1 / §2.7。

### 2.7 同构 CPU 基线对账（已完成）

**环境：** 16 核 ARM CPU 上未打补丁的 `pw_cpu.x`（`FFTW3`，`-np 4 -nk 4 × OMP=4`）对 `bench_c_super16.in`；910C 侧为 1×910C 双 Die、11-op 融合版、同输入同参数。数据表见 §0.1。

**结论：**
* 端到端 `PWSCF` **WALL `3.20×`**（`14.57s → 4.55s`，含一次性冷启动 `~1.47s`）；`electrons` WALL **`4.81×`**；`vloc_psi` 71 次调用 WALL `4.45×`（CPU 时间 `16.90×`）；**单次稳态 `vloc_psi` 墙钟 `131.0 → 8.85 ms/call`（`14.8×`）**。
* `fftw` 调用 `4,728`（`10.29s` WALL）→ **`0`**：电子结构 3D FFT 完全脱离 FFTW3。
* 精度门禁：CPU 与 910C 的总能量差 `-7.02e-6 Ry`（`-6.0 µeV/atom`）。
* 复现脚本：`qe_bridge/fft/run_cpu_baseline.sh`（先校验 `pw.x` 二进制无 `qecann` 符号，再跑、落盘 `cpu_super16.log`）+ `qe_bridge/fft/parse_pw_timing.py`（解析 `pw.x` 计时行与总能量）。

**下一步测量：** `relax` 多步稳态可摊薄 `~1.47s` 冷启动，端到端 `PWSCF` WALL 倍数预计高于 `3.20×`，需补测以给出纯稳态的端到端加速比。

---

## 3. 主线 A 附件：Quantum ESPRESSO 7.3.1 联调 Layer 0 & Layer 1（DFT-D3 侧）

在 `A3_iRB2f` 容器内以经典 `./configure --enable-openmp --enable-parallel && make pw -j32` 编译 QE `7.3.1`（`gfortran 9.4.0` + `OpenBLAS` + `FFTW3` + `OpenMPI`），并将已验证的 `KernelD3Zero3D` 封装为持久化 ACL 会话动态库 `qe_bridge/libqecann_d3.so`（`dav-2201`，零 `camodel`），通过 `iso_c_binding` 接入 `dft-d3/core.f90` 的 `pbcedisp(version==3)` 两体计算。

* **Fortran 独立烟测（`qecann_d3_test.f90`）**：`rc=0`，`E6 diff=3.62e-12`、`E8 diff=9.06e-12`。
* **端到端 `pw.x` SCF（`test-suite/pw_vdw/vdw-d3-local.in`，石墨 4 原子，`input_dft='PBE'`）**：

| 模式 | `DFT-D3 Dispersion` | `! total energy` | NPU 2-body pair 数 | NPU Kernel (ms) | `energy_dftd3` | `force/stres_dftd3` | `PWSCF` 总墙钟 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| CPU 基线（`-np 4`） | `-0.02692854 Ry` | `-43.26576482 Ry` | — | — | `0.55s` | `0.76s / 0.76s` | `2.13s` |
| 910C 联调（`-np 1`） | **`-0.02692854 Ry`** | `-43.26576481 Ry` | `157,092` | **`0.04336`** | `1.78s` | `1.70s / 1.70s` | `5.62s` |
| 910C 联调（`-np 4`） | **`-0.02692854 Ry`** | **`-43.26576482 Ry`** | 4 rank 合计 `157,092` | `0.0240–0.0315` | `2.39s` | `0.77s / 0.76s` | `3.99s` |

* 官方参考 `benchmark.out.git.inp=vdw-d3.in` 色散能为 **`-0.02692854 Ry`**，`-np 4` 下色散能与总能量均与 CPU 基线**逐位一致**。
* 当前 `energy_dftd3` 的额外墙钟来自首次 `aclInit`（多进程并发竞争），后续多步 `relax` / `vc-relax` / MD 可完全复用持久化 ACL 上下文。
* 定位：主线 A 的“正确性附件”——证明 QE 侧桥接 ABI（`iso_c_binding` + 持久 ACL 会话）可行；不作为性能主张。

---

## 4. 方法论验证 B：VASP 6.5.1 `IVDW=11` DFT-D3 的 Ascend C 位级复现

> 定位：**垫脚石与可复用方法论**。产出是“证明国产 AI 芯片上能位级复现生产级 DFT 代码的某个物理模块”，包括参数提取、Ascend C 算子设计、全受力对账、截断收敛归因；**不主张** D3 端到端加速收益。

### 4.1 VASP 6.5.1 参数与源码核对要点

#### 4.1.1 全局常数与阻尼参数（`IVDW=11`）

* `AUTOA = 0.529177249`、`RYTOEV = 13.605826`、`AUTOEV = 2.0 * RYTOEV = 27.211652`
* `S6 = 1.0`、`S8 = 0.722`、`SR6 = 1.217`、`SR8 = 1.0`、`K1 = 16.0`、`K3 = -4.0`
* 默认截断：`VDW_RADIUS = 50.2022 Å`、`VDW_CNRADIUS = 21.1671 Å`

#### 4.1.2 `PbBiO2Cl` 四元素参数（源自 `d3_params_PbBiClO.json`）

| 元素（Z） | `mxc` | `r2r4_raw` | `rcov_raw`（Bohr，已含缩放因子 $k_2 = 4/3$） |
| --- | --- | --- | --- |
| `O`（8） | 3 | `2.5936168` | `1.58736983` |
| `Cl`（17） | 2 | `3.72932356` | `2.49443835` |
| `Pb`（82） | 5 | `7.26443867` | `3.27552496` |
| `Bi`（83） | 4 | `6.78151984` | `3.42670319` |

* `c6_entries = 105`（对应参考配位数总数 $3+2+5+4=14$ 的对称组合 $\frac{14 \times 15}{2}=105$）。
* `r0ab` 抽样（原始单位 Å，程序内除以 `AUTOA` 转 Bohr）：`O-O = 2.4817`、`Pb-O = 3.1039`、`Bi-Cl = 3.4539`。
* `subdftd3.F` 核对结论：
  * `pbcncoord` 直接用距离平方 $r^2$ 和 `crit_cn` 比较，通过后才开方。
  * `getc6` 采用 `exp(k3 * ((cn1-nci)^2 + (cn2-ncj)^2))` 加权平均；当权重和小于等于 `1.0e-99` 时回退到最近邻 `c6mem`。
  * `pbcedisp`（`version.eq.3`）累加正的 `e6` / `e8`，输出至 `OUTCAR` 时取负并乘 `AUTOEV`。
  * 晶胞周期范围按倒易晶格矢量长度计算：`rep = floor(r_cut * ||b_m||) + 1`，对齐 `SET_CRITERIA`。

### 4.2 `add_test.asc` 当前架构与 CLI

#### 4.2.1 流水线与核函数设计

整条 `pipe` 模式在**同一个 ACL 会话**内完成：

1. **Host**：读取 `d3_params.txt` 与构型文件，构建无序 CN 原子对（`i < j` 取全部晶格偏移；`i == j` 仅取正半空间偏移，每个物理对只存一次，总能量无需再乘 `0.5`）。
2. **`KernelD3CN`（`d3_cn_custom`，FP32）**：输入 `dx, dy, dz, rc, mask`，输出 `fv, dfc`。导数采用 $dfc = k_1 r_c (e^a f_v^2) / r^3$ 以规避 $f_v \to 1$ 时的 FP32 减法抵消。补零哑元为 `dx=10, dy=0, dz=0, rc=0, mask=0`，输出严格归零。片上 UB 估算约 `21 × tileLength × 4 B`（`512` → 42 KB，`1024` → 84 KB）。
3. **Host**：归约 80 个原子的 `CN`，按 `mxc` 查表计算对称 `C6`、`dC6/dCN`、`C8`、`R0` 矩阵（`rcut == rcn` 时直接复用原子对列表）。
4. **`KernelD3Zero3D`（`d3_zero_3d_custom`，FP32）**：输入 `dx, dy, dz, c6, c8, r0`，输出 `e6, e8, fx, fy, fz`。补零哑元为 `dx=10, dy=0, dz=0, c6=0, c8=0, r0=1`，输出严格归零。片上 UB 估算约 `30 × tileLength × 4 B`（`512` → 60 KB，`1024` → 120 KB；估算超过 160 KB 时打印告警）。
5. **Host**：校验 `[realN, padN)` 尾块 `pad_max` 与 `NaN/Inf`，汇总 `E6`、`E8`、`Edisp` 与 80×3 完整原子受力（直接对力 + CN 链式力），写入文本文件并打印分段耗时。

#### 4.2.2 Tiling 与计时

* `BUFFER_NUM = 2`，`ALIGN_ELEMS = 8`（32 B 对齐），`MAX_TILE_LEN = 2048`。
* `D3TilingData` 与 `CNTilingData` 均为 32 字节；核内通过 `compute_block_slice` 将 `totalTiles` 均匀分给 `GetBlockNum()` 个核（余数分给前若干核；`tileCount == 0` 的核直接返回）。
* 使用 `std::chrono::steady_clock` 拆分 `Host load / build+pack / ACL init / alloc / H2D / kernel_wall / D2H / CN reduce+C6 / E&F reduce+write`，并用 `aclrtEvent` 采集设备侧核耗时。

#### 4.2.3 命令行用法

```bash
# 端到端流水线（真机产物 build_910c/add_test）
./build_910c/add_test <POSCAR_OR_CONTCAR> pipe <params_txt> <rcut_A> <rcn_A> <out_forces_txt> <blockDim> <tileLength>

# 单独测 CN / Disp 核（目录需含 meta.txt 与对应 .bin）
./build_910c/add_test <DATA_DIR> cn <blockDim> <tileLength>
./build_910c/add_test <DATA_DIR> disp <blockDim> <tileLength>
```

### 4.3 已验证基线与真机实测数据

#### 4.3.1 全截断 Python FP64 对账 VASP `OUTCAR`（`50.2022 Å / 21.1671 Å`）

`rep_cn = (3, 2, 1)`，`rep_vdw = (7, 3, 2)`：

| 构型 | 无序对数 | `CN` 范围 | `E6` (eV) | `E8` (eV) | `Edisp` (eV) | `OUTCAR Edisp` | `max\|F_dir\| / F_CN / F_tot` (eV/Å) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `POSCAR` | `399,140` | `[0.7788, 6.9548]` | `-4.12440` | `-5.93493` | **`-10.05933`** | `-10.05933` | `0.06398 / 0.02323 / 0.06934` |
| `CONTCAR` | `399,486` | `[0.7789, 7.0189]` | `-4.23569` | `-6.11324` | **`-10.34893`** | `-10.34893` | `0.06400 / 0.09138 / 0.09604` |

*(注：完整总受力通过 FP64 中心有限差分 `h=1e-5 Bohr` 交叉验证，`POSCAR` 上 `Pb(0)=1.053e-10`、`Bi(16)=1.183e-10`、`Cl(32)=1.065e-10`、`O(48)=1.573e-10 eV/Å`。)*

#### 4.3.2 Ascend C 仿真器（`dav-3510`）验证结果

| 模式 / 构型（`rcut / rcn = 6.0 / 6.0 Å` 除非注明） | 配置 | `realN / padN` | `Edisp` (eV) | 核心误差 vs FP64 | `Total tick` / 实耗 |
| --- | --- | --- | --- | --- | --- |
| `disp` 独立（`POSCAR`, `rcn=21.1671 Å`） | `b4t128` | `1246 / 2048` | `-7.259874` | `dE=+9.196e-08 eV`；直接力 `2.592e-08 eV/Å` | `11467` / `60.0 s` |
| `cn` 独立（`POSCAR`） | `b4t128` | `1246 / 2048` | — | `fv=3.544e-07`、`dfc=1.036e-07`、`CN=7.005e-07` | `8563` / `41.3 s` |
| `pipe`（`POSCAR`） | `b4t128` | `1246 / 2048` | `-7.260185` | `F_max=4.685e-08 eV/Å`、`net_drift` 约 `2e-17` | `20053` / `~101 s` |
| `pipe`（`CONTCAR`） | `b4t128` | `1286 / 2048` | `-7.473916` | `F_max=4.684e-08 eV/Å`、`net_drift` 约 `3e-17` | `20051` / `~102 s` |
| `pipe` 动态回归（`POSCAR`） | `b8t512` | `1246 / 1536` | `-7.260185` | `F_max=4.685e-08 eV/Å`、`vs_b4t128=0.000e+00` | — |
| `pipe` 动态回归（`POSCAR`） | `b32t1024` | `1246 / 2048` | `-7.260185` | `F_max=4.685e-08 eV/Å`、`vs_b4t128=0.000e+00` | `16750` / `74.0 s` |

#### 4.3.3 真机 Ascend 910C（`Ascend910_9362` / `dav-2201`）验证与性能剖析

**（1）精度对账（`blockDim=20, tileLen=1024`, `UB_est=(84/120 KB)`, 全部 `pad_max=0.00e+00`）**

| 构型 / 截断 | `CN` / `Disp` 对数（`pad` / `tiles`） | `CN` 范围 | `E6` / `E8` / `Edisp` (eV) | `max\|F_dir\| / F_CN / F_tot` (eV/Å) | `CN` / `Disp` event (ms) | `Disp` 吞吐 (Mpairs/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `POSCAR` `6.0 / 6.0 Å` | `1,246` (`2048`/`2`) / `1,246` (`2048`/`2`) | `[0.774237, 6.938438]` | `-2.113348` / `-5.146838` / **`-7.260186`** | `0.067322 / 0.018715 / 0.070999` | `0.9337` / `0.0158` | `78.761` |
| `POSCAR` `50.2022 / 21.1671 Å` | `30,770` (`31744`/`31`) / `399,140` (`399360`/`390`) | `[0.778844, 6.954783]` | `-4.124395` / `-5.934931` / **`-10.059326`** | `0.063985 / 0.023233 / 0.069340` | `0.9387` / `0.0462` | `8631.921` |
| `CONTCAR` `50.2022 / 21.1671 Å` | `30,874` (`31744`/`31`) / `399,486` (`400384`/`391`) | `[0.778875, 7.018896]` | `-4.235695` / `-6.113240` / **`-10.348935`** | `0.063997 / 0.091375 / 0.096044` | `0.9396` / `0.0483` | `8277.787` |

* 三组 `net_drift` 分别为 `(2.60e-18, 6.68e-17, -3.47e-17)`、`(1.87e-16, -2.14e-16, 5.78e-16)`、`(-1.67e-16, -2.71e-16, -4.16e-17) eV/Å`。
* 全截断 `Edisp` 与 VASP `OUTCAR`（`-10.05933` / `-10.34893 eV`）报告位数完全吻合，`CN` 与三项力峰值均与 FP64 基线一致。
* **`POSCAR` 全截断 `b20t1024` 分段耗时（ms）：**
  `Host load=0.250`、`CN build+pack=1.466`、`ACL init=704.551`、`CN alloc=0.030`、`CN H2D=0.114 (0.605 MB)`、`CN event=0.9387 (wall=1.058)`、`CN D2H=0.032 (0.242 MB)`、`CN reduce+C6=1.214`、`Disp build+pack=12.124`、`Disp alloc=2.837`、`Disp H2D=0.623 (9.141 MB)`、`Disp event=0.0462 (wall=3.523)`、`Disp D2H=0.245 (7.617 MB)`、`E/F reduce+write=2.894`、`Total excl. init=26.653`、`Total incl. init=731.204`。

**（2）`POSCAR` 全截断（`399,140` 对）`blockDim × tileLen` 扫描**

全部 10 组能量结果逐位一致：`E6=-4.124395`、`E8=-5.934931`、`Edisp=-10.059326 eV`。

| `blockDim` | `tileLen` | `CN` event / wall (ms) | `Disp` event / wall (ms) | `CN` 吞吐 (Mpairs/s) | `Disp` 吞吐 (Mpairs/s) | `Total` 不含 init (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 512 | `0.9409` / `1.107` | `0.1212` / `0.964` | `32.703` | `3293.778` | `22.941` |
| 8 | 1024 | `0.9400` / `1.139` | `0.0877` / `0.150` | `32.733` | `4552.236` | `23.302` |
| 16 | 512 | `0.9371` / `1.187` | `0.0698` / `0.312` | `32.835` | `5715.063` | `22.913` |
| 16 | 1024 | `0.9387` / `1.143` | `0.0525` / `3.849` | `32.781` | `7596.878` | `27.076` |
| 20 | 512 | `0.9377` / `1.206` | `0.0585` / `3.657` | `32.814` | `6827.574` | `26.880` |
| 20 | 1024 | `0.9398` / `1.163` | `0.0469` / `0.189` | `32.740` | `8503.196` | `23.177` |
| 32 | 512 | `0.9402` / `1.107` | `0.0449` / `0.594` | `32.728` | `8881.620` | `22.806` |
| 32 | 1024 | `0.9388` / `1.339` | `0.0393` / `0.356` | `32.777` | `10161.405` | `23.361` |
| 40 | 512 | `0.9411` / `1.143` | `0.0439` / `3.938` | `32.696` | `9096.171` | `26.669` |
| **40** | **1024** | **`0.9320` / `1.731`** | **`0.0347` / `0.210`** | **`33.015`** | **`11495.968`** | **`23.884`** |

**瓶颈结论：**
* **`b40t1024` 为当前最优**：吃满 `Ascend910_9362` 全部 **40 个 Vector Core**；`tileLen=1024` 在每个 `blockDim` 下均明显优于 `512`（快 14%–38%）。
* **`CN` 的 `~0.938 ms` 实为首次冷启动开销**：在 `1,246` → `30,874` 对以及 `8` → `40` 核范围内几乎恒定，非计算耗时。
* **端到端第一瓶颈在 Host**：`Total excl. init` 约 `22.8 ~ 23.9 ms`（无抖动时），其中 `Host build+pack Disp` 占 **`~12.1 ms`（~45.5%）**，比真机 `Disp Kernel`（`0.0347 ms`）慢约 **350 倍**。个别 `Disp wall` 跳到 `3.6 ~ 3.9 ms` 属单次未预热调度抖动。

#### 4.3.4 多体系真实 VASP 回归对账与规模缩放（`Ascend910_9362`, `b40t1024`）

使用统一 13 元素参数表 `d3_params_all13.txt`（覆盖 `H/C/N/O/S/Cl/Ti/Ru/Pd/In/Au/Pb/Bi`，`max(mxc)=5`）与 `run_vasp_suite.py`，一次性跑通全部 **8 个真实算例 / 16 组构型（16/16 PASS）**；全语料扫描的 104 个算例均为 `IVDW=11`（`GGA=PE`，默认 `VDW_*`）。

| 算例 | 构型 | NIONS | Disp 对数 | `Edisp` NPU (eV) | `Edisp` OUTCAR (eV) | 差值 (eV) | `HostPack` (ms) | `Disp` event (ms) | `Disp` 吞吐 (Mpairs/s) | `Total` 不含 init (ms) | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `01_PbBiO2Cl_bulk_20atoms_ivdw11` | POSCAR | 20 | `271,740` | `-3.559438` | `-3.55944` | `+2.00e-06` | `7.984` | `0.0308` | `8817.002` | `17.386` | OK |
| `01_PbBiO2Cl_bulk_20atoms_ivdw11` | CONTCAR | 20 | `264,972` | `-3.502684` | `-3.50268` | `-4.00e-06` | `7.961` | `0.0337` | `7867.340` | `17.370` | OK |
| `02_thiophene_mol_9atoms_ivdw11` | POSCAR | 9 | `3,060` | `-0.051450` | `-0.05145` | `+0.00e+00` | `0.108` | `0.0183` | `167.396` | `3.258` | OK |
| `02_thiophene_mol_9atoms_ivdw11` | CONTCAR | 9 | `3,060` | `-0.051524` | `-0.05152` | `-4.00e-06` | `0.111` | `0.0190` | `160.883` | `3.347` | OK |
| `03_PbBiO2Cl_slab_80atoms_ivdw11` | POSCAR | 80 | `399,140` | `-10.059326` | `-10.05933` | `+4.00e-06` | `11.609` | `0.0367` | `10869.826` | `27.269` | OK |
| `03_PbBiO2Cl_slab_80atoms_ivdw11` | CONTCAR | 80 | `399,486` | `-10.348935` | `-10.34893` | `-5.00e-06` | `11.628` | `0.0368` | `10843.811` | `24.076` | OK |
| `04_PbBiO2Cl_BA_slab_97atoms_ivdw11` | POSCAR | 97 | `423,950` | `-10.658353` | `-10.65835` | `-3.00e-06` | `13.414` | `0.0408` | `10401.129` | `28.263` | OK |
| `04_PbBiO2Cl_BA_slab_97atoms_ivdw11` | CONTCAR | 97 | `423,887` | `-10.633853` | `-10.63385` | `-3.00e-06` | `13.417` | `0.0368` | `11512.412` | `28.548` | OK |
| `05_Ru_PbBiO2Cl_CH2OH_slab_99atoms_ivdw11` | POSCAR | 99 | `433,432` | `-9.202353` | `-9.20235` | `-3.00e-06` | `12.267` | `0.0361` | `11999.778` | `27.664` | OK |
| `05_Ru_PbBiO2Cl_CH2OH_slab_99atoms_ivdw11` | CONTCAR | 99 | `433,356` | `-9.217481` | `-9.21748` | `-1.00e-06` | `12.656` | `0.0379` | `11440.232` | `27.952` | OK |
| `06_TiO2_slab_sp_179atoms_ivdw11` | POSCAR | 179 | `981,718` | `-19.397563` | `-19.39756` | `-3.00e-06` | `25.965` | `0.0626` | `15672.383` | `61.469` | OK |
| `06_TiO2_slab_sp_179atoms_ivdw11` | CONTCAR | 179 | `981,718` | `-19.397563` | `-19.39756` | `-3.00e-06` | `25.642` | `0.0601` | `16323.878` | `61.030` | OK |
| `07_TiO2_Pd9In2_thiophene_slab_199atoms_ivdw11` | POSCAR | 199 | `1,209,021` | `-24.254460` | `-24.25446` | `+0.00e+00` | `32.206` | `0.0736` | `16417.994` | `74.819` | OK |
| `07_TiO2_Pd9In2_thiophene_slab_199atoms_ivdw11` | CONTCAR | 199 | `1,209,021` | `-24.254481` | `-24.25448` | `-1.00e-06` | `32.490` | `0.0738` | `16386.839` | `74.730` | OK |
| `08_TiO2_Pd9Au2_pCNB_slab_204atoms_ivdw11` | POSCAR | 204 | `1,269,171` | `-24.987997` | `-24.98800` | `+3.00e-06` | `33.822` | `0.0764` | `16603.493` | `79.620` | OK |
| `08_TiO2_Pd9Au2_pCNB_slab_204atoms_ivdw11` | CONTCAR | 204 | `1,269,179` | `-24.936824` | `-24.93682` | `-4.00e-06` | `33.870` | `0.0764` | `16616.641` | `81.966` | OK |

**吞吐缩放规律与瓶颈结论：**
* **NPU 算力随规模显著提升**：`3K` 对（`0.0183 ms`）受 launch 下限支配；`399K–433K` 对达 `10.4–12.0 Gpairs/s`；**`982K–1.27M` 对爬升至 `15.7–16.62 Gpairs/s`**（`0.060–0.076 ms`），仍未饱和。
* **精度跨元素稳定**：全部 16 组 `|ΔEdisp| <= 5.00e-06 eV`，达到 VASP `OUTCAR` 5 位小数打印精度上限。
* **Host 侧瓶颈随规模线性放大**：在 `204` 原子（`1.27M` 对）上，`HostPack` 高达 **`33.87 ms`（占 `Total` 的 `41.3%`）**，比 `Disp Kernel`（`0.0764 ms`）慢约 `443 倍`；同时 `Total - HostPack` 从 `399K` 对时的 `~12.5 ms` 涨至 **`~48.1 ms`**，说明 `alloc`、`H2D`/`D2H` 与 Host 归约/写出在大体系上同样需要优化。

#### 4.3.5 P1 优化对比：锁页内存 + 预热测速（`08` 算例 `CONTCAR`, `204` 原子, `1,269,179` 对, `b40t1024`）

通过将全部 H2D 输入改为 `aclrtMallocHost` 锁页内存并直接原地 pack、将启动核数裁剪为 `std::min(blockDim, tiles)`，并支持 `D3_WARMUP` / `D3_REPEAT` 环境变量（`D3_WARMUP=5 D3_REPEAT=20`）剥离首次冷启动：

| 指标 | 优化前（pageable，单次冷启动） | P1 后（pinned + `warmup=5, repeat=20`） | 变化 |
| --- | ---: | ---: | ---: |
| `Disp H2D` (`29.063 MB`) | `9.430 ms`（`3.08 GB/s`） | **`0.637 ms`（`45.6 GB/s`）** | **快 14.8×** |
| `Disp D2H` (`24.219 MB`) | `0.621 ms`（`39.0 GB/s`） | **`0.598 ms`（`40.5 GB/s`）** | 稳在满速 |
| `CN Kernel` (event) | `0.9379 ms`（`102.8 Mpairs/s`） | **`0.0137 ms`（`7014.0 Mpairs/s`）** | **实锤冷启动，真耗时仅 13.7 µs** |
| `Disp Kernel` (event) | `0.0759 ms`（`16721.7 Mpairs/s`） | **`0.0580 ms`（`21870.0 Mpairs/s`）** | **吞吐 +30.8%** |
| `CN H2D` (`1.855 MB`) / `D2H` (`0.742 MB`) | `0.229` / `0.055 ms` | `0.155` / `0.056 ms` | H2D -32.3% |
| `Disp alloc`（含锁页分配） | `7.593 ms` | `20.966 ms` | 一次性分配，轨迹复用后可归 `0` |
| `Edisp` / `pad_max` | `-24.936824 eV` / `0.00e+00` | **`-24.936824 eV` / `0.00e+00`** | **逐位一致** |

* **稳态 NPU + PCIe 全链路仅 `1.518 ms`**：`CN`（`0.155 + 0.0137 + 0.056 = 0.225 ms`）+ `Disp`（`0.637 + 0.0580 + 0.598 = 1.293 ms`）；而 Host 端（`CN pack 5.249` + `C6 6.279` + `Disp pack 35.657` + `E/F reduce+write 11.409`）合计 **`58.594 ms`**，**比整个 NPU+PCIe 往返慢 38.6×**。
* *(注：单次命令 `Total excl. init` 为 `126.980 ms` 是因包含 `25` 次预热/重复 launch 墙钟与一次性锁页分配 `+13.4 ms`；常驻轨迹复用模式下两项均不计入单步耗时。)*
* `CN` / `Disp` 平均 `wall` 为 `0.910 ms` / `0.904 ms`（`CN pairs: real=96,436 pad=97,280 tiles=95 active_blk=40`）。

### 4.4 截断收敛规律与 `F_CN` 物理结论

* **`POSCAR` `Edisp` 收敛（相对 `50.2022 Å = -10.05933 eV`）：** `6 Å`（`1,246` 对，`+2.79945 eV`）、`8 Å`（`2,922`，`+0.92633`）、`10 Å`（`5,258`，`+0.35376`）、`12 Å`（`8,416`，`+0.18197`）、`16 Å`（`16,648`，`+0.05711`）、`20 Å`（`26,974`，`+0.02809`）。
* **`POSCAR` `CN` 收敛（相对 `21.1671 Å`）：** `5 Å`（`4.365e-02`）、`6 Å`（`1.817e-02`）、`8 Å`（`5.527e-03`）、`10 Å`（`2.633e-03`）、`12 Å`（`1.707e-03`）。
* **`CONTCAR` `6.0 Å` 下 `max|F_CN|` 低估 39.2%（`0.05552` vs `0.09138 eV/Å`）的根因：**
  * 约 **95.8%** 来自截断 `rcut`（缺失 `6–16 Å` 的标量 `dE/dCN` 长程尾巴；`<= 6 Å` 仅覆盖 `Pb(14)` 的 `+0.03375 eV` 中的 `61.7%`）；仅约 **2.6%** 来自截断 `rcn`。
  * 峰值原子为对称等价的 `Pb(14)` / `Pb(8)`（全截断 `CN=3.3667`），其 `O(76)`（`r/rc=0.982`）、`Cl(44)`（`0.958`）、`Bi(31)`（`1.004`）、`Bi(29)`（`1.020`）四根键均落在陡峭 Fermi 过渡区（`fv=0.421–0.667`）且 `z` 向分力同向叠加。
  * `dE/dCN` 按 $1/r^6$ 标量衰减且无方向抵消，收敛慢于按 $1/r^7$ 衰减的直接力（`rcut=20 Å` 时 `err_CN=4.91e-4`、`err_dir=9.24e-6 eV/Å`）。
* **工程折中建议：** 正式对账保持 `50.2022 / 21.1671 Å`；若需实用折中，可将 `rcn` 与 `rcut` 解耦——`rcn=6–8 Å + rcut=12 Å`（总力误差约 `2 meV/Å`）或 `rcn=10–12 Å + rcut=16–20 Å`（总力误差小于 `1 meV/Å`）。

---

## 5. 已知坑点与注意事项

1. **`aclrtEvent` 仅在仿真器上失效**：`dav-3510` 仿真器会打印 `NOT SUPPORT TASK TYPE 6` 并返回 `0.0000 ms`；在 `Ascend910_9362` 真机上已确认可正常采集设备侧核耗时。
2. **A3 容器默认 `LD_LIBRARY_PATH` 含仿真库路径**：环境最前面挂了 `tools/simulator/Ascend910B1/lib`，真机编译后建议用 `ldd` 检查确认未链接 `camodel`。
3. **A3 容器初始 `d3_params.txt` 实为 JSON 原文**：直接跑会因 `load_params_txt` 解析第一行失败导致 `p.nElem` 未初始化并抛出 `std::length_error: vector::_M_default_append`。已备份为 `d3_params_PbBiClO.json` 并转换为 **115 行**纯文本格式（1 行常数 + 4 行元素 + 4 行 `r0ab` 矩阵 + 1 行计数 `105` + 105 行 `c6`）。
4. **`Ascend910_9362` 的 UB 上限为 192 KB（`196608 B`）**：`KernelD3Zero3D` 在 `tileLength=1024` 估算约 `120 KB`（安全），**不要使用 `tileLength=2048`**（估算约 `240 KB`，会超 UB）。
5. **小数据时避免拉起空闲核（已修复）**：`run_pipeline` 已改为 `std::min(blockDim, tiles)`。
6. **默认链接脚本不带 `-lm`**：Host 端调用 `std::sqrt` / `std::floor` 等 libm 函数会报 `undefined symbol`；目前通过手写 `exp_neg`、`cbrt_pos` 和平方循环避开依赖。
7. **`c6Idx` 维度限制**：`add_test.asc` 使用 stride `5`，要求所有元素 `max(mxc) <= 5`；当前全部 13 种元素已由 `extract_d3_any.py` 校验通过（最大为 `C` 和 `Pb`，均等于 5）。
8. **`check_d3_cn_force.py` 没有 `if __name__ == "__main__":` 保护**：复用函数请只导入 `export_pbbiocl.py`。
9. **WebIDE 终端长文本粘贴易错位**：长文件优先使用文件树直接上传，或拆成短命令执行。
10. **QE 侧补丁全部基于 `.bak` 原文生成**：`patch_qe_vloc.py` 与 `patch_qe_vloc_sparse.py` 互为替代（后者为零中转直写版，直接覆盖 `vloc_psi.f90`），重复执行只会重打不会叠加，顺序见 `qe_bridge/fft/PATCHES.md`。**回滚 = 从 `.bak` 还原后 `make pw`。**
11. **CPU 基线必须验证二进制未被污染**：打过补丁的 `pw.x` 仍会打印 CPU 侧计时（只是 `vloc_psi` 里已无 FFTW），拿它当基线会虚高加速比。`run_cpu_baseline.sh` 通过 `nm` 检查 `pw.x` 不含 `qecann` 符号，命中即退出。

---

## 6. 路线图（按 ROI）

1. **（P0）`relax` 多步稳态 `pw.x` 对账**：在 16 原子超胞或更大体系上跑 5~10 个离子步，摊薄 `~1.47s` 冷启动，给出纯稳态端到端加速比（预期高于 `3.20×`）。
2. **（P1）相关工作查新**：Ascend 上 QE / 平面波 DFT 卸载的已有工作清单、体系规模/加速比/精度对照，定稿主结果表述。
3. **（P2）更大体系 `ZGEMM` 卸载**：32+ 原子、`nbnd ≥ 80` 时 `calbec` / `add_vuspsi` / `cegterg` 占比抬升后，复用 Cube Core `aclnnMm` 卸载 `ZGEMM`。
4. **（P2，已完成）5D 融合 `aclnnMm`（46→11 ops）**、同构 CPU 基线（§2.7）——本轮收口。
5. **（P3，低优先）D3 备用方向**：仅当需要展示 D3 端到端收益时，才做 `08` 算例 305 步 `XDATCAR` 常驻轨迹模式 + 纯 C++ `-O2` 基线；否则停在 §4 的方法论验证即可。
6. **（可选）** Ascend 950 真机对齐：若 GitCode `950 尝鲜` 审批通过，用 `dav-3510` 真机再补一轮与 `910_9362` 的横向对比。

---

## 7. 复现入口（命令速查）

```bash
# --- 主线 A：构建 NPU 库（A3 容器，dav-2201）---
cd /mnt/workspace/qe_ascend/qe_bridge/fft && mkdir -p build && cd build
ASCEND_INSTALL_PATH=/home/developer/Ascend/cann-9.0.0 \
  cmake -DNPU_ARCH=dav-2201 .. && make -j8          # 产出 libqecann_vloc.so

# --- 主线 A：打 QE 补丁（顺序见 PATCHES.md，每步自动备份 .bak）---
cd /mnt/workspace/qe_ascend/qe_bridge/fft
python3 patch_qe_vloc_sparse.py    # vloc_psi.f90：零中转直写 + 5D 融合 aclnnMm
python3 patch_qe_sumband.py        # sum_band.f90：invFFT3D + |psi|^2 卸载
#（libqecann_d3.so 联调走 ../patch_qe_d3.py）

# --- 主线 A：910C 跑 pw.x ---
cd /mnt/workspace/qe_ascend/qe_bridge
OMP_NUM_THREADS=4 mpirun -np 4 pw.x -nk 4 -in bench_c_super16.in > npu_super16.log

# --- 主线 A：同构 CPU 基线（未打补丁的 QE，零改代码）---
cd /mnt/workspace/qe_ascend/qe_bridge
PW_X=/path/to/unpatched/q-e/bin/pw.x bash fft/run_cpu_baseline.sh bench_c_super16.in 4 4 4
python3 fft/parse_pw_timing.py fft/cpu_super16.log     # 解析 pw.x 计时行与总能量

# --- 方法论 B：910C 真机 D3 对账 ---
cd /mnt/workspace/add_test && D3_WARMUP=5 D3_REPEAT=20 \
  ./build_910c/add_test CONTCAR pipe d3_params.txt 50.2022 21.1671 out.txt 40 1024
python3 run_vasp_suite.py --manifest datasets/manifest.csv   # 批量 8 算例 16 构型对账
```
