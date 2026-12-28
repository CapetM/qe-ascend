# qe-ascend

**在华为昇腾 Ascend 910C 上加速 Quantum ESPRESSO 7.3.1（`pw.x`）平面波 DFT 电子结构计算**

[English README](README_EN.md) | [License: MIT](LICENSE) | **QE `7.3.1`** · **CANN `9.0.0`** · **Ascend 910C (`dav-2201`)**

`qe-ascend` 是一个轻量级、非侵入式的昇腾 CANN 卸载加速库（`libqecann_vloc.so` + 定制 AscendC 算子库 `libqecann_scatter.so`）。它只需对上游 Quantum ESPRESSO `7.3.1` 源码施加 3 个极简 Python 补丁，即可将 `pw.x` 中最耗时的五大计算热点卸载至 **Ascend 910C Cube Core 与 Vector Core**，在不改变任何物理算法的前提下实现端到端加速，并将 CPU `fftw` 调用降至 **`0`**。

---

## 核心亮点

- **显著的真实端到端加速（对比 40 核纯 MPI 最优 CPU）**：在 128 原子石墨超胞上（含 `rotate_wfc_k` 初始化卸载），含冷启动的端到端 `PWSCF` 为 `51.45s` vs CPU `171.56s`（总墙钟 **`3.33×`** / **同 10 步归一化 `~3.05×`**），`wfcinit` 从 `14.83s` 降至 **`7.88s`**（Host CPU `-84.9%`），总 Host CPU 消耗降低 **`66%`**。
- **科研级物理精度与全场景验证**：涵盖绝缘体/半金属、**超软赝势（USPP）重过渡金属（Au32）**、**多物种催化表面（Rh(111)+N 10 步 BFGS 弛豫）** 与 **自旋极化铁磁体（Fe16, `nspin=2`）**；全量总能量误差稳定在 **`-6.0 ~ +3.08 µeV/atom`**，逐原子力最大偏差 **`4.2×10⁻⁷ ~ 4.5×10⁻⁶ Ry/bohr`**，费米能级与磁矩与 CPU 精确一致。
- **定制 AscendC 40 核融合算子**：自研 `qecann_scatter.asc` 将 40 核 UB 突发清零与行缓冲 MTE3 散射融为单 kernel，绕开 `aclnnScatter`（`~250 ms`）与 `aclrtMemsetAsync`（`16.2 ms`）双重瓶颈，将 G 空间散射 + 紧凑 H2D 压至 **`5.12 ms`（`max_err = 0.0`）**。
- **安全回退、开箱即用**：内置非共线 `nspin=4` 防护、原子多批提交与异常自动回退 CPU 路径，确保任何边界场景下都不会引发 MPI 挂死或双计数错误。

---

## 工作原理

传统的平面波 DFT（`pw.x`）瓶颈集中在 3D FFT（`vloc_psi_k`、`sum_band_k`）与大矩阵乘（`calbec_k`、`add_vuspsi_k`、`cegterg ZGEMM`）。`qe-ascend` 通过三项核心软硬件协同优化把这些计算映射到昇腾 910C 的算力甜点区：

```mermaid
flowchart LR
    QE["Quantum ESPRESSO 7.3.1 (pw.x)"] --> P1["vloc_psi_k / sum_band_k"]
    QE --> P2["calbec_k / add_vuspsi_k / cegterg"]
    P1 --> S["AscendC 40 核融合清零 + UB 行缓冲散射\n(libqecann_scatter.so, 60x 紧凑 H2D)"]
    S --> C1["5D 分块矩阵乘 3D FFT\n(Cube Core aclnnMm, 46 -> 11 ops)"]
    C1 --> G["aclnnIndexSelect 紧凑 Gather\n/ 设备端 |psi|^2 规约 (60x 紧凑 D2H)"]
    P2 --> C2["vkb 128-bit 哈希缓存 + 分离实虚部 ZGEMM\n(USPP 自适应混合精度门控)"]
    G --> OUT["回写 Fortran 数组\n(出错自动无损回退 CPU)"]
    C2 --> OUT
```

1. **用 Cube Core 算 3D FFT（`46 → 11` 算子融合）**：将 3D 复数 DFT 打包为 5D `[B, D1, D2, 2, D3]` 分块矩阵乘（负号折入旋转因子矩阵 `W_blk`），把 `vloc_psi` 从 46 个 ACL 算子压缩至 **11 个**，`sum_band` 从 24 个压缩至 **6 个**，HBM 搬运量缩减 `3.5×`。
2. **G 空间双向 `60×` 紧凑传输**：输入端通过定制 AscendC 40 核融合算子在设备侧完成清零与稀疏散射（H2D 从 `1.42 GB` 降至 `23.6 MB`）；输出端 `vloc_psi` 用 `aclnnIndexSelect` 仅回传有效 G 矢量，`sum_band` 在设备端直接完成 `|ψ|²` 加权规约（D2H 从 `1.42 GB` 降至 `8.8 MB`）。
3. **USPP 自适应混合精度 Davidson**：仅将 USPP 的 2 处重叠矩阵 `spsi`/`sc` 构造保留在 FP64，并对 `uspp = .TRUE.` 按收敛阈值 `ethr` 自动切换精度（默认 `ethr >= 1e-10` 走 910C，末步精修回 FP64），既保证重金属与 CPU 迭代步数完全一致，又对 NC 体系实现零性能损耗。

---

## 核心性能与精度一览

> **测试环境与公平基线说明**：所有测试均在同一台服务器对比——**1× Ascend 910C（双 Die，2×64 GiB HBM，CANN `9.0.0`；运行配置为 `-np 4 × OMP=4, OPENBLAS=8`，即同时最多动用 32 个 Host CPU 线程处理未卸载部分与 BLAS）** 对比未打补丁的 **`pw_cpu.x`（FFTW3）** 在同机 **40 核单路 ARM CPU（240 GiB RAM）** 上经线程扫描测得的**纯 MPI 最优配置（`32×1`）**。模守恒（NC）体系默认开箱 **`1.40×–2.80×`**；USPP 体系默认 `QECANN_PROFILE=safe` 保守守卫（`1.00×`），单点 SCF 可切换 `QECANN_PROFILE=fast`（`1.02×–1.26×`）。

| 测试体系 | 网格与物理特征 | CPU `32×1` *(最优)* | **910C 双 Die (`4×4`)** | **端到端加速比** | **关键子模块加速比** | **精度（能量 / 力 / 磁矩）** |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **16 原子石墨** (`bench_c_s16_fs.in`) | `45×45×60`, 含力+应力 | `2.69 s` | `4.79 s` *(含冷启动)* | `0.56×` *(同 rank `2.31×`)* | `vloc_psi` 稳态 `8.72 ms` | `-5.9 µeV/atom`, `max\|ΔF\| = 4.2e-7` |
| **32 原子石墨** (`bench_c_super32.in`) | `45×45×120`, NC | `9.34 s` | **`6.67 s`** | **`1.40×`** | `DataCopyPad` 非对齐行 `≤1e-6 Ry` 一致 | `-4.6 µeV/atom` *(32 原子正式反超)* |
| **64 原子石墨** (`bench_c_super64.in`) | `96×96×60`, NC | `24.85 s` | **`19.66 s`** | **`1.26×`** | `electrons 1.49×`, `c_bands 2.02×` | `-3.74 µeV/atom` (9 步一致) |
| **128 原子石墨** (`bench_c_super128.in`) | `96×96×120`, 512 e⁻ | `171.56 s` *(11 步)* | **`51.45 s`** *(10 步, 含 `rotate_wfc_k`)* | **`3.05×`** *(同 10 步归一化; 总墙钟 `3.33×`)* | `wfcinit 14.83→7.88s`, `electrons 3.38×/步`, `sum_band 3.65×/次` | **`-2.80 µeV/atom`** *(前版 5 算子 61.32s / 2.80×)* |
| **32 原子 FCC Au** (`bench_au_uspp_metal32.in`) | **USPP 金属** + MV smearing + 多 k | `53.24 s` | **`42.36 s`** *(单点 SCF 激进门限 `1e-10` 实测)* | **`1.26×`** | `electrons 1.75×`, `c_bands 1.99×`, `vloc_psi 2.48×` | `-3.50 µeV/atom`, `dEf = 0.0 meV`, `max\|ΔF\| = 4.52e-6` |
| **16 原子 BCC Fe** (`bench_fe_spin16.in`) | **`nspin=2` 铁磁金属**, 100 步 | `257.45 s` | **`245.55 s`** | **`1.05×`** | `vloc_psi 1.72×` (~7,000 次零漂移) | `+3.08 µeV/atom`, 磁矩 `26.11 / 27.16 μB` 一致 |
| **Rh(111)+N 催化表面** (`bench_rh_n_slab_relax.in`) | **多物种 USPP Slab**, 10 步 BFGS (`45×45×144`) | `364.52 s` | `555.11 s` *(小网格+USPP FP64 守卫)* | `0.66×` *(加速边界对照)* | `9,568` 次 AscendC 散射零报错 | **`+0.08 µeV/atom`**, `Δ\|F\| = 3.0e-6` *(10 步累计)* |
| **Rh(111)-p(3×3)+N** (`bench_rh3x3_n_slab.in`) | **37 原子大催化 Slab**, 545 e⁻, 4 个不可约 k 点 | `258.85 s` | **`253.25 s`** *(默认安全 `258.76s`)* | **`1.02×`** *(默认 `1.00×`)* | `add_vuspsi 5.16×`, `calbec 4.06×`, `c_bands 1.20×` | **`0.00 µeV/atom`** *(打印 8 位小数完全一致)*, `Total force` 一致 |
| **85 原子 Ru-PbBiO2Cl** (`bench_ru_pbbio2cl_scf.in`) | **USPP + `nspin=2` + DFT-D3 + 偶极修正**, 808 e⁻, `120×216×256` | 待测 | **`18m 40.57s`** *(`fast`; `safe` `24m 54.59s`)* | `fast` 较 `safe` **`1.33×`** *(`-25%`)* | `calbec 8.33×` *(CPU `-93.3%`)*, `cegterg 1.71×`, `h_psi 99.54s` | `fast` vs `safe`: **`-0.53 µeV/atom`**, `Δ\|F\| = 3.0e-6`, `2.00 / 2.15 μB` 一致 |

![32 原子反超 32 核纯 MPI CPU 与热点迁移](docs/figs/scaling_hotspot.svg)

---

## 快速上手（Quick Start）

### 1. 环境依赖
- **硬件与驱动**：Ascend 910C（`Ascend910_9362` / `dav-2201`），CANN `9.0.0`（请先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`）
- **编译工具**：`cmake >= 3.16`、`g++`（支持 `-fopenmp`）、`bisheng`（随 CANN 安装，用于编译 AscendC 散射库）、`gfortran`、`OpenMPI`、`FFTW3`、`OpenBLAS`
- **软件与赝势**：Quantum ESPRESSO `7.3.1` 源码树；将测试用赝势放入 `q-e/pseudo/`（LDA/PZ：`C.UPF`、`Au.pz-rrkjus_aewfc.UPF`、`Fe.pz-n-nc.UPF`；GGA/PBE：`Rh.pbe-rrkjus_lb.UPF`、`N-PBE.upf`）

### 2. 编译加速库（`libqecann_vloc.so` + `libqecann_scatter.so`）
```bash
cd qe_bridge/fft
cmake -S . -B build && cmake --build build -j
# 如需适配其他昇腾型号，可传入：-DQECANN_NPU_ARCH=dav-2201
```
> 若环境中未检测到 `bisheng`，CMake 会发出告警并跳过 `libqecann_scatter.so`，运行时自动安全回退至 `QECANN_COMPACT=1`。

### 3. 给 QE 7.3.1 打补丁并编译 `pw.x`
> 如需与原生 CPU 对比，建议在打补丁前先编译备份一份未修改的二进制：`cd /path/to/q-e && make pw -j32 && cp bin/pw.x bin/pw_cpu.x`。

```bash
python3 qe_bridge/fft/patch_qe_vloc_sparse.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_sumband.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_zgemm.py /path/to/q-e

# 在 /path/to/q-e/make.inc 的 LIBS 末尾追加：
# -L/path/to/qe-ascend/qe_bridge/fft/build -lqecann_vloc -Wl,-rpath,/path/to/qe-ascend/qe_bridge/fft/build -fopenmp

cd /path/to/q-e && make pw -j32
```

### 4. 一键复现与运行基准
```bash
# 方式 A：使用自动化构建与精度门禁脚本（推荐）
./repro.sh build && ./repro.sh smoke && ./repro.sh full

# 方式 B：手动运行单个基准对比
cd /path/to/q-e/test-suite/pw_vdw
cp /path/to/qe-ascend/qe_bridge/benches/*.in .

# 910C 双 Die（推荐：每 Die 2 个 MPI 进程 × OMP=4, OPENBLAS=8，加 --bind-to none 避免核绑定限制）
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=8 \
  mpirun --bind-to none -np 4 ../../bin/pw.x -nk 4 -in bench_c_super128.in

# 公平 CPU 纯 MPI 基线（40 核主机最优为 32×1）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  mpirun -np 32 ../../bin/pw_cpu.x -nk 4 -in bench_c_super128.in
```

---

## 常用环境变量

所有运行参数均提供开箱即用的默认值，需要做性能消融或适配不同体系时可通过环境变量覆盖：

| 环境变量 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `QECANN_COMPACT` | `3` | G 空间传输模式：`0`=全网格 H2D/D2H，`1`=Host 散射 + 设备 `aclnnIndexSelect` gather，`2`=`aclnnScatter` + gather（消融对照），**`3`=AscendC 40 核融合清零散射 + 设备 gather** |
| `QECANN_MAX_BATCH` | `160` | 大网格（`n3d > 200,000`）单次送入 NPU 的最大能带批大小，防止 `wfcinit` 阶段申请数 GB 锁页内存 |
| `QECANN_PROFILE` | `safe` | 一键预设档位：`safe`（默认：USPP `calbec`/`cegterg` 保 FP64 守卫，`vloc_min_ethr=1e-11`）或 `fast`（`calbec`/`cegterg` 放宽至 `1e-10`，适合单点 SCF）；显式设置下方单项 `MIN_ETHR` 时优先于预设 |
| `QECANN_VLOC_MIN_ETHR` | `1e-11` | USPP 体系下 `vloc_psi` / `add_vuspsi` 的极紧步 FP64 安全回退门限（NC 体系恒走 910C） |
| `QECANN_CALBEC_MIN_ETHR` / `QECANN_CEGTERG_MIN_ETHR` | `0.5` | USPP 体系默认保留 `calbec_k`（`S\|ψ⟩`）与 `cegterg` 子空间旋转在 FP64；`fast` 档位下为 `1e-10`；NC 体系恒走 910C |
| `QECANN_ZGEMM` | `1` | 设为 `0` 可关闭 `calbec`/`add_vuspsi`/`cegterg` 矩阵乘卸载，仅保留 FFT 卸载 |
| `QECANN_DEV_ID` | 自动绑卡 | 强制指定设备 ID；未设置时按 `OMPI_COMM_WORLD_LOCAL_RANK` > `MPI_LOCALRANKID` > `SLURM_LOCALID` > `PMI_LOCAL_RANK` 自动取模分配双 Die |
| `QECANN_VLOC_VERBOSE` | `0` | 设为 `1` 打印每次 `vloc_psi` 调用的详细耗时日志 |

---

## 详细基准与工程消融（展开查看）

<details>
<summary><strong>1. 128 原子石墨逐算子耗时拆解（bench_c_super128.in，含最新 rotate_wfc_k 卸载对比）</strong></summary>

| 指标 | CPU `32×1` *(11 步)* | 910C 五算子 (`v0.5.0`, 11 步) | **910C 六算子 (`+rotate_wfc_k`, 10 步)** | 同口径加速比（注：括弧为总墙钟） |
| :--- | ---: | ---: | ---: | :--- |
| `! total energy` | `-1468.58778355 Ry` | `-1468.58780498 Ry` | **`-1468.58780988 Ry`** | **`-2.80 µeV/atom`** (`v0.5.0` `-2.28 µeV/atom` 与 Host 散射逐位一致) |
| **`PWSCF`** WALL *(含冷启动)* | `171.56 s` | `61.32 s` (`2.80×`) | **`51.45 s`** | **`~3.05×`** *(同 10 步归一化; 总墙钟 `3.33×`, Host CPU `419s→141.1s`)* |
| **`init_run`** WALL | `17.08 s` | `16.23 s` | **`9.31 s`** | **`1.83×`**（Host CPU `64.23s → 13.21s`，降 **`79.4%`**） |
| **`wfcinit`** WALL | — | `14.83 s` | **`7.88 s`** | 较 `v0.5.0` **`-46.9%`**（Host CPU `60.40s → 9.12s`，降 **`84.9%`**） |
| **`electrons`** WALL | `153.84 s` *(13.99s/步)* | `44.64 s` (`3.45×`) | **`41.34 s`** *(4.13s/步)* | **`3.38×`/步** *(总墙钟 `3.72×`)* |
| **`c_bands`** WALL | `136.55 s` *(12.41s/步)* | `33.15 s` (`4.12×`) | **`30.64 s`** *(3.06s/步)* | **`4.05×`/步** *(总墙钟 `4.46×`)* |
| **`vloc_psi`** WALL | `48.45 s` *(67 calls)* | `12.58 s` *(70 calls)* | **`11.35 s`** *(67 calls)* | **`4.27×`** *(同为 67 次调用)* |
| **`sum_band`** WALL | `12.77 s` *(11 calls, 1.16s)* | `3.54 s` *(11 calls)* | **`3.18 s`** *(10 calls, 0.32s)* | **`3.65×`/次** *(总墙钟 `4.02×`)* |
| **`cdiaghg`** WALL | `15.10 s` *(69 calls)* | `6.63 s` *(69 calls)* | **`6.47 s`** *(66 calls)* | **`2.23×`/次** *(总墙钟 `2.33×`)* |

</details>

<details>
<summary><strong>2. G 空间散射方案消融：为什么必须手写 AscendC 融合清零？</strong></summary>

在 128 原子单批规模（`B=160, 96×96×120 = 1.42 GB, n=18,400, 1,840 active rows`）上的微基准实测（`bench_scatter.asc` & `qecann_scatter.asc`）：

| 方案 | 实测耗时 | 相对提速 | 瓶颈分析 |
| :--- | ---: | ---: | :--- |
| `QECANN_COMPACT=2`（`aclnnScatter`） | `~200–250 ms` | `0.2×` | 在 `[160, 2.21M]` 触发 Vector Core 标量散射瓶颈 |
| `QECANN_COMPACT=1`（Host 散射 + 1.42 GB H2D） | `~45–55 ms` | `1.0×` | 受限于 Host 内存清零、随机写与 PCIe 带宽 |
| `aclrtMemsetAsync`（1.42 GB）+ UB 行缓冲散射 | `20.442 ms` | `2.4×` | `aclrtMemsetAsync` 走单通道 SDMA 仅 ~87 GB/s，独占 **`16.204 ms`**；UB 散射仅 `3.859 ms`（对比 GM 标量散射 `6.738 ms` 快 `1.75×`） |
| **`QECANN_COMPACT=3`（40 核融合清零 + UB 行缓冲散射）** | **`5.117 ms`** | **`~10×`** | 40 核 UB `64 KB` 突发清零仅 `+0.858 ms`（~1.65 TB/s HBM 写带宽），融合 kernel `4.717 ms` + 23.6 MB H2D `0.378 ms`，`0x3F` 脏数据校验 **`max_err = 0.0e+00`** |

- **`D3=45` 非对齐 `DataCopyPad` 实测**：在 `bench_c_super32.in`（`45×45×120`，`2*D3=90` 非 8 倍数）上对比 `QECANN_COMPACT=1` 与 `3`，总能量一致（`≤ 1e-6 Ry`，含 OpenMP 浮点归约末位抖动），`PWSCF` `6.73s → 6.67s`，`avg_copy_ms` 从 `2.03–2.50 ms` 降至 `1.10–1.55 ms`。

</details>

<details>
<summary><strong>3. 16 原子 5 步 BFGS 结构弛豫精度（bench_c_s16_relax.in，240 个力分量）</strong></summary>

| 步数 | `ΔE` (`Ry`) | `Total force` (`CPU / 910C`) | `max_{i,α} \|ΔF\|` (`Ry/bohr`) | `P` (`kbar`) |
| --- | ---: | ---: | ---: | ---: |
| step 1 | `-7.17e-6` | `0.072379 / 0.072379` | **`9.00e-08`** | `-98.31 / -98.31` |
| step 2 | `-7.03e-6` | `0.035742 / 0.035741` | **`2.30e-07`** | `-97.63 / -97.63` |
| step 3 | `-6.97e-6` | `0.016173 / 0.016173` | **`4.20e-07`** | `-97.27 / -97.27` |
| step 4 | `-6.93e-6` | `0.009799 / 0.009799` | **`1.50e-07`** | `-97.23 / -97.23` |
| step 5 | `-7.32e-6` | `0.004546 / 0.004546` | **`2.50e-07`** | `-97.21 / -97.21` |

所有 240 个力分量最大偏差 **`4.20e-07 Ry/bohr`**（低于 `pw.x` 6 位小数打印分辨率 `5e-7`），应力 `|Δσ| < 1e-8 Ry/bohr³`，压强 `|ΔP| < 0.01 kbar`。

</details>

<details>
<summary><strong>4. 算子融合演进阶梯、40 核 CPU 线程扫描与负优化排坑记录</strong></summary>

![16 原子 vloc_psi 稳态优化阶梯](docs/figs/vloc_opt_ladder.svg)

| 阶段（16 原子 `bench_c_super16.in`） | ACL 算子/call | HBM 流量/call | `avg_dev_ms` | `avg_copy_ms` | `avg_tot_ms` | `PWSCF` WALL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双 Die + `v_r` 缓存 | 46 | `~7.3 GB` | `7.11–8.53` | `3.95–5.01` | `14.19–17.14` | `5.35 s` |
| + Fortran `SAVE` 缓冲 | 46 | `~7.3 GB` | `7.32–8.94` | `3.22–3.97` | `14.10–16.91` | `5.11 s` |
| + 零中转直写 `sparse` (`-fopenmp`) | 46 | `~7.3 GB` | `7.17–8.83` | **`0.88–1.07`** | `11.55–13.83` | `4.83 s` |
| + **11-op 5D 融合 `aclnnMm`** | **11** | **`~2.1 GB`** | **`3.75–4.54`** | **`0.89–1.06`** | **`7.81–9.11`** | **`4.55 s`** |

![40 核 CPU 线程扫描与 910C 对比](docs/figs/cpu_thread_sweep.svg)

- **CPU 线程扫描（`bench_c_s16_fs.in`）**：`4×10` (`173.02s`) → `4×4` (`14.97s`) → `8×1` (`6.99s`) → `16×1` (`4.11s`) → **`32×1` (`2.69s`, 最优)** → `40×1` (`3.35s`)。
- **Cooley-Tukey Roofline 实测结论（`qecann_fft_ct.asc` vs `aclnnMm`，`M = 262,144` 行）**：手写 40 核片内 UB 融合 AscendC 2D Cooley-Tukey 虽达到 `10⁻⁶–10⁻⁵` 精度，但在 `N = 120..360` 全区间仍显著慢于 Cube Core 稠密 `aclnnMm`（`N=120`: `184.8 ms vs 0.618 ms`；`N=240`: `320.9 ms vs 2.976 ms`；`N=360`: `515.4 ms vs 8.420 ms`，Cube Core 仍快 **`61×`–`300×`**）。因此在所有常规 DFT 网格（`N ≤ 360`）下应坚定保留 Cube Core 稠密 `aclnnMm`。
- **小网格 USPP 弛豫边界实测（`Rh(111)+N` 10 步 BFGS）**：将 `QECANN_VLOC_MIN_ETHR` 从 `1e-8` 放宽至 `1e-11` 后，`vloc_psi` 从 `481.4s` 降至 `198.6s`（端到端 `14m 03s → 9m 15s`，提速 `34%`），且 10 步精度达到 `+0.08 µeV/atom`；但由于 `45×45×144`（0.29M 格点）较小且 USPP 的 `calbec`/`cegterg` FP64 守卫运行在 4 MPI 进程上，仍慢于 32 核纯 MPI CPU（`6m 05s`，`0.66×`），清晰标定了 910C 的收益边界（大网格 `≥ 64³` / `~1M` 格点，如 128 原子石墨 `2.80×`）。
- **多流切分排坑**：`QECANN_CHUNKS=2/4` 在双 Die 2 ranks/die 下反而略慢于 `chunks=1`（`21.0 / 18.8 vs 18.1 ms`），因进程级并行已自动重叠 PCIe 与计算。
- **Fe16 备注**：`bench_fe_spin16.in`（`mixing_beta=0.3`）下 CPU 与 910C 双端均达到 `electron_maxstep=100` 上限（残差 `2.74e-6 vs 9.13e-6 Ry`），故未打印最终力，但 100 步能量差与磁矩均与 CPU 精确吻合。

</details>

---

## 仓库结构

```text
qe-ascend/
├── README.MD / README_EN.md          # 中英文文档
├── repro.sh                          # 一键构建、冒烟校验与完整精度门禁脚本
├── docs/figs/                        # 性能与消融图表（SVG）
└── qe_bridge/
    ├── benches/                      # 11 个基准测试输入（C 4~128 原子、Au32、Fe16、Rh(111) p(2×2)/p(3×3)+N 催化表面）
    └── fft/                          # 卸载核心源码、AscendC 算子与 QE 补丁脚本
        ├── CMakeLists.txt            # 自动构建 libqecann_vloc.so + libqecann_scatter.so
        ├── qecann_vloc.cpp           # 五算子融合卸载主库（双 Die、缓存、USPP 混合精度门控）
        ├── qecann_scatter.asc        # 定制 AscendC 40 核融合清零 + UB 行缓冲 MTE3 散射算子
        ├── qecann_fft_ct.asc         # 40 核片内 UB 融合 2D Cooley-Tukey FFT Roofline 实证基准
        ├── bench_scatter.asc         # 散射方案消融微基准（UB 行缓冲 vs GM 标量 vs Memset）
        ├── patch_qe_vloc_sparse.py   # vloc_psi_k 零中转直写补丁
        ├── patch_qe_sumband.py       # sum_band_k 卸载补丁
        ├── patch_qe_zgemm.py         # calbec_k / add_vuspsi_k / cegterg ZGEMM 补丁
        └── bench_*.cpp               # Roofline 与单算子微基准
```

---

## 路线图（Roadmap）

- [x] 五算子 Cube Core 卸载（`vloc_psi`、`sum_band`、`calbec`、`add_vuspsi`、`cegterg ZGEMM`）
- [x] USPP 重金属（Au32）自适应混合精度 Davidson 与 `nspin=2` 铁磁体（Fe16）验证
- [x] 定制 AscendC 40 核融合清零 + UB 行缓冲 MTE3 G 空间散射（`QECANN_COMPACT=3`）与 `D3=45` 非对齐 `DataCopyPad` 校验
- [x] 多物种 USPP 催化表面 Slab（`Rh(111)+N` 10 步 BFGS 弛豫，`+0.08 µeV/atom`，零崩溃 + 加速边界标定）
- [x] 片内 UB 融合 AscendC 2D Cooley-Tukey FFT（`qecann_fft_ct.asc`）与 Cube Core `aclnnMm` Roofline 实证（`N=120..360` Cube Core 仍快 `61×–300×`）
- [x] 一键复现与门禁脚本 `repro.sh`（`build` / `smoke` / `full`）

---

## 开源协议

本仓库中的卸载库源码、AscendC 算子与补丁脚本采用 [MIT License](LICENSE) 开源。上游 Quantum ESPRESSO `7.3.1` 依据其自身的 GPLv2 协议分发。
