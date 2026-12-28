# qe-ascend: Quantum ESPRESSO 7.3.1 × Ascend 910C 电子结构 Cube Core 卸载

[English README](README_EN.md) | [License: MIT](LICENSE)

**更新日期：** 2026-12-28  
**目标平台：** Ascend 910C（`Ascend910_9362` / `dav-2201`，双 Die，`ASCEND_VISIBLE_DEVICES=10,11`，各 `64 GiB HBM`；Host：`40` 单线程物理核 / 1 socket / 1 NUMA，`240 GiB` RAM，CANN `9.0.0`）  
**软件栈：** Quantum ESPRESSO `7.3.1`（`pw.x`）+ `libqecann_vloc.so`（5D 融合 `aclnnMm` 卸载 `vloc_psi_k` 与 `sum_band_k`）

---

## 0. 核心结论（公平基线口径）

* **精度与收敛门禁（全量通过）**
  * 16 原子 5 步 BFGS `relax`（`bench_c_s16_relax.in`，240 个力分量）逐原子力最大偏差 **`max_{i,α} |F_NPU - F_CPU| = 4.20e-07 Ry/bohr`**（低于 `pw.x` 6 位小数打印分辨率 `5e-7`）；应力 `|Δσ| < 1e-8 Ry/bohr³`，压强 `|ΔP| < 0.01 kbar`。
  * 4 / 16 / 32 原子总能量差稳定在 **`-4.6 ~ -6.0 µeV/atom`**，SCF 收敛步数与 CPU FFTW3 完全一致，`fftw` 调用次数归零。
* **真实 40 核纯 MPI CPU 天花板 vs 910C（决定性拐点）**
  * 在 `40` 单线程物理核上，OpenMP 线程争抢严重拖慢 `pw_cpu.x`：**纯 MPI（`OMP=1`）才是 CPU 的真实最优跑法**（`16` 原子上 `4×10 = 173.02s` → `4×4 = 14.97s` → **`32×1 = 2.69s`**）。
  * **16 原子（`bench_c_s16_fs.in`）**：`4×4` 910C（`4.79s` 含 `~1.5s` 冷启动）**端到端慢于 `32×1` CPU（`2.69s`）**，仅在同 rank 数（`4×1 = 11.08s`, **`2.31×`**）和稳态核函数下领先。
  * **32 原子（`bench_c_super32.in`）**：`4×4` 910C（`9.18s` 含冷启动，仅配合 16 个 CPU 线程）**正式反超 `32×1` 32 核纯 MPI CPU（`9.34s`, `1.02×`）**，`electrons` 墙钟 **`1.27×`（`6.33s vs 8.06s`）**，稳态 `vloc_psi` **`3.17×`（`17.68 vs 56.1 ms/call`）**。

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

| 指标 | CPU `4×4` *(旧混合口径)* | **CPU `32×1` *(40 核纯 MPI 最优)*** | **910C 双 Die (`4×4`)** | **对 `32×1` 加速比** |
| --- | ---: | ---: | ---: | ---: |
| `! total energy` | `-367.14616967 Ry` | — | `-367.14618043 Ry` | 差 `-1.08e-5 Ry`（`-4.6 µeV/atom`） |
| **`PWSCF`** (CPU / WALL) | `60.72s / 16.68s` | **`8.88s / 9.34s`** | **`21.17s / 9.18s`** | **`1.02×` WALL** *(含冷启动)* |
| **`electrons`** (CPU / WALL) | `53.65s / 14.60s` | **`7.81s / 8.06s`** | **`17.32s / 6.33s`** | **`1.27×` WALL** |
| **`vloc_psi`** (CPU / WALL) | `37.51s / 9.27s` | **`3.08s / 3.20s`** *(57 calls)* | **`2.67s / 2.72s`** *(50 calls)* | **`1.18×` WALL**（稳态 **`17.68 vs 56.1 ms/call` = `3.17×`**） |
| **`sum_band`** (9 次, CPU / WALL) | `6.04s / 1.58s` | **`0.70s / 0.73s`** | **`1.45s / 0.70s`** | **`1.04×` WALL** |

* 非 FFT 热点（`calbec + add_vuspsi + cdiaghg`）占比由 16 原子的 **`9.1%`** 升至 32 原子的 **`17.2%`**，验证 **`ZGEMM` 卸载拐点已显现**。

### 1.3 16 原子 5 步 BFGS `relax`（`bench_c_s16_relax.in`，`z: 0.750 → 0.765`）

| 步数 | `ΔE` (`Ry`) | `Total force` (`CPU / 910C`) | `max_{i,α} \|ΔF\|` (`Ry/bohr`) | `P` (`kbar`) |
| --- | ---: | ---: | ---: | ---: |
| step 1 | `-7.17e-6` | `0.072379 / 0.072379` | **`9.00e-08`** | `-98.31 / -98.31` |
| step 2 | `-7.03e-6` | `0.035742 / 0.035741` | **`2.30e-07`** | `-97.63 / -97.63` |
| step 3 | `-6.97e-6` | `0.016173 / 0.016173` | **`4.20e-07`** | `-97.27 / -97.27` |
| step 4 | `-6.93e-6` | `0.009799 / 0.009799` | **`1.50e-07`** | `-97.23 / -97.23` |
| step 5 | `-7.32e-6` | `0.004546 / 0.004546` | **`2.50e-07`** | `-97.21 / -97.21` |

* `4×4` 对比：`PWSCF 58.02s → 14.21s`（`4.08×` WALL），`electrons 54.08s → 10.38s`（`5.21×`），`vloc_psi 41.16s → 3.74s`（`11.01×`，稳态 `8.28 vs 148.1 ms` = **`17.9×`**）。

### 1.4 线程与并发扫描（`bench_c_s16_fs.in`）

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
    ├── benches/                     # 4 个基准输入文件
    │   ├── bench_c_dense.in         # 4 原子石墨 (24×24×60)
    │   ├── bench_c_super16.in       # 16 原子石墨 (45×45×60)
    │   ├── bench_c_s16_relax.in     # 16 原子 5 步 BFGS relax
    │   └── bench_c_super32.in       # 32 原子石墨 (45×45×120)
    └── fft/                         # 卸载核心源码与补丁
        ├── CMakeLists.txt
        ├── qecann_vloc.cpp          # 双Die + v_r缓存 + 11-op vloc_psi + 6-op sum_band
        ├── patch_qe_vloc_sparse.py  # 零中转直写补丁（当前主用）
        ├── patch_qe_sumband.py      # sum_band_k 卸载补丁
        ├── patch_qe_vloc.py         # 旧版非 sparse 补丁（留档）
        ├── qecann_fft.asc           # V1 Vector Core 对比基线（留档）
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
* 碳赝势 `C.UPF`（置于 `pseudo_dir='../../pseudo/'`，可在 QE 官方 SSSP / PSlibrary 获取并重命名）

### 4.2 编译 `libqecann_vloc.so`
```bash
cd qe_bridge/fft && mkdir -p build
g++ -O3 -shared -fPIC -fopenmp qecann_vloc.cpp -o build/libqecann_vloc.so \
  -I$ASCEND_HOME_PATH/include \
  -L$ASCEND_HOME_PATH/lib64 \
  -lascendcl -lnnopbase -lopapi -Wl,-rpath,$ASCEND_HOME_PATH/lib64
```

### 4.3 给 QE 7.3.1 打补丁并链接 `pw.x`
两个补丁脚本均支持命令行传参或环境变量 `$QE_ROOT` 指定 QE 源码根目录：
```bash
python3 qe_bridge/fft/patch_qe_vloc_sparse.py /path/to/q-e
python3 qe_bridge/fft/patch_qe_sumband.py /path/to/q-e
# 在 q-e/make.inc 的 LIBS 中追加：
# -L/path/to/qe_bridge/fft/build -lqecann_vloc -Wl,-rpath,/path/to/qe_bridge/fft/build -fopenmp
cd /path/to/q-e && make pw -j32
```

### 4.4 运行基准
```bash
# 910C 双 Die（推荐 2 ranks/die × OMP=4）
OMP_NUM_THREADS=4 mpirun -np 4 ./bin/pw.x -nk 4 -in qe_bridge/benches/bench_c_super16.in

# 公平 CPU 纯 MPI 基线（未打补丁的 pw_cpu.x，40 核机器推荐 32×1）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -np 32 ./bin/pw_cpu.x -nk 8 -in qe_bridge/benches/bench_c_super32.in
```

*(注：`qe_bridge/fft/qecann_fft.asc` 为早期 V1 Vector Core 对比代码，仅供对照，不参与主线 `libqecann_vloc.so` 构建。)*

---

## 5. 下一步路线图

1. **2D Cooley-Tukey FFT 分解**：解决 `z ≥ 120` 网格下 $O(N^2)$ 稠密 `aclnnMm` 的缩放瓶颈。
2. **`qecann_zgemm` 卸载**：针对 32 原子已升至 **`17.2%`** 的 `calbec / add_vuspsi / cdiaghg` 热点。
3. **多流异步重叠**：将 H2D / Compute / D2H 流水化，进一步压缩 38.6% 的 PCIe 稳态开销。
4. **更大体系 / 真实材料 `relax`**：`≥0.1 Å` 位移、`10–15` 步离子弛豫或 `PbBiO2Cl` 等大超胞验证。
