# `tools/` — 对账与校验脚本

## 现状（2026-12-28）

| 期望文件 | 状态 | 说明 |
| --- | --- | --- |
| `verify_vasp_d3.py` | **缺失（不在本仓库）** | 纯 NumPy FP64 对账脚本：读 `d3_params_PbBiClO.json` + `POSCAR`/`CONTCAR`，按 `rep_cn=(3,2,1)`、`rep_vdw=(7,3,2)` 复现 VASP `OUTCAR` 的 `E6 / E8 / Edisp`（README §4.3.1，`POSCAR -10.05933 eV`、`CONTCAR -10.34893 eV`，与 OUTCAR 报告位数一致）。它目前只存在于**本地 VASP 机 `P/` 目录**（与 `extract_d3.py`、`d3_params_PbBiClO.json`、`POSCAR`/`CONTCAR`/`OUTCAR` 同目录），本机工作区与 git 仓库均未收录。 |
| `verify_vasp_d3.py` 依赖的输入 | 部分缺失 | `d3_params_PbBiClO.json`（4 元素、11 KB）、`verify_vasp_d3.py`、`POSCAR/CONTCAR/OUTCAR`（原 `PbBiO2Cl` 80 原子基准）在 `P/`；仓库内等价的 80 原子数据见 `datasets/03_PbBiO2Cl_slab_80atoms_ivdw11/`，13 元素参数见 `d3_params_all13.json`。 |

> 说明：本机（Windows 工作区）全盘检索（`/e/keyan` 深度 8、关键词 `verify_vasp`）未找到该脚本；WSL 不可访问（被安全策略拦截），因此无法从 `capet@localhost` 的 `P/` 目录取回。**不在此处伪造实现**——请按下节从 VASP 机拷入。

## 收进仓库的步骤（在 VASP 机上执行，或先传到工作区）

```bash
# 在本地 VASP 机 P/ 目录（或任意能访问 P/ 的终端）
ls -l verify_vasp_d3.py d3_params_PbBiClO.json POSCAR CONTCAR OUTCAR
sha256sum verify_vasp_d3.py d3_params_PbBiClO.json
# 拷到工作区后：
#   E:\keyan\project\CANN-DFT\tools\verify_vasp_d3.py
#   （可选）E:\keyan\project\CANN-DFT\tools\data\PbBiO2Cl\{d3_params_PbBiClO.json,POSCAR,CONTCAR,OUTCAR}
```

放进来后做两件事：

1. 在 repo 里登记哈希（`sha256sum tools/verify_vasp_d3.py`），并在 `README.MD` §1.2 文件表与 `docs/` 里补一行。
2. 冒烟运行（原样命令依赖脚本自身 CLI；README 未记录其参数名，收进来后按 `python tools/verify_vasp_d3.py --help` 补全到本文件）：

```bash
python tools/verify_vasp_d3.py
# 预期（README §4.3.1）：POSCAR Edisp = -10.05933 eV，CONTCAR Edisp = -10.34893 eV，
# E6/E8 与 OUTCAR 报告位数完全一致（diff <= 1e-5 eV）
```

## `tools/` 收齐后的建议目录

```
tools/
├── README.md                  # 本文件
├── verify_vasp_d3.py          # ← 从 P/ 拷入（FP64 D3 对账）
└── data/PbBiO2Cl/             # ← 可选：随脚本一起入库的基准输入/参考输出
    ├── d3_params_PbBiClO.json
    ├── POSCAR  CONTCAR  OUTCAR
```

## 当前仓库内已有的相关脚本（未搬入 `tools/`，各归其位）

| 脚本 | 位置 | 用途 |
| --- | --- | --- |
| `extract_d3.py` / `extract_d3_any.py` | repo 根 | 从 `parsD3.inc` / `subdftd3.F` 提取 4 元素 / 13 元素参数表 |
| `run_vasp_suite.py` | repo 根 | 910C 批量回归对账；已支持 `--tol 5e-6` 退出码门禁 |
| `qe_bridge/fft/parse_pw_timing.py` | `qe_bridge/fft/` | `pw.x` 计时解析与 CPU/910C 对比 |
| `qe_bridge/fft/run_cpu_baseline.sh` | `qe_bridge/fft/` | 未打补丁 CPU 基线一键复现 |
| `qe_bridge/patches/make_patches.py` | `qe_bridge/patches/` | 生成/校验 `git apply --check` 通过的 unified diff |
| `docs/figs/gen_figs.py`、`plot_scaling.py` | `docs/figs/` | 图 1–4 生成 |
