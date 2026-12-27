# CANN-DFT (Ascend C DFT-D3) 轻量测试数据集 Manifest

## 1. 扫描总览

- **源目录（只读）**：`Y:\louen`、`Y:\hxj`、`Y:\scotland`
- **输出目录**：`E:\keyan\project\CANN-DFT\datasets`
- **扫描到的 DFT-D3 算例总数**：**104**
  - `IVDW = 11`（Zero-damping）：**104**
  - `IVDW = 12`（Becke-Johnson damping）：**0**
- **按源目录分布**：`louen` = 34，`hxj` = 29，`scotland` = 41
- **按体系维度分布**：`3D-bulk` = 1，`2D-slab` = 84，`1D-wire` = 0，`0D-mol` = 19
- **自定义 `VDW_*` 参数（INCAR）算例数**：0
- **`OUTCAR > 20 MB` 算例数**：12
- **异常算例数（缺 Edisp / 截断 OUTCAR / 空 CONTCAR）**：4
- **已挑选拷贝的代表性算例数**：**8**（目录总大小约 `41.62 MB`，未计入本 Markdown 文件本身）

## 2. 已挑选的代表性测试数据集（8 个）

| 子目录 | 原路径 | 体系组成 | NIONS | 维度/晶胞 | 离子步 | 首步 Edisp (E6/E8) eV | 末步 Edisp (E6/E8) eV | OUTCAR 模式 | 拷贝文件 | 覆盖测试维度 |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- | --- |
| `01_PbBiO2Cl_bulk_20atoms_ivdw11` | `Y:\louen\OPT\bulk` | Pb4 Bi4 Cl4 O8 | 20 | 3D-bulk, orthogonal (5.6270×12.4250×5.5750 Å, γ=90.00°) | 18 | -3.55944 (-1.5805/-1.9789) | -3.50268 (-1.5377/-1.9650) | `full` (0.815 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 小规模 3D 体相、Pb/Bi/Cl/O 基准元素、18 步短弛豫轨迹 |
| `02_thiophene_mol_9atoms_ivdw11` | `Y:\hxj\mol\3-thiophene` | S1 C4 H4 | 9 | 0D-mol, orthogonal (20.0000×20.0000×20.0000 Å, γ=90.00°) | 15 | -0.05145 (-0.0199/-0.0315) | -0.05152 (-0.0201/-0.0314) | `full` (0.343 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 极小规模 0D 孤立分子、含 S/C/H 新元素、15 步弛豫 |
| `03_PbBiO2Cl_slab_80atoms_ivdw11` | `Y:\louen\OPT\P` | Pb16 Bi16 Cl16 O32 | 80 | 2D-slab, non-orthogonal (8.0132×17.7475×31.4422 Å, γ=77.34°) | 168 | -10.05933 (-4.1244/-5.9349) | -10.34893 (-4.2357/-6.1132) | `full` (17.242 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 中规模非正交 2D slab (gamma=77°)、CANN-DFT 现有基准体系、168 步长弛豫轨迹 |
| `04_PbBiO2Cl_BA_slab_97atoms_ivdw11` | `Y:\louen\OPT\P_BA` | H9 C7 N1 Pb16 Bi16 Cl16 O32 | 97 | 2D-slab, non-orthogonal (8.0132×17.7475×42.0000 Å, γ=77.34°) | 89 | -10.65835 (-4.3973/-6.2611) | -10.63385 (-4.3880/-6.2459) | `full` (6.021 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 中规模非正交 2D slab (c=42 Å 大真空层)、含 H/C/N/Pb/Bi/Cl/O 7 元素、89 步弛豫 |
| `05_Ru_PbBiO2Cl_CH2OH_slab_99atoms_ivdw11` | `Y:\scotland\opt\R-NEB\R-CH2OH` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 2D-slab, orthogonal (11.1500×20.9606×25.1368 Å, γ=90.00°) | 109 | -9.20235 (-3.6539/-5.5485) | -9.21748 (-3.6577/-5.5598) | `full` (12.360 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 中规模正交 2D slab、含 Ru 过渡金属单原子与有机吸附质、109 步弛豫轨迹 |
| `06_TiO2_slab_sp_179atoms_ivdw11` | `Y:\hxj\TiO2-110-Pd9\sp\TiO2-110` | Ti60 O119 | 179 | 2D-slab, orthogonal (14.9377×19.6819×30.0000 Å, γ=90.00°) | 1 | -19.39756 (-7.7767/-11.6209) | -19.39756 (-7.7767/-11.6209) | `full` (0.270 MB) | INCAR, POSCAR, CONTCAR, OUTCAR | 较大规模正交 2D slab、静态单点 (NSW=0)、Ti/O 氧化物表面 |
| `07_TiO2_Pd9In2_thiophene_slab_199atoms_ivdw11` | `Y:\hxj\TiO2-110-Pd9In2-thiophene` | Ti60 O119 Pd9 In2 S1 C4 H4 | 199 | 2D-slab, orthogonal (14.9377×19.6819×30.0000 Å, γ=90.00°) | 4 | -24.25446 (-9.5040/-14.7504) | -24.25448 (-9.5040/-14.7505) | `full` (0.631 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR | 大规模正交 2D slab、7 元素 (Ti/O/Pd/In/S/C/H) 金属团簇+分子吸附、4 步弛豫 |
| `08_TiO2_Pd9Au2_pCNB_slab_204atoms_ivdw11` | `Y:\hxj\TiO2-110-Pd9Au2-p-chloronitrobenzene` | Ti60 O121 Pd9 Au2 Cl1 N1 C6 H4 | 204 | 2D-slab, orthogonal (14.9377×19.6819×30.0000 Å, γ=90.00°) | 305 | -24.98800 (-9.7733/-15.2146) | -24.93682 (-9.7686/-15.1682) | `excerpt` (43.249 MB) | INCAR, POSCAR, CONTCAR, XDATCAR, OUTCAR_d3_excerpt.txt | 最大规模 (204 原子) 正交 2D slab、8 元素 (Ti/O/Pd/Au/Cl/N/C/H)、305 步长轨迹、>20MB OUTCAR 截取示例 |

## 3. 元素集合与 VASP D3 参数源状态

- **全语料（104 算例）涉及的全部元素（13 种）**：`H` (Z=1), `C` (Z=6), `N` (Z=7), `O` (Z=8), `S` (Z=16), `Cl` (Z=17), `Ti` (Z=22), `Ru` (Z=44), `Pd` (Z=46), `In` (Z=49), `Au` (Z=79), `Pb` (Z=82), `Bi` (Z=83)
- **所选 8 个算例涉及的原有基准元素（4 种）**：`O` (Z=8), `Cl` (Z=17), `Pb` (Z=82), `Bi` (Z=83)
- **所选 8 个算例涉及的新增元素（9 种，除 O/Cl/Pb/Bi 外）**：`H` (Z=1), `C` (Z=6), `N` (Z=7), `S` (Z=16), `Ti` (Z=22), `Ru` (Z=44), `Pd` (Z=46), `In` (Z=49), `Au` (Z=79)
- **VASP 源码文件检查**：
  - `Y:\vasp.6.5.1\src\parsD3.inc`：可访问
  - `Y:\vasp.6.5.1\src\subdftd3.F`：可访问
- **已有 `extract_d3.py` 检查**：`Y:\louen\OPT\P\extract_d3.py`（未修改/未覆盖）
  - 当前实现硬编码 `SRC = "/home/capet/vasp.6.5.1/src"`、`ELEMS = {8: "O", 17: "Cl", 82: "Pb", 83: "Bi"}` 及输出文件名 `d3_params_PbBiClO.json`。
  - **不支持**直接通过命令行参数按元素列表导出，但底层解析逻辑（`pars` 161925 项、`r0ab` 4465 项、`r2r4`/`rcov` 94 项）覆盖全部 94 个元素，只需参数化 `ELEMS`/`SRC`/`output` 即可导出新元素表。

## 4. 异常与特殊算例

| 序号 | 路径 | 状态 | Edisp 步数 | OUTCAR 大小 (MB) | 说明 |
| ---: | --- | --- | ---: | ---: | --- |
| 3 | `Y:\louen\OPT\V` | `MISSING_EDISP;TRUNCATED_OUTCAR` | 0 | 0.039 | OUTCAR 未正常结束/截断；未找到 Edisp |
| 4 | `Y:\louen\OPT\P_O2` | `TRUNCATED_OUTCAR` | 155 | 14.883 | OUTCAR 未正常结束/截断 |
| 23 | `Y:\louen\OPT_ortho\V_BA1_CH` | `TRUNCATED_OUTCAR` | 16 | 2.046 | OUTCAR 未正常结束/截断 |
| 69 | `Y:\scotland\opt\P-NEB\P-IM` | `TRUNCATED_OUTCAR` | 90 | 10.047 | OUTCAR 未正常结束/截断 |

### `OUTCAR > 20 MB` 算例清单（共 12 个）

| 序号 | 路径 | 大小 (MB) | IBRION | 是否入选 | 处理方式 |
| ---: | --- | ---: | --- | --- | --- |
| 33 | `Y:\louen\OPT_ortho\V_BA1_NH_freq` | 154.681 | 5 | - | 未拷贝 |
| 29 | `Y:\louen\OPT_ortho\V_BA1_CH_freq` | 149.665 | 5 | - | 未拷贝 |
| 34 | `Y:\louen\OPT_ortho\P_BA1_CH_freq` | 137.329 | 5 | - | 未拷贝 |
| 32 | `Y:\louen\OPT_ortho\P_BA1_NH_freq` | 136.370 | 5 | - | 未拷贝 |
| 28 | `Y:\louen\OPT_ortho\V_BA_near_freq` | 135.967 | 5 | - | 未拷贝 |
| 30 | `Y:\louen\OPT_ortho\V_BA2_freq` | 124.437 | 5 | - | 未拷贝 |
| 26 | `Y:\louen\OPT_ortho\P_BA_freq` | 71.506 | 5 | - | 未拷贝 |
| 27 | `Y:\louen\OPT_ortho\P_BA2_freq` | 67.657 | 5 | - | 未拷贝 |
| 49 | `Y:\hxj\TiO2-110-Pd9Au2-p-chloronitrobenzene` | 43.249 | 2 | `08_TiO2_Pd9Au2_pCNB_slab_204atoms_ivdw11` | 截取 `OUTCAR_d3_excerpt.txt` |
| 66 | `Y:\scotland\opt\R-O2` | 24.937 | 2 | - | 未拷贝 |
| 51 | `Y:\hxj\TiO2-110-Pd9Au2-thiophene` | 23.226 | 2 | - | 未拷贝 |
| 50 | `Y:\hxj\TiO2-110-Pd9Au2-p-chloroaniline` | 21.449 | 2 | - | 未拷贝 |

## 5. 全部扫描到的 D3 候选算例清单（共 104 个）

| # | 来源 | 路径 | 组成 | NIONS | a×b×c (Å) | α/β/γ (°) | 维度 | IVDW | 泛函 | 步数 | 首步 Edisp (eV) | 末步 Edisp (eV) | OUTCAR (MB) | 状态 | 入选 |
| ---: | --- | --- | --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | louen | `Y:\louen\OPT\bulk` | Pb4 Bi4 Cl4 O8 | 20 | 5.6×12.4×5.6 | 90/90/90 | 3D-bulk | 11 | GGA=PE | 18 | -3.55944 | -3.50268 | 0.81 | `OK` | 01 |
| 2 | louen | `Y:\louen\OPT\P` | Pb16 Bi16 Cl16 O32 | 80 | 8.0×17.7×31.4 | 90/90/77 | 2D-slab | 11 | GGA=PE | 168 | -10.05933 | -10.34893 | 17.24 | `OK` | 03 |
| 3 | louen | `Y:\louen\OPT\V` | Pb15 Bi16 Cl16 O32 | 79 | 8.0×17.7×31.4 | 90/90/77 | 2D-slab | 11 | GGA=PE | 0 | - | - | 0.04 | `MISSING_EDISP;TRUNCATED_OUTCAR` |  |
| 4 | louen | `Y:\louen\OPT\P_O2` | Pb16 Bi16 Cl16 O34 | 82 | 8.0×17.7×36.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 155 | -10.40885 | -10.38890 | 14.88 | `TRUNCATED_OUTCAR` |  |
| 5 | louen | `Y:\louen\OPT\P_BA` | H9 C7 N1 Pb16 Bi16 Cl16 O32 | 97 | 8.0×17.7×42.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 89 | -10.65835 | -10.63385 | 6.02 | `OK` | 04 |
| 6 | louen | `Y:\louen\OPT\P_sp36` | Pb16 Bi16 Cl16 O32 | 80 | 8.0×17.7×36.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 1 | -10.34486 | -10.34486 | 0.17 | `OK` |  |
| 7 | louen | `Y:\louen\OPT\V_sp36` | Pb15 Bi16 Cl16 O32 | 79 | 8.0×17.7×36.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 1 | -10.11772 | -10.11772 | 0.27 | `OK` |  |
| 8 | louen | `Y:\louen\OPT\gas_O2` | O2 | 2 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 3 | -0.00002 | -0.00003 | 0.13 | `OK` |  |
| 9 | louen | `Y:\louen\OPT\gas_BA` | H9 C7 N1 | 17 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 29 | -0.16852 | -0.17056 | 0.58 | `OK` |  |
| 10 | louen | `Y:\louen\OPT\P_opt36` | Pb16 Bi16 Cl16 O32 | 80 | 8.0×17.7×36.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 203 | -10.32348 | -10.31574 | 12.24 | `OK` |  |
| 11 | louen | `Y:\louen\OPT\V_O2` | Pb15 Bi16 Cl16 O34 | 81 | 8.0×17.7×36.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 122 | -10.16145 | -10.15800 | 13.94 | `OK` |  |
| 12 | louen | `Y:\louen\OPT\V_BA` | H9 C7 N1 Pb15 Bi16 Cl16 O32 | 96 | 8.0×17.7×42.0 | 90/90/77 | 2D-slab | 11 | GGA=PE | 200 | -10.62208 | -10.60193 | 19.60 | `OK` |  |
| 13 | louen | `Y:\louen\OPT_ortho\P` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.51446 | -8.51446 | 0.18 | `OK` |  |
| 14 | louen | `Y:\louen\OPT_ortho\V` | Pb15 Bi16 Cl16 O32 | 79 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 44 | -8.20078 | -8.20649 | 6.23 | `OK` |  |
| 15 | louen | `Y:\louen\OPT_ortho\P_O2` | Pb16 Bi16 Cl16 O34 | 82 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 84 | -8.56421 | -8.51719 | 8.45 | `OK` |  |
| 16 | louen | `Y:\louen\OPT_ortho\V_O2_vac` | Pb15 Bi16 Cl16 O34 | 81 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 53 | -8.28796 | -8.26432 | 7.49 | `OK` |  |
| 17 | louen | `Y:\louen\OPT_ortho\P_BA` | H9 C7 N1 Pb16 Bi16 Cl16 O32 | 97 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 59 | -9.21774 | -9.10214 | 4.82 | `OK` |  |
| 18 | louen | `Y:\louen\OPT_ortho\V_BA` | H9 C7 N1 Pb15 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 59 | -8.85422 | -8.79124 | 8.16 | `OK` |  |
| 19 | louen | `Y:\louen\OPT_ortho\V_BA_near` | H9 C7 N1 Pb15 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 166 | -8.91161 | -8.83108 | 19.79 | `OK` |  |
| 20 | louen | `Y:\louen\OPT_ortho\gas_H2` | H2 | 2 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 3 | -0.00000 | -0.00000 | 0.09 | `OK` |  |
| 21 | louen | `Y:\louen\OPT_ortho\P_BA1_CH` | H8 C7 N1 Pb16 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 97 | -9.07646 | -9.12412 | 10.73 | `OK` |  |
| 22 | louen | `Y:\louen\OPT_ortho\P_BA1_NH` | H8 C7 N1 Pb16 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 104 | -9.05129 | -9.08135 | 11.69 | `OK` |  |
| 23 | louen | `Y:\louen\OPT_ortho\V_BA1_CH` | H8 C7 N1 Pb15 Bi16 Cl16 O32 | 95 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 16 | -8.77926 | -8.77214 | 2.05 | `TRUNCATED_OUTCAR` |  |
| 24 | louen | `Y:\louen\OPT_ortho\V_BA1_NH` | H8 C7 N1 Pb15 Bi16 Cl16 O32 | 95 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 6 | -8.85681 | -8.85707 | 0.79 | `OK` |  |
| 25 | louen | `Y:\louen\OPT_ortho\gas_H2_freq` | H2 | 2 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 13 | -0.00000 | -0.00000 | 0.79 | `FREQ_CALC` |  |
| 26 | louen | `Y:\louen\OPT_ortho\P_BA_freq` | H9 C7 N1 Pb16 Bi16 Cl16 O32 | 97 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 103 | -9.10214 | -9.10237 | 71.51 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 27 | louen | `Y:\louen\OPT_ortho\P_BA2_freq` | H7 C7 N1 Pb16 Bi16 Cl16 O32 | 95 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 91 | -9.04664 | -9.04684 | 67.66 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 28 | louen | `Y:\louen\OPT_ortho\V_BA_near_freq` | H9 C7 N1 Pb15 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 103 | -8.83108 | -8.83142 | 135.97 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 29 | louen | `Y:\louen\OPT_ortho\V_BA1_CH_freq` | H8 C7 N1 Pb15 Bi16 Cl16 O32 | 95 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 97 | -8.76516 | -8.76530 | 149.66 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 30 | louen | `Y:\louen\OPT_ortho\V_BA2_freq` | H7 C7 N1 Pb15 Bi16 Cl16 O32 | 94 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 91 | -8.76013 | -8.76037 | 124.44 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 31 | louen | `Y:\louen\OPT_ortho\gas_BA_freq` | H9 C7 N1 | 17 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 103 | -0.17056 | -0.17050 | 10.32 | `FREQ_CALC` |  |
| 32 | louen | `Y:\louen\OPT_ortho\P_BA1_NH_freq` | H8 C7 N1 Pb16 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 97 | -9.08135 | -9.08141 | 136.37 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 33 | louen | `Y:\louen\OPT_ortho\V_BA1_NH_freq` | H8 C7 N1 Pb15 Bi16 Cl16 O32 | 95 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 97 | -8.85707 | -8.85759 | 154.68 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 34 | louen | `Y:\louen\OPT_ortho\P_BA1_CH_freq` | H8 C7 N1 Pb16 Bi16 Cl16 O32 | 96 | 11.2×21.0×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 97 | -9.12412 | -9.12431 | 137.33 | `OUTCAR_GT_20MB;FREQ_CALC` |  |
| 35 | hxj | `Y:\hxj\TiO2-110-Pd9In2` | Ti60 O119 Pd9 In2 | 190 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 123 | -23.87775 | -23.87838 | 17.46 | `OK` |  |
| 36 | hxj | `Y:\hxj\TiO2-110-Pd9In2\sp` | Ti60 O119 Pd9 In2 | 190 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -23.87838 | -23.87838 | 0.30 | `OK` |  |
| 37 | hxj | `Y:\hxj\TiO2-110-Pd9In2\sp\Pd9In2` | Pd9 In2 | 11 | 14.9×19.7×30.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.77665 | -0.77665 | 0.14 | `OK` |  |
| 38 | hxj | `Y:\hxj\TiO2-110-Pd9In2\sp\TiO2-110` | Ti60 O119 | 179 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -19.39866 | -19.39866 | 0.25 | `OK` |  |
| 39 | hxj | `Y:\hxj\TiO2-110-Pd9Au2` | Ti60 O119 Pd9 Au2 | 190 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 140 | -24.27779 | -24.28446 | 18.16 | `OK` |  |
| 40 | hxj | `Y:\hxj\TiO2-110-Pd9Au2\sp` | Ti60 O119 Pd9 Au2 | 190 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -24.28446 | -24.28446 | 0.30 | `OK` |  |
| 41 | hxj | `Y:\hxj\TiO2-110-Pd9Au2\sp\TiO2-110` | Ti60 O119 | 179 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -19.39953 | -19.39953 | 0.18 | `OK` |  |
| 42 | hxj | `Y:\hxj\TiO2-110-Pd9Au2\sp\Pd9Au2` | Pd9 Au2 | 11 | 14.9×19.7×30.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.92476 | -0.92476 | 0.14 | `OK` |  |
| 43 | hxj | `Y:\hxj\mol\1-p-chloronitrobenzene` | Cl1 O2 N1 C6 H4 | 14 | 20.0×20.0×20.0 | 90/90/90 | 0D-mol | 11 | GGA=-- | 21 | -0.16710 | -0.16749 | 0.59 | `OK` |  |
| 44 | hxj | `Y:\hxj\mol\2-p-chloroaniline` | Cl1 N1 C6 H6 | 14 | 20.0×20.0×20.0 | 90/90/90 | 0D-mol | 11 | GGA=-- | 17 | -0.14449 | -0.14467 | 0.48 | `OK` |  |
| 45 | hxj | `Y:\hxj\mol\3-thiophene` | S1 C4 H4 | 9 | 20.0×20.0×20.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 15 | -0.05145 | -0.05152 | 0.34 | `OK` | 02 |
| 46 | hxj | `Y:\hxj\TiO2-110-Pd9In2-p-chloronitrobenzene` | Ti60 O121 Pd9 In2 Cl1 N1 C6 H4 | 204 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -24.48094 | -24.48094 | 0.24 | `OK` |  |
| 47 | hxj | `Y:\hxj\TiO2-110-Pd9In2-p-chloroaniline` | Ti60 O119 Pd9 In2 Cl1 N1 C6 H6 | 204 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 6 | -24.46199 | -24.46200 | 0.92 | `OK` |  |
| 48 | hxj | `Y:\hxj\TiO2-110-Pd9In2-thiophene` | Ti60 O119 Pd9 In2 S1 C4 H4 | 199 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 4 | -24.25446 | -24.25448 | 0.63 | `OK` | 07 |
| 49 | hxj | `Y:\hxj\TiO2-110-Pd9Au2-p-chloronitrobenzene` | Ti60 O121 Pd9 Au2 Cl1 N1 C6 H4 | 204 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 305 | -24.98800 | -24.93682 | 43.25 | `OUTCAR_GT_20MB` | 08 |
| 50 | hxj | `Y:\hxj\TiO2-110-Pd9Au2-p-chloroaniline` | Ti60 O119 Pd9 Au2 Cl1 N1 C6 H6 | 204 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 149 | -24.93405 | -24.90822 | 21.45 | `OUTCAR_GT_20MB` |  |
| 51 | hxj | `Y:\hxj\TiO2-110-Pd9Au2-thiophene` | Ti60 O119 Pd9 Au2 S1 C4 H4 | 199 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 162 | -24.76725 | -24.69565 | 23.23 | `OUTCAR_GT_20MB` |  |
| 52 | hxj | `Y:\hxj\TiO2-110-Pd9-thiophene` | Ti60 O119 Pd9 S1 C4 H4 | 197 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -24.20402 | -24.20402 | 0.22 | `OK` |  |
| 53 | hxj | `Y:\hxj\C-Cl-BDE\0-Cl-radical` | Cl1 | 1 | 20.0×20.0×20.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.00000 | -0.00000 | 0.06 | `OK` |  |
| 54 | hxj | `Y:\hxj\C-Cl-BDE\0-gas-p-CAN-noCl` | N1 C6 H6 | 13 | 20.0×20.0×20.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.10230 | -0.10230 | 0.10 | `OK` |  |
| 55 | hxj | `Y:\hxj\C-Cl-BDE\1-Pd9-p-CAN-noCl` | Ti60 O119 Pd9 N1 C6 H6 | 201 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -23.81616 | -23.81616 | 0.31 | `OK` |  |
| 56 | hxj | `Y:\hxj\C-Cl-BDE\2-Pd9In2-p-CAN-noCl` | Ti60 O119 Pd9 In2 N1 C6 H6 | 203 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -24.37320 | -24.37320 | 0.32 | `OK` |  |
| 57 | hxj | `Y:\hxj\C-Cl-BDE\3-Pd9Au2-p-CAN-noCl` | Ti60 O119 Pd9 Au2 N1 C6 H6 | 203 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -24.79016 | -24.79016 | 0.32 | `OK` |  |
| 58 | hxj | `Y:\hxj\TiO2-110-Pd9` | Ti60 O119 Pd9 | 188 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 61 | -23.33301 | -23.38748 | 8.91 | `OK` |  |
| 59 | hxj | `Y:\hxj\TiO2-110-Pd9\sp` | Ti60 O119 Pd9 | 188 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -23.38748 | -23.38748 | 0.29 | `OK` |  |
| 60 | hxj | `Y:\hxj\TiO2-110-Pd9\sp\TiO2-110` | Ti60 O119 | 179 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -19.39756 | -19.39756 | 0.27 | `OK` | 06 |
| 61 | hxj | `Y:\hxj\TiO2-110-Pd9\sp\Pd9` | Pd9 | 9 | 14.9×19.7×30.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.53085 | -0.53085 | 0.13 | `OK` |  |
| 62 | hxj | `Y:\hxj\TiO2-110-Pd9-p-chloronitrobenzene` | Ti60 O121 Pd9 Cl1 N1 C6 H4 | 202 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 6 | -23.97941 | -23.97947 | 0.92 | `OK` |  |
| 63 | hxj | `Y:\hxj\TiO2-110-Pd9-p-chloroaniline` | Ti60 O119 Pd9 Cl1 N1 C6 H6 | 202 | 14.9×19.7×30.0 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -23.93152 | -23.93152 | 0.23 | `OK` |  |
| 64 | scotland | `Y:\scotland\opt\P` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 30 | -8.58834 | -8.52920 | 3.20 | `OK` |  |
| 65 | scotland | `Y:\scotland\opt\R` | Pb16 Bi16 Cl16 O34 Ru1 | 83 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 103 | -8.81940 | -8.79681 | 12.75 | `OK` |  |
| 66 | scotland | `Y:\scotland\opt\R-O2` | Pb16 Bi16 Cl16 O36 Ru1 | 85 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 200 | -8.87987 | -8.98896 | 24.94 | `OUTCAR_GT_20MB` |  |
| 67 | scotland | `Y:\scotland\opt\P-O2-Pb` | Pb16 Bi16 Cl16 O34 | 82 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 48 | -8.61462 | -8.61214 | 5.10 | `OK` |  |
| 68 | scotland | `Y:\scotland\opt\RO2` | O2 Ru1 | 3 | 15.0×15.0×15.0 | 90/90/90 | 0D-mol | 11 | GGA=PE | 38 | -0.00487 | -0.00476 | 0.86 | `OK` |  |
| 69 | scotland | `Y:\scotland\opt\P-NEB\P-IM` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 90 | -8.94221 | -8.94850 | 10.05 | `TRUNCATED_OUTCAR` |  |
| 70 | scotland | `Y:\scotland\opt\P-NEB\P-CH2OH` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 143 | -8.98063 | -8.93935 | 15.40 | `OK` |  |
| 71 | scotland | `Y:\scotland\opt\P-NEB\P-CHO` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 164 | -9.03687 | -9.06787 | 19.04 | `OK` |  |
| 72 | scotland | `Y:\scotland\opt\P-NEB\freq-IS` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -8.93935 | -8.93928 | 13.30 | `FREQ_CALC` |  |
| 73 | scotland | `Y:\scotland\opt\P-NEB\freq-TS` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.02008 | -9.02006 | 14.66 | `FREQ_CALC` |  |
| 74 | scotland | `Y:\scotland\opt\P-NEB\freq-FS` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.06787 | -9.06795 | 14.06 | `FREQ_CALC` |  |
| 75 | scotland | `Y:\scotland\opt\P-NEB\freq-IM` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.00143 | -9.00150 | 13.99 | `FREQ_CALC` |  |
| 76 | scotland | `Y:\scotland\opt\R-NEB\R-CH2OH` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.20235 | -9.21748 | 12.36 | `OK` | 05 |
| 77 | scotland | `Y:\scotland\opt\R-NEB\R-CHO` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 2 | -9.25654 | -9.25653 | 0.34 | `OK` |  |
| 78 | scotland | `Y:\scotland\opt\R-NEB\freq-IS` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 115 | -9.21748 | -9.21744 | 14.47 | `FREQ_CALC` |  |
| 79 | scotland | `Y:\scotland\opt\R-NEB\freq-FS` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 115 | -9.25653 | -9.25659 | 14.37 | `FREQ_CALC` |  |
| 80 | scotland | `Y:\scotland\opt\R-NEB\R-IM` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 4 | -9.30125 | -9.30123 | 0.56 | `OK` |  |
| 81 | scotland | `Y:\scotland\opt\R-NEB\R-TS` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -9.31045 | -9.31045 | 0.20 | `OK` |  |
| 82 | scotland | `Y:\scotland\opt\R-NEB\R-TS-scan` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -9.30123 | -9.30123 | 0.20 | `OK` |  |
| 83 | scotland | `Y:\scotland\opt\R-NEB\freq-TS` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 115 | -9.31045 | -9.31049 | 13.76 | `FREQ_CALC` |  |
| 84 | scotland | `Y:\scotland\opt\R-NEB\freq-IM` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 115 | -9.30123 | -9.30131 | 13.85 | `FREQ_CALC` |  |
| 85 | scotland | `Y:\scotland\opt\ts_search\P_TS_accelerated\P_IM_opt` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.00745 | -9.00143 | 12.65 | `OK` |  |
| 86 | scotland | `Y:\scotland\opt\ts_search\P_TS_accelerated\scan_vasp` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -9.02617 | -9.02617 | 0.21 | `OK` |  |
| 87 | scotland | `Y:\scotland\opt\ts_search\P_TS_accelerated\polish` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -9.00253 | -9.00253 | 0.20 | `OK` |  |
| 88 | scotland | `Y:\scotland\opt\ts_search\P_TS_accelerated\freq-P-TS` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 109 | -9.00253 | -9.00282 | 12.80 | `FREQ_CALC` |  |
| 89 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\clean\P` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.52920 | -8.52920 | 0.23 | `OK` |  |
| 90 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\clean\R` | Pb16 Bi16 Cl16 O34 Ru1 | 83 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.79681 | -8.79681 | 0.24 | `OK` |  |
| 91 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\clean\R\slab` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.52068 | -8.52068 | 0.21 | `OK` |  |
| 92 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\clean\R\RuO2` | O2 Ru1 | 3 | 11.2×21.0×25.1 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.00496 | -0.00496 | 0.12 | `OK` |  |
| 93 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\P` | Pb16 Bi16 Cl16 O34 | 82 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.61214 | -8.61214 | 0.25 | `OK` |  |
| 94 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\P\slab` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.52663 | -8.52663 | 0.21 | `OK` |  |
| 95 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\P\mol` | O2 | 2 | 11.2×21.0×25.1 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.00003 | -0.00003 | 0.07 | `OK` |  |
| 96 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\Ru` | Pb16 Bi16 Cl16 O36 Ru1 | 85 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.98896 | -8.98896 | 0.44 | `OK` |  |
| 97 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\Ru\slab` | Pb16 Bi16 Cl16 O34 Ru1 | 83 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.89665 | -8.89665 | 0.45 | `OK` |  |
| 98 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\O2\Ru\mol` | O2 | 2 | 11.2×21.0×25.1 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.00007 | -0.00007 | 0.07 | `OK` |  |
| 99 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\P` | Pb16 Bi16 Cl16 O33 C7 H8 | 96 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.93935 | -8.93935 | 0.25 | `OK` |  |
| 100 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\P\slab` | Pb16 Bi16 Cl16 O32 | 80 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.52318 | -8.52318 | 0.21 | `OK` |  |
| 101 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\P\mol` | O1 C7 H8 | 16 | 11.2×21.0×25.1 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.15224 | -0.15224 | 0.11 | `OK` |  |
| 102 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\Ru` | Pb16 Bi16 Cl16 O35 Ru1 C7 H8 | 99 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -9.21748 | -9.21748 | 0.26 | `OK` |  |
| 103 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\Ru\slab` | Pb16 Bi16 Cl16 O34 Ru1 | 83 | 11.2×21.0×25.1 | 90/90/90 | 2D-slab | 11 | GGA=PE | 1 | -8.87967 | -8.87967 | 0.31 | `OK` |  |
| 104 | scotland | `Y:\scotland\diff-pdos-bader-elf-pla\BA\Ru\mol` | O1 C7 H8 | 16 | 11.2×21.0×25.1 | 90/90/90 | 0D-mol | 11 | GGA=PE | 1 | -0.15685 | -0.15685 | 0.11 | `OK` |  |
