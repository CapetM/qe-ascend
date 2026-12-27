# `docs/figs/` — 图件与数据来源

全部图由 `gen_figs.py`（图 1–3）与 `plot_scaling.py`（图 4）用 matplotlib 生成，同时输出 `.png`（220 dpi）与 `.svg`（矢量，可进论文）。图中文字统一英文（避免字体依赖），口径与 `README.MD` §0.1 / §2.2–2.7 一致；区间值取中位数作柱高，误差棒画原区间。

| 图 | 文件 | 内容 | 数据来源 |
| --- | --- | --- | --- |
| Fig. 1 | `fig1_callchain.{png,svg}` | `pw.x` → `iso_c_binding` → `libqecann_vloc.so`（① `vloc_psi` 11-op / ② `sum_band` 6-op）调用链；三条泳道：Fortran 入口 / C++ 流水线 / 910C 硬件与证据条 | README §0.1、§2.4–2.7；`sum_band 0.33 s` 与 `vloc 8.72 ms/call` 为 6-op 融合后实测（README 顶部主结果表） |
| Fig. 2 | `fig2_fusion_waterfall.{png,svg}` | 46→11 ops 融合：稳态 per-call 延迟三级台阶（15.66 → 12.69 → 8.46 ms）、ops / HBM 流量降幅、11-op 组成、融合后 8.85 ms 的三段拆分（NPU / PCIe / pack） | README §2.5(2)(3)（区间 `14.19–17.14`、`11.55–13.83`、`7.81–9.11`；`7.17–8.83 → 3.75–4.54`；流量 `7.3 → 2.1 GB/call`；占比 `dev=0, calls=71`） |
| Fig. 3 | `fig3_coldstart_amortization.{png,svg}` | 冷启动摊薄投影：`T(N)=1.47 s + s·N`，`N=1` 实测点（SCF 3.20×、+force/stress 3.13×），渐近极限 4.73× / 4.51×，内嵌 N=1/3/5/10 投影表 | 实测点：README §0.1 主表（`14.57→4.55 s`、`14.97→4.79 s`）；`τ=1.47 s` 来自 §2.5 冷启动统计。**N>1 为模型投影，待 `relax` 实测确认** |
| Fig. 4 | `fig4_size_scaling.{png,svg}` | 规模/网格缩放占位图：当前只有 4 原子（electrons 1.38×）与 16 原子（PWSCF 3.20×）两点 | `scaling_data.csv`。补完 32/64 原子与 40 vCPU 基线后追加行即可重画 |

## 重生成

```bash
python docs/figs/gen_figs.py        # 图 1–3 + 调 plot_scaling.py 生成图 4
python docs/figs/plot_scaling.py    # 只重画图 4
```

依赖：`python>=3.9`、`matplotlib>=3.7`（无其他依赖）。

## 待补（数据到位后）

1. **Fig. 3**：`relax` 5–10 离子步实测点（首步 + 稳态步），替换投影曲线上的空心点；若实测与模型偏差 >10%，改画实测折线。
2. **Fig. 4**：向 `scaling_data.csv` 追加 `32/64` 原子行、4 原子/16 原子的 40 vCPU（`-np 4 × OMP=10`）CPU 基线行；`speedup` 列留空会自动按 `wall_cpu_s / wall_910c_s` 计算。`plot_scaling.py` 会按 `metric`（PWSCF / electrons）与 `cpu_cores`（16 / 40）自动选 marker。
3. 图注（caption）建议：中文稿直接用表内文字扩成句；投稿时 Fig.1 可拆为 (a) 调用链 / (b) 时间分解。

## 数值口径提醒

* Fig. 2(a) 三个台阶分别对应：Fortran 5 中转数组基线、零中转直写（OpenMP pack）、5D 融合（11 ops）；柱高为 README 中给出的区间中点，误差棒为原区间——**不是**误差/标准差。
* Fig. 2(d) 的 8.85 ms 为 `dev=0, calls=71` 的三段均值之和（`4.46+3.42+0.97`），与主表 `avg_tot 7.81–9.11 ms` 的中位 8.46 ms 略有差别，属测量批次差异，引用时以主表区间为准。
