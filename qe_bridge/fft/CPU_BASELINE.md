# 同构 CPU 基线：`pw_cpu.x` 的构建与复现

> 目的：给出与 910C 侧**同输入、同参数（`-np 4 -nk 4 × OMP=4`）**的未打补丁 `pw.x`（记为 `pw_cpu.x`），用于生成 `README.MD` §0.1 主结果表与 §2.7 的对比列。
> 关键前提：**`pw_cpu.x` 必须是未打任何 `qecann` 补丁的二进制**——打过补丁的 `pw.x` 仍会打印 CPU 计时行，但 `vloc_psi` / `sum_band` 已不走 FFTW，拿来当基线会虚高加速比。`run_cpu_baseline.sh` 会用 `nm/strings/ldd` 拦截。

## 1. 推荐做法：独立的未打补丁构建树 `q-e-cpu`

在 A3 容器（`/mnt/workspace/qe_ascend/`）中，保留两棵树：`q-e`（打过补丁、链 `libqecann_vloc.so` / `libqecann_d3.so`）与 `q-e-cpu`（纯净、FFTW3 路径）。

```bash
cd /mnt/workspace/qe_ascend

# 1) 从原始 QE 7.3.1 源码包重出一棵干净树（首选；源码包在容器里的位置按实际调整）
#    若没有源码包，也可从已构建的 q-e 复制后还原 .bak（见第 2 节）
tar -xzf q-e-7.3.1-Release.tar.gz          # 解出 q-e-7.3.1/
mv q-e-7.3.1 q-e-cpu
cd q-e-cpu

# 2) 用与 910C 侧相同的 configure 选项构建（README §3 / §2.7 口径：gfortran 9.4 + OpenBLAS + FFTW3 + OpenMPI）
./configure --enable-openmp --enable-parallel
make pw -j32                                # 产生 bin/pw.x

# 3) 归档为 qe_bridge/pw_cpu.x 并留档环境
cp bin/pw.x ../qe_bridge/pw_cpu.x
chmod +x ../qe_bridge/pw_cpu.x
```

如果容器里没有源码包、只能在现有树上还原，则用下面第 2 节的步骤，并务必确认 `make.inc` 里的 `qecann` 链接参数已清除后再重链。

## 2. 备选做法：在 `q-e` 内还原 `.bak` 后重链（不推荐长期用）

`patch_qe_*.py` 首次运行时把原文备份为 `<file>.bak`，并把 `-lqecann_*` 追加到 `make.inc` 的 `LD_LIBS`（同时备份 `make.inc.bak`）。

```bash
cd /mnt/workspace/qe_ascend/q-e
for f in PW/src/vloc_psi.f90 PW/src/sum_band.f90 dft-d3/core.f90; do
  [ -f "$f.bak" ] && cp -f "$f.bak" "$f" && echo "restored $f"
done
[ -f make.inc.bak ] && cp -f make.inc.bak make.inc
grep -n "qecann" make.inc PW/src/vloc_psi.f90 PW/src/sum_band.f90 dft-d3/core.f90   # 期望：无输出
rm -f bin/pw.x
make pw -j32
cp bin/pw.x ../qe_bridge/pw_cpu.x
# 还原后需要 NPU 版时重新执行三个 patch 脚本 + make pw（见 fft/PATCHES.md）
```

## 3. 交付前校验（必须全部通过）

```bash
cd /mnt/workspace/qe_ascend/qe_bridge
PW_X=$PWD/pw_cpu.x

# 3.1 二进制里不能有 qecann 痕迹（三条都应为空 / 0）
nm -D "$PW_X" 2>/dev/null | grep -c qecann                 # 期望 0
strings "$PW_X" | grep -cE "QECANN-|qecann_vloc|qecann_d3" # 期望 0
ldd "$PW_X" | grep -c qecann                               # 期望 0

# 3.2 与 910C 侧 pw.x 的关键依赖对照（都应链 FFTW3/OpenBLAS/OpenMPI，版本一致）
ldd "$PW_X"  | grep -E "fftw|openblas|mpi" | sort > cpu.ldd
ldd "$PWD/../q-e/bin/pw.x" | grep -E "fftw|openblas|mpi" | sort > npu.ldd
diff cpu.ldd npu.ldd || true

# 3.3 环境快照留档（随日志一起存档）
{ uname -a; lscpu | sed -n 's/^Model name: *//p'; gfortran --version | head -1; mpirun --version | head -1; } > pw_cpu.env
```

`run_cpu_baseline.sh` 在运行前会自动做 3.1 的三项检查，任一命中即退出。

## 4. 跑基线并出对比表

```bash
cd /mnt/workspace/qe_ascend/qe_bridge

# 16 原子超胞（-np 4 -nk 4 OMP=4）→ fft/cpu_super16.log + cpu_super16.env
PW_X=$PWD/pw_cpu.x \
  bash fft/run_cpu_baseline.sh fft/../bench_c_super16.in 4 4 4

# 可选：40 vCPU 公平基线（补 README §0.3 的对照口径）
PW_X=$PWD/pw_cpu.x OUTDIR=$PWD/repro_out \
  bash fft/run_cpu_baseline.sh bench_c_super16.in 4 4 10

# 与 910C 日志对比（打印 x CPU / x WALL / vloc 单次稳态 / dE）
python3 fft/parse_pw_timing.py --compare fft/cpu_super16.log npu_super16.log
```

## 5. 与 `README.MD` 主结果表对应的实测记录（16 核 CPU，`-np 4 -nk 4 × OMP=4`）

| 指标 (`bench_c_super16.in`) | CPU 基线 `FFTW3` | 910C 双 Die（11-op 融合） | 加速比 |
| --- | ---: | ---: | ---: |
| `! total energy` | `-183.57308483 Ry` | `-183.57309185 Ry` | `-7.02e-6 Ry` |
| `PWSCF` CPU / WALL | `52.70s / 14.57s` | `8.53s / 4.55s` | `6.18× / 3.20×` |
| `electrons` CPU / WALL | `46.06s / 12.70s` | `6.22s / 2.64s` | `7.41× / 4.81×` |
| `vloc_psi` (71 calls) CPU / WALL | `38.37s / 9.30s` | `2.27s / 2.05s`（稳态 `8.72 ms/call`） | `16.90× / 4.45×`（稳态 `15.0×`） |
| `sum_band` (8 calls) CPU / WALL | `6.48s / 1.75s` | `0.66s / 0.33s`（6-op 融合） | `9.82× / 5.30×` |
| `fftw` calls | `4,728`（`10.29s` WALL） | `0` | `-100%` |
| 含力+应力 `PWSCF` | `53.81s / 14.97s` | `9.78s / 4.79s` | `5.50× / 3.13×` |

> 数值以 `README.MD` §0.1 为准；本表仅做复现对照，若二者不一致以 README 主表为准并回写修正。

## 6. 日志归档约定

每次基线运行请把三类文件放入 `docs/logs/<date>_<case>/`：

* `cpu_<case>.log`（`run_cpu_baseline.sh` 产出）、`cpu_<case>.env`（host / 命令 / 依赖快照）；
* `npu_<case>.log`（910C 侧 `pw.x` stdout）；
* `parse_compare.txt`（`parse_pw_timing.py --compare` 输出）。

仓库当前尚未收录原始日志文本（只含 README 汇总数字），补齐后审稿/复现可直接核对。
