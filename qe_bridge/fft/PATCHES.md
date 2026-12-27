# QE 7.3.1 补丁清单（`qe_bridge/`）

所有补丁都是"从 `.bak` 原文一次性重写目标文件"的幂等脚本：首次运行会把原文件备份为 `<file>.bak`，之后每次执行都从 `.bak` 重新生成，**重复执行不会叠加**，**回滚 = 从 `.bak` 还原 + `make pw`**。

## 1. 补丁一览

| # | 脚本 | 目标文件（QE_ROOT = `/mnt/workspace/qe_ascend/q-e`） | 修改函数 | C 导出符号（动态库） | 定位 |
| --- | --- | --- | --- | --- | --- |
| 1 | `fft/patch_qe_vloc_sparse.py` | `PW/src/vloc_psi.f90` | `vloc_psi_k`（非 TG 路径） | `qecann_vloc_psi_3d_sparse`（`libqecann_vloc.so`） | **主线 A 最终版**：零中转直写 + 5D 融合 `aclnnMm` |
| 1' | `fft/patch_qe_vloc.py` | `PW/src/vloc_psi.f90` | `vloc_psi_k` | `qecann_vloc_psi_3d`（`libqecann_vloc.so`） | 历史版（FP32 中转数组），被 #1 覆盖，仅留作对照，**不要与 #1 同时使用** |
| 2 | `fft/patch_qe_sumband.py` | `PW/src/sum_band.f90` | `sum_band_k` | `qecann_sum_band_3d`（`libqecann_vloc.so`） | 主线 A：`invFFT3D` + `|psi|^2` → `rho%of_r` 卸载 |
| 3 | `patch_qe_d3.py` | `dft-d3/core.f90` + `make.inc` | `pbcedisp`（`version==3` 分支） | `qecann_d3_zero_2body`（`libqecann_d3.so`） | 主线 A 附件（§3）：DFT-D3 两体色散卸载 |

## 2. 每个补丁改了什么

### 2.1 `fft/patch_qe_vloc_sparse.py`（主线 A，最终版）

* 在 `vloc_psi_k` 开头注入 `iso_c_binding` 接口：
  `qecann_vloc_psi_3d_sparse(lda, n, m, nr1, nr2, nr3, igk, nl, psi, v_r, hpsi)`，`psi/hpsi` 为 `COMPLEX(c_double)`，`v_r` 为 `REAL(c_double)`。
* 把非 TG 路径的 `DO ibnd = 1, m` 整段（`wave_g2r → psic*v → wave_r2g → hpsi += vpsi`）替换为一次 C 调用：输运 `igk(*)/nl(*)` 与 `v_r` 由 C++ 侧在 ACL 锁页内存里并行清零 + 散射/收集（零 Fortran 中转数组），骨架板阵列/FFT/`5D aclnnMm` 融合全部在 `qecann_vloc.cpp`。
* 尺寸守卫：要求 `dffts%nr1*nr2*nr3 == dffts_nnr`，不满足时回退原 Fortran 循环。
* 失败行为：`rc /= 0` 打印 `[QECANN-VLOC] ERROR rc=` 并 `STOP 1`（不静默回退）。
* 末尾把 `-L<mnt/workspace/qe_ascend/qe_bridge/fft/build> -Wl,-rpath,... -lqecann_vloc` 追加到 `make.inc` 的 `LD_LIBS`（已含则跳过）。

### 2.2 `fft/patch_qe_sumband.py`（主线 A）

* 在 `sum_band_k` 声明区注入 `qecann_sum_band_3d(m, nr1, nr2, nr3, in_re, in_im, wg, rho_r)` 接口与 `qec_sb_*` 局部量。
* 在 `DO ibnd = ibnd_start, ibnd_end` 前重置 `qec_sb_done = .FALSE.`。
* 把 `wave_g2r(evc) → get_rho(psic) → rho%of_r` 替换为：先把整个 k 点的 `evc` 批量散射进 `qec_sb_re/im`（权重 `wg/omega`），每 k 点只调一次 `qecann_sum_band_3d`，由 C++ 侧做 `invFFT3D` + `|psi|^2` 累加进 `rho%of_r(:,current_spin)`。
* 守卫：仅当 `nr1*nr2*nr3 == dffts%nnr` 且非 `metaGGA / xdm` 时走 NPU 路径，否则保持原 Fortran 路径。
* 失败行为：`rc /= 0` 打印 `[QECANN-SUMBAND] ERROR rc=` 并 `STOP 1`。

### 2.3 `patch_qe_d3.py`（主线 A 附件 / Layer 1）

* 在 `pbcedisp` 注入 `qecann_d3_zero_2body(n_pairs, dx, dy, dz, c6, c8, r0, s6, s8, sr6, sr8, out_e6, out_e8, out_fx, out_fy, out_fz)` 接口与可增长缓冲 `qec_dx..qec_r0`（`move_alloc` 倍增扩容）。
* 把 `version==3/5` 分支里逐对累加 `e6/e8` 的循环改成：收集所有满足条件的无序原子对（`c6/c8` 乘 `0.5`），一次调 `qecann_d3_zero_2body`，再 `e6 = -dble(qec_e6)`、`e8 = -dble(qec_e8)`。
* 失败行为：`rc /= 0` 打印 `[QECANN-D3] ERROR rc=` 并 `STOP 1`。
* `make.inc` 追加 `-L<mnt/workspace/qe_ascend/qe_bridge/build> -Wl,-rpath,... -lqecann_d3`。

## 3. 推荐应用顺序

```bash
cd /mnt/workspace/qe_ascend/qe_bridge

# 0) 先编两个动态库（dav-2201，无 camodel）
( cd build     && ASCEND_INSTALL_PATH=/home/developer/Ascend/cann-9.0.0 cmake -DNPU_ARCH=dav-2201 .. && make -j8 )   # libqecann_d3.so
( cd fft/build && ASCEND_INSTALL_PATH=/home/developer/Ascend/cann-9.0.0 cmake -DNPU_ARCH=dav-2201 .. && make -j8 )   # libqecann_vloc.so

# 1) 打补丁（幂等，自动 .bak）
python3 patch_qe_d3.py
python3 fft/patch_qe_vloc_sparse.py
python3 fft/patch_qe_sumband.py

# 2) 重编 pw.x
cd /mnt/workspace/qe_ascend/q-e && make pw -j32
```

> 若要做 P1 / 历史对照：在步骤 1 中把 `patch_qe_vloc_sparse.py` 换成 `patch_qe_vloc.py` 即可（两者都从同一个 `vloc_psi.f90.bak` 生成，后执行者生效）。

## 4. 校验与回滚

```bash
# 校验 1：二进制确实链接了桥接库（应列出 libqecann_vloc.so / libqecann_d3.so）
ldd /mnt/workspace/qe_ascend/q-e/bin/pw.x | grep qecann

# 校验 2：补丁点已生效（应各有 1 处命中）
grep -c qecann_vloc_psi_3d_sparse /mnt/workspace/qe_ascend/q-e/PW/src/vloc_psi.f90
grep -c qecann_sum_band_3d       /mnt/workspace/qe_ascend/q-e/PW/src/sum_band.f90
grep -c qecann_d3_zero_2body     /mnt/workspace/qe_ascend/q-e/dft-d3/core.f90

# 校验 3：运行时无 [QECANN-*] ERROR、SCF 收敛、fftw 计时消失
grep -E "JOB DONE|QECANN|fftw" npu_super16.log

# 回滚全部（恢复原文 + 重编）
cd /mnt/workspace/qe_ascend/q-e
for f in PW/src/vloc_psi.f90 PW/src/sum_band.f90 dft-d3/core.f90 make.inc; do
  [ -f "$f.bak" ] && cp -f "$f.bak" "$f"
done
make pw -j32
```

## 5. 与 CPU 基线的隔离

* CPU 基线使用 `pw_cpu.x`（未打补丁的独立构建，或任意未打补丁的 `pw.x`），见 `run_cpu_baseline.sh`；脚本会用 `nm -D` / `strings` / `ldd` 检查不含 `qecann` 符号，命中即拒绝运行。
* 已打过补丁的 `pw.x` **不能**拿来当 CPU 基线：它仍会打印 CPU 侧计时，但 `vloc_psi`/`sum_band` 已不再调用 FFTW。

## 6. 预生成的 unified diff（`qe_bridge/patches/`）

上面 4 个 Python 脚本的等价 `git apply` 补丁已离线生成并校验（基于 QE 7.3.1 官方源码 sha256 锚定）：

| 补丁 | 对应脚本 | 目标 |
| --- | --- | --- |
| `0001-dft-d3-offload-core.patch` | `../patch_qe_d3.py` | `dft-d3/core.f90` |
| `0002-pw-vloc-psi-5d-aclnnmm.patch` | `patch_qe_vloc_sparse.py` | `PW/src/vloc_psi.f90` |
| `0003-pw-sum-band-5d-aclnnmm.patch` | `patch_qe_sumband.py` | `PW/src/sum_band.f90` |

用法与重生成见 `../patches/README.md`（`make_patches.py` 可复现生成并跑 `git apply --check`）。`make.inc` 的 `LD_LIBS` 追加不在这三个 diff 里，仍由脚本处理（或按 `../patches/README.md` 手工追加）。
