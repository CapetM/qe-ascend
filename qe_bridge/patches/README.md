# `qe_bridge/patches/` — 可 `git apply` 的 QE 7.3.1 补丁（unified diff）

由 `make_patches.py` 在 **QE 7.3.1 官方源码**上运行 `qe_bridge/` 原补丁脚本后 `git diff` 生成，**与脚本产物逐字节一致**（见下方 sha256 对照），并已通过 `git apply --check` + `git apply` 验证。

## 文件

| 补丁 | 目标（相对 QE 源码根） | 内容 | 对应脚本 |
| --- | --- | --- | --- |
| `0001-dft-d3-offload-core.patch` | `dft-d3/core.f90` | `pbcedisp` `version==3` 两体循环 → `qecann_d3_zero_2body`（`libqecann_d3.so`） | `../patch_qe_d3.py` |
| `0002-pw-vloc-psi-5d-aclnnmm.patch` | `PW/src/vloc_psi.f90` | `vloc_psi_k` 非 TG 路径 → `qecann_vloc_psi_3d_sparse`（零中转 + 5D 融合 `aclnnMm`，`libqecann_vloc.so`） | `fft/patch_qe_vloc_sparse.py` |
| `0003-pw-sum-band-5d-aclnnmm.patch` | `PW/src/sum_band.f90` | `sum_band_k` 的 `wave_g2r + get_rho` → `qecann_sum_band_3d`（6-op 融合 invFFT3D + `|ψ|²`） | `fft/patch_qe_sumband.py` |

> `fft/patch_qe_vloc.py`（旧版 `qecann_vloc_psi_3d`）是 `0002` 的前身（被 sparse 版整文件覆盖），**不生成补丁**，仅留作对照。

## 应用（在 QE 源码树上，顺序固定：0001 → 0002 → 0003）

```bash
cd /mnt/workspace/qe_ascend/q-e
git apply --check /mnt/workspace/qe_ascend/qe_bridge/patches/0001-dft-d3-offload-core.patch \
  && git apply   /mnt/workspace/qe_ascend/qe_bridge/patches/0001-dft-d3-offload-core.patch
git apply --check /mnt/workspace/qe_ascend/qe_bridge/patches/0002-pw-vloc-psi-5d-aclnnmm.patch \
  && git apply   /mnt/workspace/qe_ascend/qe_bridge/patches/0002-pw-vloc-psi-5d-aclnnmm.patch
git apply --check /mnt/workspace/qe_ascend/qe_bridge/patches/0003-pw-sum-band-5d-aclnnmm.patch \
  && git apply   /mnt/workspace/qe_ascend/qe_bridge/patches/0003-pw-sum-band-5d-aclnnmm.patch
```

或直接从 `qe_bridge/patches/` 目录执行 `git -C ../q-e apply 0001-*.patch 0002-*.patch 0003-*.patch`。

`q-e` 不是 git 仓库时 `git apply` 也可用（`--directory` 不需要；直接给路径即可，`git apply` 会按当前目录解析 `a/`、`b/` 前缀，故须在 QE 源码根执行）。

## 不在 diff 里的部分：`make.inc` 的链接参数

三个补丁脚本会同时把动态库链接参数追加到 `make.inc` 的 `LD_LIBS`（并备份 `make.inc.bak`），这属于容器路径相关配置，**未放入 `.patch`**，用 diff 路线时手工加一次即可：

```bash
cd /mnt/workspace/qe_ascend/q-e
cp -n make.inc make.inc.bak
# 在 LD_LIBS 行末尾追加（路径按实际容器目录）
#   -L/mnt/workspace/qe_ascend/qe_bridge/build     -Wl,-rpath,/mnt/workspace/qe_ascend/qe_bridge/build     -lqecann_d3
#   -L/mnt/workspace/qe_ascend/qe_bridge/fft/build -Wl,-rpath,/mnt/workspace/qe_ascend/qe_bridge/fft/build -lqecann_vloc
python3 - <<'PY'
from pathlib import Path
mk = Path("make.inc")
lines = mk.read_text().splitlines()
flag = ("-L/mnt/workspace/qe_ascend/qe_bridge/build -Wl,-rpath,/mnt/workspace/qe_ascend/qe_bridge/build -lqecann_d3 "
        "-L/mnt/workspace/qe_ascend/qe_bridge/fft/build -Wl,-rpath,/mnt/workspace/qe_ascend/qe_bridge/fft/build -lqecann_vloc")
for i, ln in enumerate(lines):
    if ln.startswith("LD_LIBS") and "lqecann" not in ln:
        lines[i] = ln + " " + flag
        break
mk.write_text("\n".join(lines) + "\n")
PY
make pw -j32
```

## 重生成与校验

需要本机有 `git`（`make_patches.py` 会自动从 GitLab 下载 QE 7.3.1 三个源文件；离线环境用 `--qe-src <QE源码根>`）：

```bash
cd qe_bridge/patches
python3 make_patches.py --check          # 只校验现有 .patch（下载/读本地源码 → git apply --check → 内容哈希比对）
python3 make_patches.py                  # 重新生成并校验（覆盖三个 .patch）
python3 make_patches.py --qe-src /mnt/workspace/qe_ascend/q-e   # 用容器内已有 QE 源码树
```

本次生成/校验记录（2026-12-28）：

```
[PASS] git apply --check 0001-dft-d3-offload-core.patch
[PASS] git apply --check 0002-pw-vloc-psi-5d-aclnnmm.patch
[PASS] git apply --check 0003-pw-sum-band-5d-aclnnmm.patch
All patches verified.      # 断言：apply 后文件 sha256 == 原补丁脚本产物的 sha256
```

## 源文件指纹（QE 7.3.1 官方，GitLab `QEF/q-e` tag `qe-7.3.1`）

| 文件 | 原始 sha256 | 打补丁后 sha256 |
| --- | --- | --- |
| `PW/src/vloc_psi.f90` | `073b823d075fe118aca3f236d5c0ecadc7796579e21cc6914308434f1529a1ba` | `b2a5c4b2cc46f46f58c898d6aa41f4f60943804dcc24fd1b946b9bb3820131b4` |
| `PW/src/sum_band.f90` | `c769b478a28990ec03348c0e3beac2f784cc12284e2b92f23d8d79cffd4282ee` | `08b2b0317e6f056904954a2d0c03cbce10570603c43a60ef4f944e32e28fc28e` |
| `dft-d3/core.f90` | `bc7ae59463cd56b48e095674522b64f924df1159cf500373c5d239a4a8dce0c8` | `92d121fab089f4543b6f9c806cbbe3d3c3e72bbe52425e35873ab61f84b7c371` |

> 哈希按 LF 换行计算。容器内 `q-e` 若带本地改动（或补丁脚本在 Windows 上以 CRLF 写盘），哈希会不同——以 `make_patches.py --qe-src` 的检查结果为准。

## 与 Python 脚本路线的关系

* 两者**二选一**即可，输出相同：`patch_qe_*.py` 额外负责 `make.inc` 追加、`.bak` 备份与登录/断言提示；`.patch` 适合 code review、`git apply`、上游 issue/PR。
* 两条路线都**不要重复叠加**：脚本总是从 `.bak` 重写，重复跑无副作用；`.patch` 在已打补丁的树上会 `apply --check` 失败（这是预期的保护）。

## 回滚

```bash
# 脚本路线：从 .bak 还原后重编
cd /mnt/workspace/qe_ascend/q-e
for f in PW/src/vloc_psi.f90 PW/src/sum_band.f90 dft-d3/core.f90 make.inc; do
  [ -f "$f.bak" ] && cp -f "$f.bak" "$f"
done
make pw -j32
# diff 路线：反序反向应用
git apply -R 0003-pw-sum-band-5d-aclnnmm.patch 0002-pw-vloc-psi-5d-aclnnmm.patch 0001-dft-d3-offload-core.patch
```
