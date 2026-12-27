#!/usr/bin/env python3
"""Generate the README/paper figures for the CANN-DFT project.

Numbers are taken from README.MD (sections 0.1, 2.2-2.7) and the force+stress /
6-op sum_band runs; ranges are plotted as whiskers (bar height = range midpoint).

Run:  python docs/figs/gen_figs.py
Out:  docs/figs/fig{1..4}_*.{png,svg}
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE = "#2f6fb3"
ORANGE = "#d9822b"
GREEN = "#2e9e6b"
GRAY = "#8c96a3"
RED = "#c0392b"
LIGHT = "#eef3f9"
LIGHT_G = "#eaf5ef"
LIGHT_O = "#fdf3e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#5b6570",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dde3ea",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
})


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=220, facecolor="white")
    fig.savefig(HERE / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print(f"[fig] {name}.png / .svg")


# ----------------------------------------------------------------------------
# Fig 1: pw.x call chain architecture
# ----------------------------------------------------------------------------
def fig1_callchain() -> None:
    fig = plt.figure(figsize=(7.6, 5.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec="#4a5561", fs=7.4, weight="normal", color="#1d2733"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.25,rounding_size=1.1",
                                    linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight=weight, color=color, linespacing=1.22, zorder=4)

    def arrow(x0, y0, x1, y1, color="#4a5561", lw=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     linewidth=lw, color=color, zorder=2, shrinkA=0, shrinkB=0))

    # swim lanes
    for y0, y1, fc in [(75, 99, LIGHT), (26, 73, LIGHT_G), (4, 23, LIGHT_O)]:
        ax.add_patch(FancyBboxPatch((0.8, y0), 98.4, y1 - y0,
                                    boxstyle="round,pad=0.2,rounding_size=1.0",
                                    linewidth=0.0, facecolor=fc, zorder=0))

    # ---- lane 1: Fortran entry points
    ax.text(2.2, 96.6, "pw.x   (Fortran 90, QE 7.3.1,  -np 4 -nk 4)", fontsize=7.8,
            color="#3f4a56", fontweight="bold", va="top")
    box(4, 79.5, 38, 12,
        "① vloc_psi_k   (PW/src/vloc_psi.f90)\n71 calls / SCF · hpsi += V_loc · ψ\nCPU 131.0 ms/call steady", fs=7.4)
    box(58, 79.5, 38, 12,
        "② sum_band_k   (PW/src/sum_band.f90)\n8 calls / SCF · ρ += w_g |ψ_g|²\nCPU 1.75 s / 8 calls steady", fs=7.4)

    # ---- lane 2: C++ / ACL pipelines
    ax.text(98.4, 71.8,
            "libqecann_vloc.so  /  libqecann_d3.so  —  C++ ACL session (one per MPI rank)",
            fontsize=7.0, color="#3f4a56", fontweight="bold", ha="right", va="top")

    # row 1: vloc_psi
    ax.text(3.0, 65.2, "① vloc_psi path  —  8.72 ms/call steady, 15.0× faster than CPU (131.0 ms)",
            fontsize=7.0, color="#14532d", fontweight="bold", va="bottom")
    y1, h1 = 50.5, 11.5
    xs = [(3.0, 17.0), (22.0, 12.0), (36.5, 29.0), (68.0, 12.0), (82.5, 15.0)]
    box(xs[0][0], y1, xs[0][1], h1, "0-copy pack\n5D [B,D1,D2,2,D3]\nOpenMP", fs=6.9)
    box(xs[1][0], y1, xs[1][1], h1, "H2D\npinned buffer\n~2.1 GB/call", fs=6.9)
    box(xs[2][0], y1, xs[2][1], h1,
        "6× aclnnMm + 4× perm5 + 1× mulV5\nfused 5D Cube 3D FFT  (11 ops ← 46 ops)\nCube core: 20 AIC · FP32 (cubeType=0)",
        fc="#dff3e7", ec=GREEN, fs=7.0, weight="bold", color="#14532d")
    box(xs[3][0], y1, xs[3][1], h1, "D2H\nhpsi back", fs=6.9)
    box(xs[4][0], y1, xs[4][1], h1, "unpack\nhpsi += V·ψ", fs=6.9)
    for i in range(4):
        arrow(xs[i][0] + xs[i][1] + 0.3, y1 + h1 / 2, xs[i + 1][0] - 0.3, y1 + h1 / 2)

    # row 2: sum_band
    ax.text(3.0, 45.2, "② sum_band path  —  0.33 s / 8 calls steady, 5.30× faster than CPU (1.75 s)",
            fontsize=7.0, color="#14532d", fontweight="bold", va="bottom")
    y2, h2 = 31.0, 11.0
    box(xs[0][0], y2, xs[0][1], h2, "0-copy pack\nψ(k,g) → evc, w_g/Ω", fs=6.9)
    box(xs[1][0], y2, xs[1][1], h2, "H2D\ncomplex ψ", fs=6.9)
    box(xs[2][0], y2, xs[2][1], h2,
        "6-op fused invFFT3D + |ψ|² → ρ\nsame 5D block-aclnnMm scheme  (6 ops)",
        fc="#dff3e7", ec=GREEN, fs=7.0, weight="bold", color="#14532d")
    box(xs[3][0], y2, xs[3][1], h2, "D2H\nρ", fs=6.9)
    box(xs[4][0], y2, xs[4][1], h2, "ρ%of_r +=", fs=6.9)
    for i in range(4):
        arrow(xs[i][0] + xs[i][1] + 0.3, y2 + h2 / 2, xs[i + 1][0] - 0.3, y2 + h2 / 2)

    # ---- lane 3: hardware / evidence strip
    ax.text(2.2, 21.4, "Ascend 910C  Ascend910_9362   (2 dies, 20 Cube cores / 40 Vector cores, 64 GiB HBM)",
            fontsize=7.8, color="#3f4a56", fontweight="bold", va="top")
    yb, hb = 6.0, 11.0
    box(3.0, yb, 21.5, hb, "Cube cores\n6× aclnnMm per vloc call", fs=6.9)
    box(27.0, yb, 21.5, hb, "PCIe H2D + D2H\n3.42 ms of 8.85 ms (38.6%)", fs=6.9)
    box(51.0, yb, 21.5, hb, "FFTW calls\n4,728 → 0  (−100%)", fs=6.9, ec=GREEN, color="#14532d")
    box(75.0, yb, 22.0, hb, "accuracy\nΔE = −6.9×10⁻⁶ Ry\n(−5.9 µeV/atom)", fs=6.8, ec=GREEN, color="#14532d")

    ax.text(99, 1.2,
            "Layer 0/1 attachment: dft-d3/core.f90 pbcedisp → libqecann_d3.so (2-body D3, not on the hot path)",
            ha="right", va="bottom", fontsize=6.5, color=GRAY, style="italic")
    save(fig, "fig1_callchain")


# ----------------------------------------------------------------------------
# Fig 2: fusion gains & bottleneck migration (46 -> 11 ops)
# ----------------------------------------------------------------------------
def fig2_fusion() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    axA, axB, axC, axD = axes.ravel()

    # (A) steady per-call latency milestones (ms), mid of range with whiskers
    labels = ["Fortran\nbaseline\n(staging)", "0-copy\npack\n(OpenMP)", "5D fused\n(11 ops)"]
    mid = np.array([(14.19 + 17.14) / 2, (11.55 + 13.83) / 2, (7.81 + 9.11) / 2])
    err = np.array([(17.14 - 14.19) / 2, (13.83 - 11.55) / 2, (9.11 - 7.81) / 2])
    cols = [GRAY, BLUE, GREEN]
    axA.bar(labels, mid, color=cols, width=0.58, zorder=3)
    axA.errorbar(range(3), mid, yerr=err, fmt="none", ecolor="#333333", capsize=3.5, lw=1.0, zorder=4)
    for i, v in enumerate(mid):
        axA.text(i, v + err[i] + 0.45, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axA.set_ylabel("steady vloc_psi latency (ms/call)")
    axA.set_ylim(0, 20.5)
    axA.set_title("(a) per-call steady latency (avg_tot, range as whisker)", fontsize=8.5, loc="left")
    axA.annotate("", xy=(2.42, 18.3), xytext=(0.45, 18.3),
                 arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1))
    axA.text(1.4, 18.6, "1.88× cumulative", ha="center", color=RED, fontsize=7.8, fontweight="bold")

    # (B) ops and HBM traffic drop
    metrics = ["ACL ops / call", "HBM traffic\n(GB / call)"]
    before = np.array([46.0, 7.3])
    after = np.array([11.0, 2.1])
    x = np.arange(2)
    w = 0.34
    axB.bar(x - w / 2, before, w, color=GRAY, label="before", zorder=3)
    axB.bar(x + w / 2, after, w, color=GREEN, label="5D fused", zorder=3)
    for i in range(2):
        axB.text(x[i] - w / 2, before[i] + 0.6, f"{before[i]:g}", ha="center", fontsize=7.6)
        axB.text(x[i] + w / 2, after[i] + 0.6, f"{after[i]:g}", ha="center", fontsize=7.6, fontweight="bold")
        pct = (after[i] / before[i] - 1) * 100
        axB.text(x[i], max(before[i], after[i]) + 4.0, f"{pct:.0f}%", ha="center", color=GREEN,
                 fontsize=8.2, fontweight="bold")
    axB.set_xticks(x, metrics)
    axB.set_ylim(0, 56)
    axB.set_ylabel("count / GB")
    axB.set_title("(b) what the fusion removed", fontsize=8.5, loc="left")
    axB.legend(fontsize=7.2, frameon=False, loc="upper right")

    # (C) ops 46 -> 11 and 11-op composition
    axC.barh([1, 0], [11, 46], color=["#cfead9", GRAY], height=0.5, zorder=2)
    axC.text(46, 0, "46", va="center", ha="right", fontsize=8.5, fontweight="bold", color="white", zorder=4)
    axC.text(11, 1, "   11 = 6 aclnnMm + 4 perm5 + 1 mulV5", va="center", ha="left",
             fontsize=7.1, fontweight="bold", color="#14532d", zorder=4)
    axC.set_yticks([0, 1], ["46-op\n(pre)", "11-op\n(post)"])
    axC.set_xlim(0, 64)
    axC.set_title("(c) ops 46 → 11, device 8.00 → 4.15 ms (−48%)", fontsize=8.5, loc="left")
    axC.set_xlabel("ACL operator count per vloc_psi call")
    axC.text(0.02, 0.62, "traffic falls 71% but device time only 48%\n→ compute / launch share is rising",
             transform=axC.transAxes, fontsize=7.0, color="#4a5561", va="bottom")

    # (D) steady breakdown after fusion
    parts = [("NPU device", 4.46, GREEN), ("PCIe H2D+D2H", 3.42, ORANGE), ("pack/unpack", 0.97, BLUE)]
    left, total = 0.0, sum(p[1] for p in parts)
    for name, v, c in parts:
        axD.barh([0], [v], left=left, color=c, height=0.42, zorder=3, edgecolor="white")
        pct = v / total * 100
        if pct > 12:
            axD.text(left + v / 2, 0, f"{name}\n{v:.2f} ms ({pct:.1f}%)", ha="center", va="center",
                     fontsize=7.4, color="white", fontweight="bold")
        else:
            axD.annotate(f"{name}: {v:.2f} ms ({pct:.1f}%)", xy=(left + v / 2, 0.22),
                         xytext=(left + v / 2 - 1.5, 0.64), ha="center", fontsize=6.9, color="#1d2733",
                         arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
        left += v
    axD.set_xlim(0, 10.3)
    axD.set_ylim(-0.55, 1.0)
    axD.set_yticks([])
    axD.set_xlabel("ms per steady vloc_psi call (avg, calls=71)")
    axD.set_title("(d) bottleneck after fusion: PCIe + pack = 49.6%", fontsize=8.5, loc="left")

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    save(fig, "fig2_fusion_waterfall")


# ----------------------------------------------------------------------------
# Fig 3: cold-start amortization model (measured N=1 + projection)
# ----------------------------------------------------------------------------
def fig3_coldstart() -> None:
    tau = 1.47  # one-off aclInit + pinned alloc + OpAPI compile (s)
    N = np.arange(1, 21)
    cases = [
        ("SCF only", 14.57, 4.55, 3.20, GREEN, "-"),
        ("SCF + force + stress", 14.97, 4.79, 3.13, BLUE, "--"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for name, cpu_step, npu1, meas, col, ls in cases:
        s = npu1 - tau
        S = cpu_step * N / (tau + s * N)
        ax.plot(N, S, ls, color=col, lw=1.7, label=f"{name} (projection)")
        ax.scatter([1], [meas], s=46, color=col, zorder=5, edgecolor="white", linewidth=0.9)
        asym = cpu_step / s
        ax.axhline(asym, color=col, ls=":", lw=1.0, alpha=0.85)
        ax.text(20.4, asym, f"limit {asym:.2f}×", fontsize=7.2, color=col, va="center", fontweight="bold")

    ax.scatter([], [], s=46, color="#333333", label="N=1 measured: 3.20× (SCF), 3.13× (+force/stress)")
    ax.axvline(5, color=GRAY, ls=":", lw=1.0)
    ax.text(5.4, 1.98, "relax 5–10 ionic steps\n(target run on A3, to be measured)", fontsize=7.0, color=GRAY)
    ax.set_xlim(1, 22.6)
    ax.set_ylim(1.0, 5.4)
    ax.set_xlabel("ionic steps N in a single pw.x run (relax / MD)")
    ax.set_ylabel("end-to-end PWSCF WALL speedup  (CPU / 910C)")
    ax.set_title("Cold-start amortization:  T$_{910C}$(N) = 1.47 s + s·N,   s = T(N=1) − 1.47 s",
                 fontsize=8.6, loc="left")
    ax.legend(fontsize=7.0, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.02))

    lines = ["projection    N=1     N=3     N=5    N=10"]
    for tag, cpu_step, npu1 in [("SCF only", 14.57, 4.55), ("+force/st", 14.97, 4.79)]:
        s_ = npu1 - tau
        vals = "".join(f"{cpu_step * n / (tau + s_ * n):>8.2f}x" for n in (1, 3, 5, 10))
        lines.append(f"{tag:<11}{vals}")
    ax.text(0.012, 0.03, "\n".join(lines), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=6.4, color="#3a4552", family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#c9d2dc", alpha=0.95))
    fig.tight_layout()
    save(fig, "fig3_coldstart_amortization")


if __name__ == "__main__":
    fig1_callchain()
    fig2_fusion()
    fig3_coldstart()
    sc = HERE / "plot_scaling.py"
    if sc.exists():
        subprocess.run([sys.executable, str(sc)], check=True)
