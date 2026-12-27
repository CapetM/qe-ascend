#!/usr/bin/env python3
"""Reserved size-scaling figure (fig4): WALL speedup vs system size / FFT grid.

Placeholder until the 32/64-atom and 40-vCPU runs are in. Append rows to
scaling_data.csv (columns: system,natoms,nbnd,nk,grid_points,metric,
cpu_cores,wall_cpu_s,wall_910c_s,speedup,note); if `speedup` is blank it is
computed as wall_cpu_s / wall_910c_s. Rows with blank wall times are skipped.

    python docs/figs/plot_scaling.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
CSV = HERE / "scaling_data.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#5b6570", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#dde3ea", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.bbox": "tight", "svg.fonttype": "none",
})
STYLE = {("PWSCF", "16"): ("#2e9e6b", "o"), ("electrons", "16"): ("#2f6fb3", "s"),
         ("PWSCF", "40"): ("#d9822b", "^"), ("electrons", "40"): ("#8e44ad", "D")}


def load_rows() -> list[dict]:
    rows = []
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("wall_cpu_s", "").strip() or not r.get("wall_910c_s", "").strip():
                continue  # placeholder row: measurement still pending
            cpu, npu = float(r["wall_cpu_s"]), float(r["wall_910c_s"])
            sp = float(r["speedup"]) if r.get("speedup", "").strip() else cpu / npu
            rows.append({"system": r["system"], "natoms": float(r["natoms"]),
                         "grid": float(r["grid_points"]), "metric": r["metric"],
                         "cpu_cores": r.get("cpu_cores", "").strip(), "speedup": sp})
    return rows


def main() -> int:
    rows = load_rows()
    if not rows:
        raise SystemExit(f"no measured rows in {CSV}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    top = max(r["speedup"] for r in rows)
    specs = [(ax1, "natoms", "(a) scaling with system size", "atoms per cell", lambda v: f"{int(v)}"),
             (ax2, "grid", "(b) scaling with FFT grid", "FFT grid points", lambda v: f"{int(v):,}")]
    for ax, xkey, title, xlabel, lab in specs:
        xs = sorted({r[xkey] for r in rows})
        for r in rows:
            col, mk = STYLE.get((r["metric"], r["cpu_cores"]), ("#555555", "o"))
            ax.scatter([r[xkey]], [r["speedup"]], s=62, color=col, marker=mk, zorder=4,
                       edgecolor="white", linewidth=0.9)
            ax.annotate(f"{r['system']}\n{r['metric']}, {r['cpu_cores']} CPU cores: {r['speedup']:.2f}×",
                        xy=(r[xkey], r["speedup"]), xytext=(0, 13), textcoords="offset points",
                        ha="center", fontsize=6.9, color="#1d2733")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: lab(v)))
        ax.set_xlim(xs[0] * 0.5, xs[-1] * 2.0)
        ax.set_ylim(0.6, max(5.0, top * 1.30))
        ax.set_xlabel(xlabel + "  (measured points)")
        ax.set_ylabel("WALL speedup  (CPU / 910C)")
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(title, fontsize=8.8, loc="left")

    if max(r["natoms"] for r in rows) < 32:
        fig.text(0.5, -0.02,
                 "placeholder: only the 4- and 16-atom points are measured — append 32/64-atom rows "
                 "and the -np 4 × OMP=10 (40 vCPU) CPU baseline to scaling_data.csv",
                 ha="center", va="top", fontsize=6.6, color="#8c96a3")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(HERE / "fig4_size_scaling.png", dpi=220, facecolor="white")
    fig.savefig(HERE / "fig4_size_scaling.svg", facecolor="white")
    plt.close(fig)
    print(f"[fig] fig4_size_scaling.png / .svg  ({len(rows)} measured points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
