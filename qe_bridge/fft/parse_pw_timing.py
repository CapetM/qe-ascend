#!/usr/bin/env python3
"""Parse pw.x timing summary from a QE stdout log (CPU baseline or NPU-offloaded run).

Usage:
    python3 parse_pw_timing.py cpu_super16.log
    python3 parse_pw_timing.py --json cpu_super16.log
    python3 parse_pw_timing.py --compare cpu_super16.log npu_super16.log

Outputs per-timer ({name: (cpu_s, wall_s, calls)}) and `! total energy`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TIMER_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*:\s*([0-9.]+)\s*s CPU\s+([0-9.]+)\s*s WALL"
    r"(?:\s*\(\s*(\d+)\s*calls\s*\))?",
    re.MULTILINE,
)
PWSCF_RE = re.compile(r"^\s*PWSCF\s*:\s*([0-9.]+)\s*s CPU\s+([0-9.]+)\s*s WALL\s*$", re.MULTILINE)
ETOT_RE = re.compile(r"^\s*!\s+total energy\s*=\s*(-?[0-9.]+)\s*Ry", re.MULTILINE)
JOB_RE = re.compile(r"JOB DONE")


def parse(path: Path) -> dict:
    text = path.read_text(errors="replace")
    timers: dict[str, dict] = {}
    for m in TIMER_RE.finditer(text):
        name, cpu, wall, calls = m.group(1), float(m.group(2)), float(m.group(3)), m.group(4)
        if name == "PWSCF":
            continue
        # keep the LAST occurrence (QE may print partial summaries)
        timers[name] = {"cpu_s": cpu, "wall_s": wall, "calls": int(calls) if calls else None}
    pw = PWSCF_RE.findall(text)
    if pw:
        timers["PWSCF"] = {"cpu_s": float(pw[-1][0]), "wall_s": float(pw[-1][1]), "calls": 1}
    etot = ETOT_RE.findall(text)
    return {
        "file": str(path),
        "job_done": bool(JOB_RE.search(text)),
        "total_energy_Ry": float(etot[-1]) if etot else None,
        "timers": timers,
    }


def fmt_timer(t: dict) -> str:
    c = t["cpu_s"]
    w = t["wall_s"]
    calls = f" ({t['calls']} calls)" if t["calls"] is not None else ""
    return f"{c:8.2f}s CPU  {w:8.2f}s WALL{calls}"


def print_table(res: dict) -> None:
    print(f"== {res['file']}")
    print(f"   JOB DONE      : {res['job_done']}")
    print(f"   total energy  : {res['total_energy_Ry']} Ry")
    keys = ["PWSCF", "electrons", "vloc_psi", "sum_band", "fftw", "h_psi", "c_bands", "calbec"]
    seen = set()
    print(f"   {'timer':<12} {'CPU':>10} {'WALL':>10} {'calls':>8}")
    for k in keys:
        if k in res["timers"]:
            t = res["timers"][k]
            seen.add(k)
            calls = "" if t["calls"] is None else str(t["calls"])
            print(f"   {k:<12} {t['cpu_s']:9.2f}s {t['wall_s']:9.2f}s {calls:>8}")
    for k in sorted(res["timers"]):
        if k in seen:
            continue
        t = res["timers"][k]
        calls = "" if t["calls"] is None else str(t["calls"])
        print(f"   {k:<12} {t['cpu_s']:9.2f}s {t['wall_s']:9.2f}s {calls:>8}")


def print_compare(cpu: dict, npu: dict) -> None:
    print("== compare (CPU baseline vs Ascend 910C run)")
    print(f"{'timer':<14} {'CPU cpu/wall (s)':>22} {'910C cpu/wall (s)':>22} {'x CPU':>8} {'x WALL':>8}")
    for k in ["PWSCF", "electrons", "vloc_psi", "sum_band", "fftw"]:
        a, b = cpu["timers"].get(k), npu["timers"].get(k)
        if not a or not b:
            print(f"{k:<14} {'(missing in one log)':>44}")
            continue
        x_c = a["cpu_s"] / b["cpu_s"] if b["cpu_s"] else float("inf")
        x_w = a["wall_s"] / b["wall_s"] if b["wall_s"] else float("inf")
        print(
            f"{k:<14} {a['cpu_s']:9.2f}/{a['wall_s']:9.2f}s "
            f"{b['cpu_s']:9.2f}/{b['wall_s']:9.2f}s {x_c:7.2f}x {x_w:7.2f}x"
        )
    ca, nb = cpu["timers"].get("vloc_psi"), npu["timers"].get("vloc_psi")
    if ca and nb and ca.get("calls") and nb.get("calls"):
        sa = ca["wall_s"] / ca["calls"] * 1e3
        sb = nb["wall_s"] / nb["calls"] * 1e3
        print(
            f"{'vloc/call':<14} {sa:9.1f} ms/call      {sb:9.1f} ms/call      "
            f"{ca['cpu_s']/ca['calls']/(nb['cpu_s']/nb['calls']):7.2f}x {sa/sb:7.2f}x"
        )
    ea, eb = cpu["total_energy_Ry"], npu["total_energy_Ry"]
    if ea is not None and eb is not None:
        print(f"total energy: CPU {ea:.8f} Ry | 910C {eb:.8f} Ry | dE {eb - ea:+.2e} Ry")


def main() -> int:
    args = [a for a in sys.argv[1:]]
    as_json = "--json" in args
    args = [a for a in args if a != "--json"]
    compare = "--compare" in args
    args = [a for a in args if a != "--compare"]
    if not args:
        print(__doc__)
        return 2
    paths = [Path(a) for a in args]
    for p in paths:
        if not p.exists():
            print(f"[ERR] not found: {p}", file=sys.stderr)
            return 1
    results = [parse(p) for p in paths]
    if as_json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False))
        return 0
    if compare:
        if len(results) != 2:
            print("[ERR] --compare needs exactly two logs: CPU first, 910C second", file=sys.stderr)
            return 2
        for r in results:
            print_table(r)
            print()
        print_compare(results[0], results[1])
    else:
        for r in results:
            print_table(r)
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
