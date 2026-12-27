#!/usr/bin/env python3
"""Batch regression & benchmark runner for VASP DFT-D3 (IVDW=11) datasets on Ascend NPU.

Usage (inside CANNLab /mnt/workspace/add_test):
    # Immediately test the 2 datasets covered by the existing 4-element d3_params.txt:
    python3 run_vasp_suite.py --datasets ./datasets --params d3_params.txt --only 01,03

    # Once d3_params_all13.txt is ready, run all 8 datasets (gated at |dEdisp| <= 5e-6 eV):
    python3 run_vasp_suite.py --datasets ./datasets --params d3_params_all13.txt \
        --block-dim 40 --tile-len 1024 --tol 5e-6

Exit code: 0 only if every executed case has status OK (|Edisp_NPU - Edisp_VASP| <= tol
and cn/disp pad_max == 0.00e+00); otherwise 1 (so it can be used as a CI/regression gate).
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

BASE_ELEMS = {"O", "Cl", "Pb", "Bi"}

FIELDNAMES = [
    "case", "struct", "nions", "dim", "cn_pairs", "disp_pairs",
    "edisp_npu", "edisp_vasp", "diff_eV", "host_disp_pack_ms",
    "cn_event_ms", "disp_event_ms", "disp_rate_Mpairs_s", "total_excl_ms", "status",
]

PATTERNS = {
    "cn_pairs": re.compile(r"CN pairs:\s*real=(\d+)\s+pad=(\d+)\s+tiles=(\d+)\s+active_blk=(\d+)\s+pad_max=([0-9.eE+-]+)"),
    "disp_pairs": re.compile(r"Disp pairs:\s*real=(\d+)\s+pad=(\d+)\s+tiles=(\d+)\s+active_blk=(\d+)\s+pad_max=([0-9.eE+-]+)"),
    "energy": re.compile(r"E6\(eV\)=([0-9.eE+-]+)\s+E8\(eV\)=([0-9.eE+-]+)\s+Edisp\(eV\)=([0-9.eE+-]+)"),
    "force": re.compile(r"max\|F_direct\|=([0-9.eE+-]+)\s+max\|F_CN\|=([0-9.eE+-]+)\s+max\|F_total\|=([0-9.eE+-]+)"),
    "drift": re.compile(r"net_drift=\(([^)]+)\)"),
    "host_cn_pack": re.compile(r"Host build\+pack CN\s*:\s*([0-9.eE+-]+)"),
    "host_disp_pack": re.compile(r"Host build\+pack Disp(?:\(reused\))?\s*:\s*([0-9.eE+-]+)"),
    "cn_event": re.compile(r"CN\s+Kernel \(aclrtEvent\)\s*:\s*([0-9.eE+-]+)\s*ms\s*\(wall=([0-9.eE+-]+)\s*ms\)"),
    "disp_event": re.compile(r"Disp\s+Kernel \(aclrtEvent\)\s*:\s*([0-9.eE+-]+)\s*ms\s*\(wall=([0-9.eE+-]+)\s*ms\)"),
    "disp_h2d": re.compile(r"Disp H2D\s*\(\s*([0-9.eE+-]+)\s*MB\)\s*:\s*([0-9.eE+-]+)"),
    "disp_d2h": re.compile(r"Disp D2H\s*\(\s*([0-9.eE+-]+)\s*MB\)\s*:\s*([0-9.eE+-]+)"),
    "total_excl": re.compile(r"Total \(excl\. ACL init/free\)\s*:\s*([0-9.eE+-]+)"),
    "disp_rate": re.compile(r"Disp Kernel rate \(event\)\s*:\s*([0-9.eE+-]+)\s*Mpairs/s"),
}


def load_params_elements(params_path: Path) -> set[str]:
    with params_path.open("r", encoding="utf-8") as f:
        header = f.readline().split()
        n_elem = int(header[3])
        elems = set()
        for _ in range(n_elem):
            parts = f.readline().split()
            elems.add(parts[1])
        return elems


def parse_stdout(text: str) -> dict:
    out = {}
    for key, pat in PATTERNS.items():
        m = pat.search(text)
        if not m:
            continue
        if key == "cn_pairs":
            out["cn_real"], out["cn_pad"], out["cn_tiles"], out["cn_blk"], out["cn_pad_max"] = m.groups()
        elif key == "disp_pairs":
            out["disp_real"], out["disp_pad"], out["disp_tiles"], out["disp_blk"], out["disp_pad_max"] = m.groups()
        elif key == "energy":
            out["e6"], out["e8"], out["edisp"] = map(float, m.groups())
        elif key == "force":
            out["f_dir"], out["f_cn"], out["f_tot"] = map(float, m.groups())
        elif key == "drift":
            out["net_drift"] = m.group(1)
        elif key in ("cn_event", "disp_event"):
            prefix = "cn" if key == "cn_event" else "disp"
            out[f"{prefix}_event_ms"] = float(m.group(1))
            out[f"{prefix}_wall_ms"] = float(m.group(2))
        elif key == "disp_h2d":
            out["disp_h2d_mb"] = float(m.group(1))
            out["disp_h2d_ms"] = float(m.group(2))
        elif key == "disp_d2h":
            out["disp_d2h_mb"] = float(m.group(1))
            out["disp_d2h_ms"] = float(m.group(2))
        else:
            out[key] = float(m.group(1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./build_910c/add_test", help="Path to add_test executable")
    ap.add_argument("--datasets", default="./datasets", help="Path to datasets directory containing manifest.csv")
    ap.add_argument("--params", default="d3_params.txt", help="Path to d3_params.txt")
    ap.add_argument("--block-dim", type=int, default=40)
    ap.add_argument("--tile-len", type=int, default=1024)
    ap.add_argument("--only", default="", help="Comma-separated prefixes to run, e.g. 01,03")
    ap.add_argument("--structures", default="POSCAR,CONTCAR", help="Comma-separated structures per case")
    ap.add_argument("--out-dir", default="./suite_out", help="Output directory for force files and summary")
    ap.add_argument("--tol", type=float, default=5e-6,
                    help="max |Edisp_NPU - Edisp_VASP| in eV for status OK (default 5e-6; "
                         "the old loose gate was 1e-4)")
    args = ap.parse_args()
    if args.tol <= 0:
        ap.error("--tol must be > 0")

    datasets_dir = Path(args.datasets)
    manifest_path = datasets_dir / "manifest.csv"
    params_path = Path(args.params)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    avail_elems = load_params_elements(params_path)
    only_prefixes = [x.strip() for x in args.only.split(",") if x.strip()]
    structures = [x.strip() for x in args.structures.split(",") if x.strip()]

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("selected_dir", "").strip()]

    rows.sort(key=lambda r: r["selected_dir"])
    results = []

    for r in rows:
        sdir = r["selected_dir"].strip()
        if only_prefixes and not any(sdir.startswith(p) for p in only_prefixes):
            continue

        case_elems = {e.strip() for e in r["elements"].split(",") if e.strip()}
        missing = sorted(case_elems - avail_elems)
        if missing:
            print(f"[SKIP] {sdir}: missing elements in {params_path.name}: {','.join(missing)}")
            continue

        rcut = r["vdw_radius_A"].strip() or "50.2022"
        rcn = r["vdw_cnradius_A"].strip() or "21.1671"
        nions = int(r["nions"])

        for struct in structures:
            pos_path = datasets_dir / sdir / struct
            if not pos_path.exists():
                continue

            ref_key = "edisp_first_eV" if struct == "POSCAR" else "edisp_last_eV"
            ref_val = float(r[ref_key]) if r.get(ref_key, "").strip() else None
            out_f = out_dir / f"{sdir}_{struct}.forces.txt"

            cmd = [
                args.bin,
                str(pos_path),
                "pipe",
                str(params_path),
                rcut,
                rcn,
                str(out_f),
                str(args.block_dim),
                str(args.tile_len),
            ]
            print(f"[RUN]  {sdir}/{struct} ({nions} atoms) ...", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[FAIL] {sdir}/{struct}: rc={proc.returncode}\n{proc.stderr.strip()}")
                results.append({"case": sdir, "struct": struct, "nions": nions, "status": f"FAIL({proc.returncode})"})
                continue

            parsed = parse_stdout(proc.stdout)
            edisp = parsed.get("edisp")
            diff_e = (edisp - ref_val) if (edisp is not None and ref_val is not None) else None
            ok_pad = (parsed.get("cn_pad_max") == "0.00e+00" and parsed.get("disp_pad_max") == "0.00e+00")
            # allow fp rounding at the boundary (e.g. 5.0000000000001e-6 vs 5e-6)
            pass_tol = diff_e is not None and abs(diff_e) <= args.tol + 1e-12
            status = "OK" if (pass_tol and ok_pad) else "CHECK"

            rec = {
                "case": sdir,
                "struct": struct,
                "nions": nions,
                "dim": r["dimension"],
                "cn_pairs": parsed.get("cn_real", ""),
                "disp_pairs": parsed.get("disp_real", ""),
                "edisp_npu": f"{edisp:.6f}" if edisp is not None else "",
                "edisp_vasp": f"{ref_val:.5f}" if ref_val is not None else "",
                "diff_eV": f"{diff_e:+.2e}" if diff_e is not None else "",
                "host_disp_pack_ms": parsed.get("host_disp_pack", ""),
                "cn_event_ms": parsed.get("cn_event_ms", ""),
                "disp_event_ms": parsed.get("disp_event_ms", ""),
                "disp_rate_Mpairs_s": parsed.get("disp_rate", ""),
                "total_excl_ms": parsed.get("total_excl", ""),
                "status": status,
            }
            results.append(rec)
            print(
                f"       -> {status} | disp_pairs={rec['disp_pairs']} | "
                f"Edisp={rec['edisp_npu']} (ref {rec['edisp_vasp']}, diff={rec['diff_eV']}) | "
                f"Disp={rec['disp_event_ms']} ms ({rec['disp_rate_Mpairs_s']} Mpairs/s) | "
                f"HostPack={rec['host_disp_pack_ms']} ms | Total={rec['total_excl_ms']} ms"
            )

    if not results:
        print("No cases were executed.")
        return 1

    csv_out = out_dir / "suite_results.csv"
    md_out = out_dir / "suite_results.md"
    fieldnames = FIELDNAMES
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(results)

    lines = [
        f"# Ascend NPU DFT-D3 Regression Results (`b{args.block_dim}t{args.tile_len}`, tol={args.tol:g} eV)",
        "",
        "| Case | Struct | NIONS | Disp Pairs | Edisp (NPU) | Edisp (OUTCAR) | Diff (eV) | Host Pack (ms) | Disp event (ms) | Disp Mpairs/s | Total (ms) | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rec in results:
        lines.append(
            f"| `{rec['case']}` | {rec['struct']} | {rec['nions']} | {rec.get('disp_pairs','')} | "
            f"{rec.get('edisp_npu','')} | {rec.get('edisp_vasp','')} | {rec.get('diff_eV','')} | "
            f"{rec.get('host_disp_pack_ms','')} | {rec.get('disp_event_ms','')} | "
            f"{rec.get('disp_rate_Mpairs_s','')} | {rec.get('total_excl_ms','')} | {rec['status']} |"
        )
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    n_total = len(results)
    n_ok = sum(1 for r in results if r.get("status") == "OK")
    n_bad = [r for r in results if r.get("status") != "OK"]
    print(f"\nSaved: {csv_out} and {md_out}")
    print(f"PASS {n_ok}/{n_total} cases (tol={args.tol:g} eV, pad_max==0.00e+00 required)")
    for r in n_bad:
        extra = f" diff={r.get('diff_eV','')} eV" if r.get("diff_eV") else ""
        print(f"  [NON-OK] {r.get('case')}/{r.get('struct')}: {r.get('status')}{extra}")
    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
