#!/usr/bin/env python3
"""Parameterized VASP 6.5.1 DFT-D3 parameter extractor.

Reads parsD3.inc and subdftd3.F (without modifying extract_d3.py) and writes:
  - <out-prefix>.json
  - <out-prefix>.txt  (exact format expected by load_params_txt in add_test.asc)

Usage:
    # Windows (auto-detects Y:\\vasp.6.5.1\\src):
    python extract_d3_any.py

    # Explicit source and custom elements:
    python extract_d3_any.py --src /home/capet/vasp.6.5.1/src --elems H,C,N,O,S,Cl,Ti,Ru,Pd,In,Au,Pb,Bi --out-prefix d3_params_all13
"""

import argparse
import json
import os
import re
from pathlib import Path

SYM_TO_Z = {
    "H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "Cl": 17,
    "Ti": 22, "Ru": 44, "Pd": 46, "In": 49, "Au": 79, "Pb": 82, "Bi": 83,
}
DEFAULT_ELEMS = "H,C,N,O,S,Cl,Ti,Ru,Pd,In,Au,Pb,Bi"
AUTOA = 0.529177249
RYTOEV = 13.605826


def clean_fortran(text: str) -> str:
    text = re.sub(r"!.*", "", text)
    return text.replace("&", "")


def parse_num(tok: str) -> float:
    t = re.sub(r"_[qQ]\b", "", tok.strip())
    t = t.replace("D", "E").replace("d", "e")
    if "/" in t:
        a, b = t.split("/", 1)
        return float(a) / float(b)
    return float(t)


def parse_list(body: str) -> list[float]:
    return [parse_num(x) for x in body.split(",") if x.strip()]


def decode_limit(val: float) -> tuple[int, int]:
    z = int(round(val))
    adr = 1
    while z > 100:
        z -= 100
        adr += 1
    return z, adr


def detect_src(user_src: str) -> Path:
    if user_src:
        p = Path(user_src)
        if p.exists():
            return p
        raise FileNotFoundError(f"VASP src dir not found: {p}")
    for cand in (r"Y:\vasp.6.5.1\src", "/home/capet/vasp.6.5.1/src"):
        p = Path(cand)
        if (p / "parsD3.inc").exists() and (p / "subdftd3.F").exists():
            return p
    raise FileNotFoundError("Could not auto-detect VASP src dir; pass --src explicitly.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="Path to VASP src dir containing parsD3.inc and subdftd3.F")
    ap.add_argument("--elems", default=DEFAULT_ELEMS, help="Comma-separated element symbols")
    ap.add_argument("--out-prefix", default="d3_params_all13", help="Output filename prefix (.json and .txt)")
    args = ap.parse_args()

    src = detect_src(args.src)
    syms = [s.strip() for s in args.elems.split(",") if s.strip()]
    unknown = [s for s in syms if s not in SYM_TO_Z]
    if unknown:
        raise ValueError(f"Unknown symbols not in SYM_TO_Z table: {unknown}")

    elems = {SYM_TO_Z[s]: s for s in syms}
    zs_sorted = sorted(elems.keys())

    sub_raw = (src / "subdftd3.F").read_text(encoding="utf-8", errors="ignore")
    inc_raw = (src / "parsD3.inc").read_text(encoding="utf-8", errors="ignore")

    # 1. parsD3.inc (c6ab)
    inc_clean = clean_fortran(inc_raw)
    pars: list[float | None] = [None] * 161925
    for m in re.finditer(r"pars\s*\(\s*(\d+)\s*:\s*(\d+)\s*\)\s*=\s*\(/(.*?)/\)", inc_clean, re.S | re.I):
        s, e = int(m.group(1)), int(m.group(2))
        vals = parse_list(m.group(3))
        assert len(vals) == e - s + 1, f"pars block {s}:{e} got {len(vals)}"
        pars[s - 1:e] = vals
    assert all(v is not None for v in pars), "missing entries in pars"

    mxc = {z: 0 for z in zs_sorted}
    c6_entries = []
    for idx in range(0, len(pars), 5):
        c6, iat_f, jat_f, cn1, cn2 = pars[idx:idx + 5]
        zi, iadr = decode_limit(iat_f)
        zj, jadr = decode_limit(jat_f)
        if zi in mxc:
            mxc[zi] = max(mxc[zi], iadr)
        if zj in mxc:
            mxc[zj] = max(mxc[zj], jadr)
        if zi in elems and zj in elems:
            c6_entries.append([zi, zj, iadr, jadr, c6, cn1, cn2])

    max_mxc = max(mxc.values())
    assert max_mxc <= 5, f"max(mxc)={max_mxc} exceeds add_test.asc c6Idx stride 5!"

    # 2. r0ab from setr0ab
    sub_clean = clean_fortran(sub_raw)
    m_r0sub = re.search(r"subroutine\s+setr0ab\b(.*?)end\s+subroutine\s+setr0ab", sub_clean, re.S | re.I)
    assert m_r0sub, "setr0ab not found"
    r0_flat: list[float | None] = [None] * 4465
    for m in re.finditer(r"r0ab\s*\(\s*(\d+)\s*:\s*(\d+)\s*\)\s*=\s*\(/(.*?)/\)", m_r0sub.group(1), re.S | re.I):
        s, e = int(m.group(1)), int(m.group(2))
        vals = parse_list(m.group(3))
        assert len(vals) == e - s + 1, f"r0ab block {s}:{e} got {len(vals)}"
        r0_flat[s - 1:e] = vals
    assert all(v is not None for v in r0_flat), "missing entries in r0ab"

    r0ab_raw = {}
    for zi in zs_sorted:
        for zj in zs_sorted:
            hi, lo = (zi, zj) if zi >= zj else (zj, zi)
            k = hi * (hi - 1) // 2 + lo - 1
            r0ab_raw[f"{zi}-{zj}"] = r0_flat[k]

    # 3. r2r4 & rcov (94 entries each)
    def grab_elem_array(name: str) -> dict[str, float]:
        m = re.search(rf"\b{name}\s*=\s*\(/(.*?)/\)", sub_clean, re.S | re.I)
        if not m:
            raise ValueError(f"{name} array not found")
        vals = parse_list(m.group(1))
        assert len(vals) == 94, f"{name} expected 94 items, got {len(vals)}"
        return {str(z): vals[z - 1] for z in zs_sorted}

    r2r4_raw = grab_elem_array("r2r4")
    rcov_raw = grab_elem_array("rcov")

    out_json = Path(f"{args.out_prefix}.json")
    out_txt = Path(f"{args.out_prefix}.txt")

    payload = {
        "elements": {str(z): elems[z] for z in zs_sorted},
        "constants": {"AUTOA": AUTOA, "RYTOEV": RYTOEV, "AUTOEV": 2.0 * RYTOEV},
        "mxc": {str(z): mxc[z] for z in zs_sorted},
        "r2r4_raw": r2r4_raw,
        "rcov_raw": rcov_raw,
        "r0ab_angstrom_raw": r0ab_raw,
        "c6_entries": c6_entries,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Exact text format matching load_params_txt in add_test.asc
    lines = [f"{AUTOA} {RYTOEV} {2.0 * RYTOEV} {len(zs_sorted)}"]
    for z in zs_sorted:
        lines.append(f"{z} {elems[z]} {mxc[z]} {r2r4_raw[str(z)]} {rcov_raw[str(z)]}")
    for zi in zs_sorted:
        lines.append(" ".join(str(r0ab_raw[f"{zi}-{zj}"]) for zj in zs_sorted))
    lines.append(str(len(c6_entries)))
    for e in c6_entries:
        lines.append(" ".join(str(x) for x in e))
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tot_mxc = sum(mxc.values())
    expected_c6 = tot_mxc * (tot_mxc + 1) // 2
    print(f"OK -> {out_json}, {out_txt}")
    print(f"  nElem={len(zs_sorted)} | sum(mxc)={tot_mxc} | max(mxc)={max_mxc} (<=5 OK)")
    print(f"  c6_entries={len(c6_entries)} (expected sym={expected_c6}) | txt_lines={len(lines)}")
    print(f"  mxc={mxc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
