import json, re

SRC = "/home/capet/vasp.6.5.1/src"
ELEMS = {8: "O", 17: "Cl", 82: "Pb", 83: "Bi"}
AUTOA = 0.529177249
RYTOEV = 13.605826

def clean_fortran(text):
    text = re.sub(r"!.*", "", text)
    return text.replace("&", "")

def parse_num(tok):
    t = re.sub(r"_[qQ]\b", "", tok.strip())
    t = t.replace("D", "E").replace("d", "e")
    if "/" in t:
        a, b = t.split("/", 1)
        return float(a) / float(b)
    return float(t)

def parse_list(body):
    tokens = [x for x in body.split(",") if x.strip()]
    return [parse_num(x) for x in tokens]

def decode_limit(val):
    z = int(round(val))
    adr = 1
    while z > 100:
        z -= 100
        adr += 1
    return z, adr

sub_raw = open(f"{SRC}/subdftd3.F", encoding="utf-8", errors="ignore").read()
inc_raw = open(f"{SRC}/parsD3.inc", encoding="utf-8", errors="ignore").read()

# 1. 解析 parsD3.inc (c6ab)
inc_clean = clean_fortran(inc_raw)
pars = [None] * 161925
for m in re.finditer(r"pars\s*\(\s*(\d+)\s*:\s*(\d+)\s*\)\s*=\s*\(/(.*?)/\)", inc_clean, re.S | re.I):
    s, e = int(m.group(1)), int(m.group(2))
    vals = parse_list(m.group(3))
    assert len(vals) == e - s + 1, f"pars block {s}:{e} got {len(vals)}"
    pars[s - 1:e] = vals
assert all(v is not None for v in pars), "missing entries in pars"

mxc = {z: 0 for z in ELEMS}
c6_entries = []
for idx in range(0, len(pars), 5):
    c6, iat_f, jat_f, cn1, cn2 = pars[idx:idx + 5]
    zi, iadr = decode_limit(iat_f)
    zj, jadr = decode_limit(jat_f)
    if zi in mxc:
        mxc[zi] = max(mxc[zi], iadr)
    if zj in mxc:
        mxc[zj] = max(mxc[zj], jadr)
    if zi in ELEMS and zj in ELEMS:
        c6_entries.append([zi, zj, iadr, jadr, c6, cn1, cn2])

# 2. 解析 setr0ab 中的 r0ab（4465 项下三角）
sub_clean = clean_fortran(sub_raw)
m_r0sub = re.search(r"subroutine\s+setr0ab\b(.*?)end\s+subroutine\s+setr0ab", sub_clean, re.S | re.I)
assert m_r0sub, "setr0ab not found"
r0_flat = [None] * 4465
for m in re.finditer(r"r0ab\s*\(\s*(\d+)\s*:\s*(\d+)\s*\)\s*=\s*\(/(.*?)/\)", m_r0sub.group(1), re.S | re.I):
    s, e = int(m.group(1)), int(m.group(2))
    vals = parse_list(m.group(3))
    assert len(vals) == e - s + 1, f"r0ab block {s}:{e} got {len(vals)}"
    r0_flat[s - 1:e] = vals
assert all(v is not None for v in r0_flat), "missing entries in r0ab"

r0ab_raw = {}
for zi in ELEMS:
    for zj in ELEMS:
        hi, lo = (zi, zj) if zi >= zj else (zj, zi)
        k = hi * (hi - 1) // 2 + lo - 1
        r0ab_raw[f"{zi}-{zj}"] = r0_flat[k]

# 3. 解析 r2r4 与 rcov（各 94 项）
def grab_elem_array(name):
    m = re.search(rf"\b{name}\s*=\s*\(/(.*?)/\)", sub_clean, re.S | re.I)
    if not m:
        raise ValueError(f"{name} array not found")
    vals = parse_list(m.group(1))
    assert len(vals) == 94, f"{name} expected 94 items, got {len(vals)}"
    return {str(z): vals[z - 1] for z in ELEMS}

out = {
    "elements": {str(k): v for k, v in ELEMS.items()},
    "constants": {"AUTOA": AUTOA, "RYTOEV": RYTOEV, "AUTOEV": 2.0 * RYTOEV},
    "mxc": {str(k): v for k, v in mxc.items()},
    "r2r4_raw": grab_elem_array("r2r4"),
    "rcov_raw": grab_elem_array("rcov"),
    "r0ab_angstrom_raw": r0ab_raw,
    "c6_entries": c6_entries,
}
with open("d3_params_PbBiClO.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"OK -> d3_params_PbBiClO.json | c6_entries={len(c6_entries)} | mxc={mxc}")
print("r2r4_raw:", out["r2r4_raw"])
print("rcov_raw:", out["rcov_raw"])
print("sample r0ab (O-O, Pb-O, Bi-Cl):", r0ab_raw["8-8"], r0ab_raw["82-8"], r0ab_raw["83-17"])
