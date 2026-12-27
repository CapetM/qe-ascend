#!/usr/bin/env python3
"""Regenerate unified diffs (git-apply compatible) from the qe_bridge patch scripts.

The patch scripts (`patch_qe_d3.py`, `fft/patch_qe_vloc_sparse.py`,
`fft/patch_qe_sumband.py`) rewrite QE 7.3.1 sources by exact-anchor replacement.
This tool reproduces the same transformations on pristine QE 7.3.1 files and
emits `git diff` output as numbered `.patch` files, so the changes can also be
reviewed/applied with `git apply` without running Python.

Usage:
    python3 make_patches.py                # auto-download QE 7.3.1 files from GitLab
    python3 make_patches.py --qe-src DIR   # use local copies laid out as:
                                           #   DIR/PW/src/vloc_psi.f90
                                           #   DIR/PW/src/sum_band.f90
                                           #   DIR/dft-d3/core.f90
    python3 make_patches.py --check        # only verify existing .patch files
                                           # against pristine files (needs --qe-src or network)

Outputs (in this directory):
    0001-dft-d3-offload-core.patch
    0002-pw-vloc-psi-5d-aclnnmm.patch
    0003-pw-sum-band-5d-aclnnmm.patch
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent
QE_TAG = "qe-7.3.1"
QE_RAW = f"https://gitlab.com/QEF/q-e/-/raw/{QE_TAG}"

ORIGINALS = ["PW/src/vloc_psi.f90", "PW/src/sum_band.f90", "dft-d3/core.f90"]

# (patch script relative to qe_bridge, target file relative to QE root, output patch name)
STEPS = [
    ("patch_qe_d3.py", "dft-d3/core.f90", "0001-dft-d3-offload-core.patch"),
    ("fft/patch_qe_vloc_sparse.py", "PW/src/vloc_psi.f90", "0002-pw-vloc-psi-5d-aclnnmm.patch"),
    ("fft/patch_qe_sumband.py", "PW/src/sum_band.f90", "0003-pw-sum-band-5d-aclnnmm.patch"),
]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_qe_sources(dst: Path, qe_src: Path | None) -> None:
    for rel in ORIGINALS:
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if qe_src is not None:
            src = qe_src / rel
            if not src.is_file():
                raise SystemExit(f"[ERR] missing local source: {src}")
            data = src.read_bytes()
        else:
            url = f"{QE_RAW}/{rel}"
            print(f"[GET] {url}")
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        data = data.replace(b"\r\n", b"\n")
        out.write_bytes(data)


def git(repo: Path, *args: str, capture: bool = True) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=patchgen",
           "-c", "user.email=patchgen@localhost", "-c", "core.autocrlf=false", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[ERR] {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def run_redirected(script_rel: str, root: Path) -> None:
    """Run a patch script with QE_ROOT / hardcoded paths redirected to `root`."""
    txt = (BRIDGE / script_rel).read_text(encoding="utf-8")
    txt = txt.replace('Path("/mnt/workspace/qe_ascend/q-e")', f'Path(r"{root}")')
    txt = txt.replace('Path("/mnt/workspace/qe_ascend/q-e/', f'Path(r"{root}/')
    with tempfile.NamedTemporaryFile("w", suffix="_" + Path(script_rel).name,
                                     delete=False, encoding="utf-8") as f:
        f.write(txt)
        tmp_script = Path(f.name)
    try:
        r = subprocess.run([sys.executable, str(tmp_script)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"[ERR] {script_rel} failed:\n{r.stdout}\n{r.stderr}")
        print(f"[OK ] ran {script_rel}: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}")
    finally:
        tmp_script.unlink(missing_ok=True)


def hash_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lf_normalize(p: Path) -> None:
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))


def make_patches(qe_src: Path | None) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="qecann_patch_"))
    try:
        repo = tmp / "q-e"
        repo.mkdir()
        fetch_qe_sources(repo, qe_src)
        # dummy make.inc so the scripts' LD_LIBS step runs; never committed / never patched out
        (repo / "make.inc").write_text("LD_LIBS = -lopenblas\n", encoding="utf-8")
        git(repo, "init", "-q")
        git(repo, "add", *ORIGINALS)
        git(repo, "commit", "-q", "-m", "pristine QE 7.3.1 anchors")
        hashes = {rel: sha256(repo / rel) for rel in ORIGINALS}

        for script_rel, target_rel, out_name in STEPS:
            run_redirected(script_rel, repo)
            lf_normalize(repo / target_rel)
            patch = git(repo, "diff", "--", target_rel)
            if not patch.strip():
                raise SystemExit(f"[ERR] empty diff for {script_rel} -> {target_rel}")
            (HERE / out_name).write_text(patch, encoding="utf-8", newline="\n")
            print(f"[WROTE] {out_name}  ({len(patch.splitlines())} lines)")
            git(repo, "add", target_rel)
            git(repo, "commit", "-q", "-m", f"apply {out_name}")

        print("\nPristine QE 7.3.1 source sha256 (for provenance):")
        for rel in ORIGINALS:
            print(f"  {rel}: {hashes[rel]}")
        final_hashes = {rel: sha256(repo / rel) for rel in ORIGINALS}
        print("Patched source sha256:")
        for rel in ORIGINALS:
            print(f"  {rel}: {final_hashes[rel]}")

        return check_patches(qe_src, expected=final_hashes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_patches(qe_src: Path | None, expected: dict[str, str] | None = None) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="qecann_check_"))
    try:
        repo = tmp / "q-e"
        repo.mkdir()
        fetch_qe_sources(repo, qe_src)
        git(repo, "init", "-q")
        git(repo, "add", *ORIGINALS)
        git(repo, "commit", "-q", "-m", "pristine")
        ok = True
        for _, _, out_name in STEPS:
            p = HERE / out_name
            if b"\r" in p.read_bytes():
                print(f"[FAIL] {out_name} contains CR bytes (must be LF-only)")
                ok = False
            cmd = ["git", "-C", str(repo), "-c", "core.autocrlf=false",
                   "apply", "--check", str(p)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[FAIL] git apply --check {out_name}\n{r.stderr}")
                ok = False
                continue
            subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false",
                            "apply", str(p)], check=True, capture_output=True)
            print(f"[PASS] git apply --check {out_name}")
        if expected:
            for rel in ORIGINALS:
                got = hash_file(repo / rel)
                if got != expected[rel]:
                    print(f"[FAIL] post-apply content differs for {rel}: {got} != {expected[rel]}")
                    ok = False
        print("\nAll patches verified." if ok else "\nVerification FAILED.")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qe-src", type=Path, default=None, help="local QE 7.3.1 tree root")
    ap.add_argument("--check", action="store_true", help="only verify existing .patch files")
    args = ap.parse_args()
    return check_patches(args.qe_src) if args.check else make_patches(args.qe_src)


if __name__ == "__main__":
    raise SystemExit(main())
