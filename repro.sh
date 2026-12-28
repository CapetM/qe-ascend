#!/usr/bin/env bash
# qe-ascend automated build, verification, and accuracy gate harness.
# Usage:
#   ./repro.sh build          # Build libqecann_vloc.so + libqecann_scatter.so and patch/build pw.x
#   ./repro.sh smoke          # Fast D3=45 DataCopyPad parity + AscendC scatter activation gate
#   ./repro.sh full           # Full 128-atom + Au32 USPP + Rh(111)+N catalysis slab gate
#
# Environment overrides:
#   QE_ROOT=/mnt/workspace/qe_ascend/q-e
#   NP_NPU=4  OMP_NPU=4  OB_NPU=8
#   NP_CPU=32

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FFT_DIR="${REPO_DIR}/qe_bridge/fft"
BENCH_DIR="${REPO_DIR}/qe_bridge/benches"
QE_ROOT="${QE_ROOT:-/mnt/workspace/qe_ascend/q-e}"
RUN_DIR="${QE_ROOT}/test-suite/pw_vdw"
LOG_DIR="${LOG_DIR:-${REPO_DIR}/.repro_logs}"

NP_NPU="${NP_NPU:-4}"
NK_NPU="${NK_NPU:-${NP_NPU}}"
OMP_NPU="${OMP_NPU:-4}"
OB_NPU="${OB_NPU:-8}"
NP_CPU="${NP_CPU:-32}"
NK_CPU="${NK_CPU:-4}"

mkdir -p "${LOG_DIR}"

cmd_build() {
    echo "=== [1/3] Building libqecann_vloc.so + libqecann_scatter.so ==="
    cmake -S "${FFT_DIR}" -B "${FFT_DIR}/build"
    cmake --build "${FFT_DIR}/build" -j

    if [[ ! -d "${QE_ROOT}" ]]; then
        echo "[WARN] QE_ROOT=${QE_ROOT} not found; skipping QE patching & build."
        return 0
    fi

    echo "=== [2/3] Patching Quantum ESPRESSO 7.3.1 at ${QE_ROOT} ==="
    python3 "${FFT_DIR}/patch_qe_vloc_sparse.py" "${QE_ROOT}"
    python3 "${FFT_DIR}/patch_qe_sumband.py" "${QE_ROOT}"
    python3 "${FFT_DIR}/patch_qe_zgemm.py" "${QE_ROOT}"

    echo "=== [3/3] Building pw.x ==="
    make -C "${QE_ROOT}" pw -j"$(nproc)"
    echo "[OK] Build complete: ${QE_ROOT}/bin/pw.x"
}

run_npu() {
    local infile="$1"
    local outfile="$2"
    local extra_env="${3:-}"
    cp -f "${BENCH_DIR}/${infile}" "${RUN_DIR}/${infile}"
    (
        cd "${RUN_DIR}"
        env ${extra_env} OMP_NUM_THREADS="${OMP_NPU}" OPENBLAS_NUM_THREADS="${OB_NPU}" \
            mpirun --bind-to none -np "${NP_NPU}" "${QE_ROOT}/bin/pw.x" -nk "${NK_NPU}" -in "${infile}" \
            > "${outfile}" 2>&1
    )
}

run_cpu() {
    local infile="$1"
    local outfile="$2"
    cp -f "${BENCH_DIR}/${infile}" "${RUN_DIR}/${infile}"
    (
        cd "${RUN_DIR}"
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            mpirun -np "${NP_CPU}" "${QE_ROOT}/bin/pw_cpu.x" -nk "${NK_CPU}" -in "${infile}" \
            > "${outfile}" 2>&1
    )
}

verify_outputs() {
    python3 - "$@" << 'PYEOF'
import re, sys

mode = sys.argv[1]

def parse(path):
    txt = open(path).read()
    e_all = [float(x) for x in re.findall(r'!\s+total energy\s+=\s+([-\d.]+)\s+Ry', txt)]
    pw = re.search(r'PWSCF\s*:\s*([\dhms. ]+?)\s+CPU\s+([\dhms. ]+?)\s+WALL', txt)
    fftw_line = re.search(r'^\s*fftw\s*:.*$', txt, flags=re.MULTILINE)
    fftw = re.search(r'fftw\s*:\s*[\dhms. ]+?\s+CPU\s+[\dhms. ]+?\s+WALL\s*\(\s*(\d+)\s+calls\)', txt)
    # QE omits the `fftw :` line when calls==0; if the line IS present but unparseable, return None to fail loudly
    fftw_calls = int(fftw.group(1)) if fftw else (None if fftw_line else 0)
    scat = [int(x) for x in re.findall(r'asc_scat_calls=(\d+)', txt)]
    forces = [list(map(float, m)) for m in re.findall(r'atom\s+\d+\s+type\s+\d+\s+force\s*=\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)', txt)]
    return {
        "done": pw is not None,
        "e_last": e_all[-1] if e_all else None,
        "e_count": len(e_all),
        "wall": pw.group(2).strip() if pw else None,
        "fftw": fftw_calls,
        "scat_total": sum(scat),
        "forces": forces,
    }

if mode == "smoke":
    c1, c3 = parse(sys.argv[2]), parse(sys.argv[3])
    assert c1["done"] and c3["done"], "PWSCF did not complete cleanly"
    assert c1["e_last"] is not None and c3["e_last"] is not None, "Missing total energy"
    print(f"[SMOKE] COMPACT=1: E={c1['e_last']:.8f} Ry, WALL={c1['wall']}, fftw={c1['fftw']}, asc_scat_calls={c1['scat_total']}")
    print(f"[SMOKE] COMPACT=3: E={c3['e_last']:.8f} Ry, WALL={c3['wall']}, fftw={c3['fftw']}, asc_scat_calls={c3['scat_total']}")
    assert abs(c1["e_last"] - c3["e_last"]) < 1.0e-6, f"D3=45 DataCopyPad mismatch: {c1['e_last']} vs {c3['e_last']}"
    assert c3["fftw"] == 0, f"Expected fftw=0, got {c3['fftw']}"
    assert c1["scat_total"] == 0 and c3["scat_total"] > 0, (
        "Unexpected asc_scat_calls (check QECANN_COMPACT=3 and libqecann_scatter.so / bisheng)"
    )
    print("[PASS] Smoke gate passed (D3=45 DataCopyPad parity within 1e-6 Ry, fftw=0, AscendC scatter active).")
elif mode == "pair":
    name, nat, expect_fftw0, expect_forces, npu_p, cpu_p = (
        sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
    )
    n = parse(npu_p)
    assert n["done"] and n["e_last"] is not None, f"{name} NPU run did not complete cleanly"
    msg = f"[{name}] NPU: E={n['e_last']:.8f} Ry ({n['e_count']} steps), WALL={n['wall']}, fftw={n['fftw']}, asc_scat_calls={n['scat_total']}"
    if expect_fftw0:
        assert n["fftw"] == 0, f"{name} expected fftw=0, got {n['fftw']}"
    assert n["scat_total"] > 0, (
        f"{name} expected asc_scat_calls > 0 (check QECANN_COMPACT=3 and libqecann_scatter.so / bisheng)"
    )
    if cpu_p != "NONE":
        c = parse(cpu_p)
        assert c["done"] and c["e_last"] is not None, f"{name} CPU run did not complete cleanly"
        de_uev = (n["e_last"] - c["e_last"]) * 13.605693122994 * 1e6 / nat
        msg += f" | CPU: WALL={c['wall']} | dE={de_uev:+.2f} uev/atom"
        assert abs(de_uev) < 15.0, f"{name} energy drift too high: {de_uev} uev/atom"
        if expect_forces:
            assert len(n["forces"]) >= nat and len(c["forces"]) >= nat, (
                f"{name} expected forces for {nat} atoms, parsed NPU={len(n['forces'])} CPU={len(c['forces'])}"
            )
            # Compare final-step forces (last `nat` lines) so multi-step relax compares end geometry
            nf, cf = n["forces"][-nat:], c["forces"][-nat:]
            df = max(abs(a - b) for r1, r2 in zip(nf, cf) for a, b in zip(r1, r2))
            msg += f" | max|dF|={df:.2e} Ry/bohr"
            assert df < 2.0e-5, f"{name} force drift too high: {df}"
    print(msg)
    print(f"[PASS] {name} gate passed.")
PYEOF
}

cmd_smoke() {
    echo "=== Running Smoke Gate: bench_c_super32.in (D3=45 DataCopyPad parity) ==="
    run_npu "bench_c_super32.in" "${LOG_DIR}/s32_c1.out" "QECANN_COMPACT=1"
    run_npu "bench_c_super32.in" "${LOG_DIR}/s32_c3.out" "QECANN_COMPACT=3"
    verify_outputs smoke "${LOG_DIR}/s32_c1.out" "${LOG_DIR}/s32_c3.out"
}

cmd_full() {
    cmd_smoke
    local has_cpu=0
    if [[ -x "${QE_ROOT}/bin/pw_cpu.x" ]]; then
        has_cpu=1
    else
        echo "[SKIP] CPU baseline ${QE_ROOT}/bin/pw_cpu.x not found (build an unpatched backup first: make pw && cp bin/pw.x bin/pw_cpu.x)."
    fi
    # Format: name:nat:expect_fftw0:expect_forces:infile
    for spec in \
        "C128:128:1:0:bench_c_super128.in" \
        "Au32_USPP:32:0:1:bench_au_uspp_metal32.in" \
        "Rh16N_Slab_Relax:17:0:1:bench_rh_n_slab_relax.in" \
        "Rh37N_Slab:37:0:1:bench_rh3x3_n_slab.in"; do
        IFS=":" read -r name nat exp_fftw0 exp_forces infile <<< "${spec}"
        echo "=== Running ${name} (${infile}) ==="
        run_npu "${infile}" "${LOG_DIR}/${name}_npu.out" "QECANN_COMPACT=3"
        cpu_log="NONE"
        if [[ "${has_cpu}" -eq 1 ]]; then
            run_cpu "${infile}" "${LOG_DIR}/${name}_cpu.out"
            cpu_log="${LOG_DIR}/${name}_cpu.out"
        fi
        verify_outputs pair "${name}" "${nat}" "${exp_fftw0}" "${exp_forces}" "${LOG_DIR}/${name}_npu.out" "${cpu_log}"
    done
}

case "${1:-smoke}" in
    build) cmd_build ;;
    smoke) cmd_smoke ;;
    full)  cmd_full ;;
    *)
        echo "Usage: $0 {build|smoke|full}"
        exit 1
        ;;
esac
