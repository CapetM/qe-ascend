#!/usr/bin/env bash
# Reproducible pipeline entry for qe_bridge (run inside the A3 container).
#
# Usage:
#   bash qe_bridge/repro.sh [options] [stages...]
#
# Stages (default: all):
#   check    validate binaries (patched vs unpatched), patch anchors, params, dirs
#   cpu      run the unpatched CPU baseline  -> <out>/cpu_<stem>.log (+ .env)
#   npu      run the patched 910C pw.x       -> <out>/npu_<stem>.log
#   compare  print the CPU-vs-910C table      -> <out>/parse_compare.txt
#   vasp     VASP DFT-D3 regression suite (add_test), exit code gated by --tol
#
# Options:
#   --input FILE      pw.x input (default: qe_bridge/bench_c_super16.in)
#   --np N --nk N     MPI ranks / k-point pools (default: 4 / 4)
#   --omp N           OMP_NUM_THREADS (default: 4)
#   --pw-cpu PATH     unpatched pw.x (default: $QE_ROOT/qe_bridge/pw_cpu.x, else auto-probe)
#   --pw-npu PATH     patched pw.x   (default: $QE_ROOT/q-e/bin/pw.x)
#   --qe-root DIR     QE workspace root (default: /mnt/workspace/qe_ascend)
#   --out DIR         output dir (default: $QE_ROOT/qe_bridge/repro_out)
#   --tol X           VASP Edisp tolerance in eV (default: 5e-6)
#   --vasp-bin P      add_test binary (default: /mnt/workspace/add_test/build_910c/add_test)
#   --vasp-datasets D datasets dir (default: $QE_ROOT/datasets; fallback: repo datasets/)
#   --vasp-params F   d3 params txt (default: $QE_ROOT/d3_params_all13.txt, else repo copy)
#   --dry-run         print commands instead of executing them
#   -h, --help        show this help
#
# Examples:
#   bash qe_bridge/repro.sh --dry-run all
#   bash qe_bridge/repro.sh cpu compare
#   bash qe_bridge/repro.sh --np 4 --nk 2 --omp 4 npu compare
#   bash qe_bridge/repro.sh --tol 5e-6 vasp
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QE_ROOT="${QE_ROOT:-/mnt/workspace/qe_ascend}"
INPUT="$SCRIPT_DIR/bench_c_super16.in"
NP=4; NK=4; OMP=4; TOL=5e-6
PW_CPU=""; PW_NPU=""; OUT=""; DRY_RUN=0
VASP_BIN="/mnt/workspace/add_test/build_910c/add_test"
VASP_DATASETS=""; VASP_PARAMS=""
STAGES=()

die() { echo "[repro] ERROR: $*" >&2; exit 1; }
info() { echo "[repro] $*"; }
run() { if [ "$DRY_RUN" = "1" ]; then echo "[dry-run] $*"; else "$@"; fi; }

while [ $# -gt 0 ]; do
  case "$1" in
    --input)        INPUT="$2"; shift 2;;
    --np)           NP="$2"; shift 2;;
    --nk)           NK="$2"; shift 2;;
    --omp)          OMP="$2"; shift 2;;
    --pw-cpu)       PW_CPU="$2"; shift 2;;
    --pw-npu)       PW_NPU="$2"; shift 2;;
    --qe-root)      QE_ROOT="$2"; shift 2;;
    --out)          OUT="$2"; shift 2;;
    --tol)          TOL="$2"; shift 2;;
    --vasp-bin)     VASP_BIN="$2"; shift 2;;
    --vasp-datasets) VASP_DATASETS="$2"; shift 2;;
    --vasp-params)  VASP_PARAMS="$2"; shift 2;;
    --dry-run)      DRY_RUN=1; shift;;
    -h|--help)      sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    -*)             die "unknown option: $1";;
    *)              STAGES+=("$1"); shift;;
  esac
done
[ ${#STAGES[@]} -eq 0 ] && STAGES=(all)
[ -f "$INPUT" ] || die "input not found: $INPUT"
INPUT_ABS="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"
STEM="$(basename "$INPUT" .in)"
[ -n "$OUT" ] || OUT="$SCRIPT_DIR/repro_out"

# --- defaults that depend on QE_ROOT ---
[ -n "$PW_CPU" ] || PW_CPU="$QE_ROOT/qe_bridge/pw_cpu.x"
[ -n "$PW_NPU" ] || PW_NPU="$QE_ROOT/q-e/bin/pw.x"
[ -n "$VASP_DATASETS" ] || { [ -d "$QE_ROOT/datasets" ] && VASP_DATASETS="$QE_ROOT/datasets" || VASP_DATASETS="$(dirname "$SCRIPT_DIR")/datasets"; }
[ -n "$VASP_PARAMS" ] || { [ -f "$QE_ROOT/d3_params_all13.txt" ] && VASP_PARAMS="$QE_ROOT/d3_params_all13.txt" || VASP_PARAMS="$(dirname "$SCRIPT_DIR")/d3_params_all13.txt"; }

has_qecann() { # $1 = binary path; returns 0 if it looks patched
  local b="$1" hit=0
  command -v nm >/dev/null 2>&1 && nm -D "$b" 2>/dev/null | grep -q qecann && hit=1
  command -v strings >/dev/null 2>&1 && strings "$b" 2>/dev/null | grep -qE "QECANN-|qecann_vloc_psi" && hit=1
  command -v ldd >/dev/null 2>&1 && ldd "$b" 2>/dev/null | grep -q qecann && hit=1
  return $((1 - hit))
}

stage_check() {
  info "=== check ==="
  local fail=0
  # 1) CPU binary exists and is unpatched
  if [ -x "$PW_CPU" ]; then
    if has_qecann "$PW_CPU"; then info "OK   pw_cpu  = $PW_CPU  (unpatched)"; else info "FAIL pw_cpu  = $PW_CPU  contains qecann symbols"; fail=1; fi
  else
    info "FAIL pw_cpu  missing (build per fft/CPU_BASELINE.md): $PW_CPU"; fail=1
  fi
  # 2) NPU binary exists and does link the bridge
  if [ -x "$PW_NPU" ]; then
    if has_qecann "$PW_NPU"; then info "OK   pw_npu  = $PW_NPU  (links qecann)"; else info "WARN pw_npu  = $PW_NPU  has no qecann symbols (patched build? fallback path)"; fi
  else
    info "FAIL pw_npu  missing: $PW_NPU"; fail=1
  fi
  # 3) patch anchors present in QE source tree (only if tree is readable)
  local qe_src="${QE_ROOT}/q-e"
  if [ -d "$qe_src/PW/src" ]; then
    local f c
    for spec in "PW/src/vloc_psi.f90:qecann_vloc_psi_3d_sparse" \
                "PW/src/sum_band.f90:qecann_sum_band_3d" \
                "dft-d3/core.f90:qecann_d3_zero_2body"; do
      f="${spec%%:*}"; c="${spec##*:}"
      if [ -f "$qe_src/$f" ] && grep -q "$c" "$qe_src/$f"; then
        info "OK   patch anchor $c in $f"
      else
        info "WARN patch anchor $c not found in $qe_src/$f (bridge not applied or different tree?)"
      fi
    done
  fi
  # 4) prebuilt patch files still apply cleanly to pristine QE (optional, needs git + net/qt src)
  if command -v git >/dev/null 2>&1 && [ -d "$SCRIPT_DIR/patches" ]; then
    info "INFO patch files: $(ls "$SCRIPT_DIR/patches"/*.patch 2>/dev/null | wc -l) in $SCRIPT_DIR/patches (verify with make_patches.py --check)"
  fi
  # 5) VASP side
  if [ -x "$VASP_BIN" ]; then info "OK   add_test = $VASP_BIN"; else info "WARN add_test not found: $VASP_BIN (skip vasp stage)"; fi
  [ -f "$VASP_PARAMS" ] && info "OK   d3 params = $VASP_PARAMS" || info "WARN d3 params missing: $VASP_PARAMS"
  [ -f "$VASP_DATASETS/manifest.csv" ] && info "OK   datasets  = $VASP_DATASETS" || info "WARN datasets manifest missing: $VASP_DATASETS"
  echo
  return $fail
}

stage_cpu() {
  info "=== cpu ==="
  mkdir -p "$OUT" 2>/dev/null || true
  run env PW_X="$PW_CPU" OUTDIR="$OUT" bash "$SCRIPT_DIR/fft/run_cpu_baseline.sh" "$INPUT_ABS" "$NP" "$NK" "$OMP"
}

stage_npu() {
  info "=== npu ==="
  local mpirun="${MPIRUN:-mpirun}"
  local log="$OUT/npu_${STEM}.log"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] (cd \"$(dirname "$INPUT_ABS")\" && OMP_NUM_THREADS=$OMP $mpirun -np $NP \"$PW_NPU\" -nk $NK -in \"$(basename "$INPUT_ABS")\" > \"$log\" 2>&1)"
    return 0
  fi
  [ -x "$PW_NPU" ] || die "patched pw.x not found: $PW_NPU"
  mkdir -p "$OUT" 2>/dev/null || true
  info "run: cd $(dirname "$INPUT_ABS") && OMP_NUM_THREADS=$OMP $mpirun -np $NP $PW_NPU -nk $NK -in $(basename "$INPUT_ABS") > $log"
  ( cd "$(dirname "$INPUT_ABS")" && OMP_NUM_THREADS="$OMP" OMP_PROC_BIND=close OMP_PLACES=cores \
      "$mpirun" -np "$NP" "$PW_NPU" -nk "$NK" -in "$(basename "$INPUT_ABS")" > "$log" 2>&1 )
  grep -q "JOB DONE" "$log" || { echo "[repro] WARN: JOB DONE not found in $log" >&2; return 1; }
  info "log: $log"
}

stage_compare() {
  info "=== compare ==="
  local clog="$OUT/cpu_${STEM}.log" nlog="$OUT/npu_${STEM}.log"
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] python3 $SCRIPT_DIR/fft/parse_pw_timing.py --compare $clog $nlog | tee $OUT/parse_compare.txt"
    return 0
  fi
  [ -f "$clog" ] || die "missing CPU log: $clog (run 'cpu' stage first)"
  [ -f "$nlog" ] || die "missing NPU log: $nlog (run 'npu' stage first)"
  python3 "$SCRIPT_DIR/fft/parse_pw_timing.py" --compare "$clog" "$nlog" | tee "$OUT/parse_compare.txt"
}

stage_vasp() {
  info "=== vasp ==="
  [ -x "$VASP_BIN" ] || die "add_test binary not found: $VASP_BIN"
  [ -f "$VASP_DATASETS/manifest.csv" ] || die "manifest.csv not found in $VASP_DATASETS"
  [ -f "$VASP_PARAMS" ] || die "d3 params not found: $VASP_PARAMS"
  local runner="$(dirname "$SCRIPT_DIR")/run_vasp_suite.py"
  [ -f "$runner" ] || runner="$SCRIPT_DIR/../run_vasp_suite.py"
  [ -f "$runner" ] || die "run_vasp_suite.py not found next to qe_bridge"
  run python3 "$runner" --bin "$VASP_BIN" --datasets "$VASP_DATASETS" \
      --params "$VASP_PARAMS" --tol "$TOL" --out-dir "$OUT/vasp_suite"
}

case " ${STAGES[*]} " in *" all "*)
  STAGES=(check cpu npu compare) ;; esac

rc=0
for s in "${STAGES[@]}"; do
  case "$s" in
    check)   stage_check || rc=1;;
    cpu)     stage_cpu ;;
    npu)     stage_npu ;;
    compare) stage_compare ;;
    vasp)    stage_vasp ;;
    all)     ;; # expanded above
    *)       die "unknown stage: $s";;
  esac
done
exit $rc
