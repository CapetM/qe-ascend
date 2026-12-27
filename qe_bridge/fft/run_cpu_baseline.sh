#!/usr/bin/env bash
# One-shot isomorphic CPU baseline for a QE pw.x input, using an UNPATCHED pw.x.
#
# Usage:
#   PW_X=/path/to/pw_cpu.x bash run_cpu_baseline.sh [input.in] [NP] [NK] [OMP]
# Defaults: input=bench_c_super16.in  NP=4  NK=4  OMP=4
# Env:
#   PW_X        path to unpatched pw.x (if unset, auto-probes a few candidates)
#   MPIRUN      MPI launcher (default: mpirun)
#   OUTDIR      output dir for log (default: directory of this script)
#   FORCE=1     skip the "is this pw.x patched?" guard (NOT recommended)
#
# The script refuses to run a pw.x that links/calls the qecann bridge, because a
# patched binary still prints CPU timers but no longer calls FFTW -> fake speedup.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT="${1:-bench_c_super16.in}"
NP="${2:-4}"
NK="${3:-4}"
OMP="${4:-4}"
MPIRUN="${MPIRUN:-mpirun}"
OUTDIR="${OUTDIR:-$SCRIPT_DIR}"

die() { echo "[run_cpu_baseline] ERROR: $*" >&2; exit 1; }
info() { echo "[run_cpu_baseline] $*"; }

# ---- resolve input ----
INPUT_ABS="$(python3 -c 'import os,sys;print(os.path.abspath(sys.argv[1]))' "$INPUT")"
[ -f "$INPUT_ABS" ] || die "input not found: $INPUT"
INPUT_DIR="$(dirname "$INPUT_ABS")"
STEM="$(basename "$INPUT" .in)"
LOG="$OUTDIR/cpu_${STEM}.log"

# ---- resolve pw.x (unpatched) ----
if [ -z "${PW_X:-}" ]; then
  for cand in \
    "$INPUT_DIR/pw_cpu.x" "$INPUT_DIR/../bin/pw_cpu.x" "$SCRIPT_DIR/pw_cpu.x" \
    "$SCRIPT_DIR/../pw_cpu.x" "$SCRIPT_DIR/../../pw_cpu.x" \
    "$SCRIPT_DIR/../../q-e-cpu/bin/pw.x" "$(command -v pw_cpu.x 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && { PW_X="$cand"; break; }
  done
fi
[ -n "${PW_X:-}" ] && [ -x "$PW_X" ] || die "unpatched pw.x not found; pass PW_X=/path/to/pw_cpu.x"

# ---- guard: reject patched binaries ----
if [ "${FORCE:-0}" != "1" ]; then
  if command -v nm >/dev/null 2>&1; then
    if nm -D "$PW_X" 2>/dev/null | grep -q "qecann"; then
      die "$PW_X references qecann symbols (patched). Use an unpatched build (e.g. pw_cpu.x)."
    fi
  fi
  if strings "$PW_X" 2>/dev/null | grep -qE "QECANN-VLOC|QECANN-SUMBAND|qecann_vloc_psi"; then
    die "$PW_X contains qecann strings (patched). Use an unpatched build (e.g. pw_cpu.x)."
  fi
  if command -v ldd >/dev/null 2>&1 && ldd "$PW_X" 2>/dev/null | grep -q "qecann"; then
    die "$PW_X links libqecann_*.so (patched). Use an unpatched build (e.g. pw_cpu.x)."
  fi
fi
info "using pw.x = $PW_X (unpatched check passed)"
info "input    = $INPUT_ABS"

# ---- environment snapshot ----
{
  echo "# date: $(date -Is)"
  echo "# host: $(uname -srm)"
  echo "# ncpu: $(nproc 2>/dev/null || echo '?')"
  echo "# cpu : $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
  echo "# pw  : $PW_X"
  echo "# cmd : $MPIRUN -np $NP $PW_X -nk $NK -in $(basename "$INPUT_ABS")  (OMP_NUM_THREADS=$OMP)"
  echo "# ldd : $(ldd "$PW_X" 2>/dev/null | grep -c qecann || true) qecann libs"
} > "${LOG%.log}.env"
cat "${LOG%.log}.env"

# ---- run (in input dir so relative pseudo_dir/outdir resolve) ----
cd "$INPUT_DIR"
info "running: OMP_NUM_THREADS=$OMP $MPIRUN -np $NP $PW_X -nk $NK -in $(basename "$INPUT_ABS")"
OMP_NUM_THREADS="$OMP" OMP_PROC_BIND="${OMP_PROC_BIND:-close}" OMP_PLACES="${OMP_PLACES:-cores}" \
  "$MPIRUN" -np "$NP" "$PW_X" -nk "$NK" -in "$(basename "$INPUT_ABS")" > "$LOG" 2>&1 \
  || die "pw.x failed; see $LOG"

info "log written: $LOG"
if ! grep -q "JOB DONE" "$LOG"; then
  echo "[run_cpu_baseline] WARN: 'JOB DONE' not found in $LOG" >&2
fi

# ---- summarize ----
python3 "$SCRIPT_DIR/parse_pw_timing.py" "$LOG" || true
echo
info "next: python3 $SCRIPT_DIR/parse_pw_timing.py --compare $LOG npu_${STEM}.log"
