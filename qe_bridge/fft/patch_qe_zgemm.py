#!/usr/bin/env python3
"""Patch QE 7.3.1 Modules/becmod.f90 (calbec_k) and PW/src/add_vuspsi.f90 (add_vuspsi_k)
to offload large ZGEMM calls to Ascend 910C Cube Cores via libqecann_vloc.so.
Supports QECANN_ZGEMM=0 at runtime for instant CPU fallback."""
import os
from pathlib import Path
import re
import shutil
import sys


def resolve_qe_root() -> Path:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QE_ROOT", "/mnt/workspace/qe_ascend/q-e")
    root = Path(raw).expanduser().resolve()
    if not (root / "PW" / "src" / "add_vuspsi.f90").exists():
        raise SystemExit(f"ERROR: Could not find QE tree under {root}\nUsage: python3 {sys.argv[0]} /path/to/q-e")
    return root


def patch_add_vuspsi(qe_root: Path) -> None:
    f90 = qe_root / "PW" / "src" / "add_vuspsi.f90"
    bak = qe_root / "PW" / "src" / "add_vuspsi.f90.bak"
    if not bak.exists():
        shutil.copy2(f90, bak)
        print(f"Backed up {f90} -> {bak}")
    src = bak.read_text(encoding="utf-8")

    old_decl = """     SUBROUTINE add_vuspsi_k()
       !-----------------------------------------------------------------------
       !! See add_vuspsi_gamma for comments
       !
       IMPLICIT NONE"""
    new_decl = """     SUBROUTINE add_vuspsi_k()
       !-----------------------------------------------------------------------
       !! See add_vuspsi_gamma for comments
       !
       USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_double
       IMPLICIT NONE
       INTERFACE
          FUNCTION qecann_add_vuspsi_k(lda_i, n_i, m_i, nkb_i, vkb_dp, ps_dp, hpsi_dp) &
               BIND(C, name="qecann_add_vuspsi_k") RESULT(rc)
            IMPORT :: c_int, c_int32_t, c_double
            INTEGER(c_int32_t), VALUE :: lda_i, n_i, m_i, nkb_i
            COMPLEX(c_double), INTENT(IN) :: vkb_dp(*), ps_dp(*)
            COMPLEX(c_double), INTENT(INOUT) :: hpsi_dp(*)
            INTEGER(c_int) :: rc
          END FUNCTION qecann_add_vuspsi_k
       END INTERFACE
       INTEGER(c_int) :: qec_av_rc"""
    assert old_decl in src, "Could not find add_vuspsi_k declaration!"
    src = src.replace(old_decl, new_decl, 1)

    old_call = """       CALL ZGEMM( 'N', 'N', n, m, nkb, ( 1.D0, 0.D0 ) , vkb, &
                   lda, ps, nkb, ( 1.D0, 0.D0 ) , hpsi, lda )"""
    new_call = """       qec_av_rc = qecann_add_vuspsi_k( INT(lda, c_int32_t), INT(n, c_int32_t), &
            INT(m, c_int32_t), INT(nkb, c_int32_t), vkb(1,1), ps(1,1), hpsi(1,1) )
       IF ( qec_av_rc /= 0_c_int ) THEN
          CALL ZGEMM( 'N', 'N', n, m, nkb, ( 1.D0, 0.D0 ) , vkb, &
                      lda, ps, nkb, ( 1.D0, 0.D0 ) , hpsi, lda )
       ENDIF"""
    assert old_call in src, "Could not find add_vuspsi_k ZGEMM call!"
    src = src.replace(old_call, new_call, 1)

    f90.write_text(src, encoding="utf-8")
    print(f"Patched {f90} (add_vuspsi_k -> qecann_add_vuspsi_k)")


def patch_becmod(qe_root: Path) -> None:
    f90 = qe_root / "Modules" / "becmod.f90"
    bak = qe_root / "Modules" / "becmod.f90.bak"
    if not bak.exists():
        shutil.copy2(f90, bak)
        print(f"Backed up {f90} -> {bak}")
    src = bak.read_text(encoding="utf-8")

    old_call = """       CALL ZGEMM( 'C', 'N', nkb, m, npw, (1.0_DP,0.0_DP), &
                 beta, npwx, psi, npwx, (0.0_DP,0.0_DP), betapsi, nkb )"""
    call_pos = src.find(old_call)
    assert call_pos != -1, "Could not find calbec_k ZGEMM call!"

    imp_pos = src.rfind("IMPLICIT NONE", 0, call_pos)
    assert imp_pos != -1, "Could not find IMPLICIT NONE in calbec_k!"

    decl_inject = """USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_double
    IMPLICIT NONE
    INTERFACE
       FUNCTION qecann_calbec_k(npwx_i, npw_i, nkb_i, m_i, beta_dp, psi_dp, betapsi_dp) &
            BIND(C, name="qecann_calbec_k") RESULT(rc)
         IMPORT :: c_int, c_int32_t, c_double
         INTEGER(c_int32_t), VALUE :: npwx_i, npw_i, nkb_i, m_i
         COMPLEX(c_double), INTENT(IN) :: beta_dp(*), psi_dp(*)
         COMPLEX(c_double), INTENT(OUT) :: betapsi_dp(*)
         INTEGER(c_int) :: rc
       END FUNCTION qecann_calbec_k
    END INTERFACE
    INTEGER(c_int) :: qec_cb_rc"""

    src = src[:imp_pos] + decl_inject + src[imp_pos + len("IMPLICIT NONE"):]

    new_call = """       qec_cb_rc = qecann_calbec_k( INT(npwx, c_int32_t), INT(npw, c_int32_t), &
            INT(nkb, c_int32_t), INT(m, c_int32_t), beta, psi, betapsi )
       IF ( qec_cb_rc /= 0_c_int ) THEN
          CALL ZGEMM( 'C', 'N', nkb, m, npw, (1.0_DP,0.0_DP), &
                    beta, npwx, psi, npwx, (0.0_DP,0.0_DP), betapsi, nkb )
       ENDIF"""
    src = src.replace(old_call, new_call, 1)

    f90.write_text(src, encoding="utf-8")
    print(f"Patched {f90} (calbec_k -> qecann_calbec_k)")


def patch_cegterg(qe_root: Path) -> None:
    f90 = qe_root / "KS_Solvers" / "Davidson" / "cegterg.f90"
    bak = qe_root / "KS_Solvers" / "Davidson" / "cegterg.f90.bak"
    if not bak.exists():
        shutil.copy2(f90, bak)
        print(f"Backed up {f90} -> {bak}")
    src = bak.read_text(encoding="utf-8")

    # Keep all USPP overlap-vector (`spsi`) ZGEMM calls (both `sc = spsi^H * psi` and
    # `spsi` subspace rotations) in exact FP64 so `spsi == S * psi` holds and LAPACK
    # Cholesky in cdiaghg stays strictly positive-definite across multi-step BFGS relax;
    # NC (`psi^H * psi`, `hpsi`, `hc`) and USPP `hpsi`/`hc`/`psi` stay on 910C Cube Core.
    count = 0
    skipped_sc = 0
    lines = src.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        if re.search(r"\bCALL\s+ZGEMM\s*\(", lines[i], flags=re.IGNORECASE):
            stmt = lines[i]
            k = i
            while lines[k].rstrip().endswith("&") and k + 1 < len(lines):
                k += 1
                stmt += lines[k]
            if re.search(r"\bspsi\s*\(", stmt, flags=re.IGNORECASE):
                skipped_sc += 1
            else:
                lines[i] = re.sub(r"\bCALL\s+ZGEMM\s*\(", "CALL qzgmm(", lines[i], count=1, flags=re.IGNORECASE)
                count += 1
        i += 1
    src = "".join(lines)
    assert count > 0, "Could not find any CALL ZGEMM in cegterg.f90!"
    src = re.sub(
        r"(CALL\s+start_clock\s*\(\s*'cegterg'\s*\))",
        r"\1\n  IF ( uspp ) THEN\n     CALL qzeth(ethr)\n  ELSE\n     CALL qzeth(1.0d0)\n  ENDIF",
        src,
        flags=re.IGNORECASE,
    )
    src = re.sub(
        r"(CALL\s+stop_clock\s*\(\s*'cegterg'\s*\))",
        r"CALL qzeth(1.0d0)\n  \1",
        src,
        flags=re.IGNORECASE,
    )
    # Also reset g_ceg_ethr before standalone, labeled, or single-line IF (...) RETURN inside cegterg
    src, n_ret1 = re.subn(
        r"^(\s*(?:\d+\s+)?)RETURN(\s*(?:!.*)?)$",
        r"\1CALL qzeth(1.0d0)\n  RETURN\2",
        src,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    src, n_ret2 = re.subn(
        r"^(\s*)IF\s*(\([^!\n]+\))\s*RETURN(\s*(?:!.*)?)$",
        r"\1IF \2 THEN\n\1   CALL qzeth(1.0d0)\n\1   RETURN\n\1ENDIF\3",
        src,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    print(f"  [cegterg] injected qzeth(1.0d0) before {n_ret1} RETURN + {n_ret2} IF-RETURN sites")

    proxy_sub = """
!-----------------------------------------------------------------------
SUBROUTINE qzgmm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
  USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_double
  IMPLICIT NONE
  CHARACTER(LEN=1), INTENT(IN) :: transa, transb
  INTEGER, INTENT(IN) :: m, n, k, lda, ldb, ldc
  COMPLEX(KIND=8), INTENT(IN) :: alpha, beta
  COMPLEX(KIND=8), INTENT(IN) :: a(*), b(*)
  COMPLEX(KIND=8), INTENT(INOUT) :: c(*)
  INTERFACE
     FUNCTION qecann_zgemm_ceg(ta, tb, m_i, n_i, k_i, ar, ai, a_dp, lda_i, &
          b_dp, ldb_i, br, bi, c_dp, ldc_i) BIND(C, name="qecann_zgemm_ceg") RESULT(rc)
       IMPORT :: c_int, c_int32_t, c_double
       INTEGER(c_int32_t), VALUE :: ta, tb, m_i, n_i, k_i, lda_i, ldb_i, ldc_i
       REAL(c_double), VALUE :: ar, ai, br, bi
       COMPLEX(c_double), INTENT(IN) :: a_dp(*), b_dp(*)
       COMPLEX(c_double), INTENT(INOUT) :: c_dp(*)
       INTEGER(c_int) :: rc
     END FUNCTION qecann_zgemm_ceg
  END INTERFACE
  INTEGER(c_int) :: rc
  rc = qecann_zgemm_ceg( INT(IACHAR(transa), c_int32_t), INT(IACHAR(transb), c_int32_t), &
       INT(m, c_int32_t), INT(n, c_int32_t), INT(k, c_int32_t), &
       REAL(alpha, c_double), AIMAG(alpha), a, INT(lda, c_int32_t), &
       b, INT(ldb, c_int32_t), REAL(beta, c_double), AIMAG(beta), c, INT(ldc, c_int32_t) )
  IF ( rc /= 0_c_int ) THEN
     CALL ZGEMM( transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc )
  ENDIF
END SUBROUTINE qzgmm

SUBROUTINE qzeth(ethr_in)
  USE, INTRINSIC :: iso_c_binding, ONLY : c_double
  IMPLICIT NONE
  REAL(KIND=8), INTENT(IN) :: ethr_in
  INTERFACE
     SUBROUTINE qecann_set_ceg_ethr(e) BIND(C, name="qecann_set_ceg_ethr")
       IMPORT :: c_double
       REAL(c_double), VALUE :: e
     END SUBROUTINE qecann_set_ceg_ethr
  END INTERFACE
  CALL qecann_set_ceg_ethr(REAL(ethr_in, c_double))
END SUBROUTINE qzeth
"""
    src = src.rstrip() + "\n" + proxy_sub
    f90.write_text(src, encoding="utf-8")
    print(f"Patched {f90} ({count} CALL ZGEMM sites -> qzgmm, {skipped_sc} overlap `sc` sites kept in FP64)")


def patch_rotate_wfc_k(qe_root: Path) -> None:
    f90 = qe_root / "KS_Solvers" / "DENSE" / "rotate_wfc_k.f90"
    if not f90.exists():
        print(f"Skipping {f90} (not found)")
        return
    bak = qe_root / "KS_Solvers" / "DENSE" / "rotate_wfc_k.f90.bak"
    if not bak.exists():
        shutil.copy2(f90, bak)
        print(f"Backed up {f90} -> {bak}")
    src = bak.read_text(encoding="utf-8")

    # Offload large wfcinit ZGEMM calls (hc = psi^H*aux, NC sc = psi^H*psi, aux = psi*vc)
    # via qzgmm (already defined in libks_solvers.a by patch_cegterg).
    # Keep the USPP overlap `sc` call (psi^H * s_psi) in exact FP64 for Cholesky stability.
    lines = src.splitlines(keepends=True)
    in_overlap_if = False
    count = 0
    skipped = 0
    for i, line in enumerate(lines):
        if re.search(r"^\s*IF\s*\(\s*overlap\s*\)\s*THEN", line, flags=re.IGNORECASE):
            in_overlap_if = True
        elif in_overlap_if and re.search(r"^\s*(ELSE|END\s*IF)\b", line, flags=re.IGNORECASE):
            in_overlap_if = False
        if re.search(r"\bCALL\s+ZGEMM\s*\(", line, flags=re.IGNORECASE):
            if in_overlap_if:
                skipped += 1
            else:
                lines[i] = re.sub(r"\bCALL\s+ZGEMM\s*\(", "CALL qzgmm(", line, count=1, flags=re.IGNORECASE)
                count += 1
    if re.search(r"\boverlap\b", src, flags=re.IGNORECASE):
        assert skipped >= 1, f"Safety guard: `overlap` found in {f90} but skipped={skipped} USPP `sc` calls!"
    f90.write_text("".join(lines), encoding="utf-8")
    print(f"Patched {f90} ({count} CALL ZGEMM sites -> qzgmm, {skipped} USPP overlap `sc` site(s) kept in FP64)")


if __name__ == "__main__":
    qe_root = resolve_qe_root()
    patch_add_vuspsi(qe_root)
    patch_becmod(qe_root)
    patch_cegterg(qe_root)
    patch_rotate_wfc_k(qe_root)
