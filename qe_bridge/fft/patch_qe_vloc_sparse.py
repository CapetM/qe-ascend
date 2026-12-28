#!/usr/bin/env python3
"""Patch QE 7.3.1 PW/src/vloc_psi.f90 (vloc_psi_k) to call zero-staging qecann_vloc_psi_3d_sparse."""
import os
from pathlib import Path
import shutil
import sys

def resolve_qe_root() -> Path:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QE_ROOT", "/mnt/workspace/qe_ascend/q-e")
    root = Path(raw).expanduser().resolve()
    if not (root / "PW" / "src" / "vloc_psi.f90").exists():
        raise SystemExit(f"ERROR: Could not find PW/src/vloc_psi.f90 under {root}\nUsage: python3 {sys.argv[0]} /path/to/q-e")
    return root

QE_ROOT = resolve_qe_root()
VLOC_F90 = QE_ROOT / "PW" / "src" / "vloc_psi.f90"
VLOC_BAK = QE_ROOT / "PW" / "src" / "vloc_psi.f90.bak"

if not VLOC_BAK.exists():
    shutil.copy2(VLOC_F90, VLOC_BAK)
    print(f"Backed up {VLOC_F90} -> {VLOC_BAK}")

src = VLOC_BAK.read_text(encoding="utf-8")

old_use = """  USE wavefunctions,          ONLY : psic
  !
  IMPLICIT NONE
  !
  INTEGER, INTENT(IN) :: lda"""

new_use = """  USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_double
  USE wavefunctions,          ONLY : psic
  !
  IMPLICIT NONE
  !
  INTERFACE
     FUNCTION qecann_vloc_psi_3d_sparse(lda, n, m, nr1, nr2, nr3, igk, nl, psi, v_r, hpsi) &
          BIND(C, name="qecann_vloc_psi_3d_sparse") RESULT(rc)
       IMPORT :: c_int, c_int32_t, c_double
       INTEGER(c_int32_t), VALUE :: lda, n, m, nr1, nr2, nr3
       INTEGER(c_int32_t), INTENT(IN) :: igk(*), nl(*)
       COMPLEX(c_double), INTENT(IN) :: psi(*)
       REAL(c_double), INTENT(IN) :: v_r(*)
       COMPLEX(c_double), INTENT(INOUT) :: hpsi(*)
       INTEGER(c_int) :: rc
     END FUNCTION qecann_vloc_psi_3d_sparse
  END INTERFACE
  INTEGER(c_int) :: qec_rc
  !
  INTEGER, INTENT(IN) :: lda"""

assert old_use in src, "Could not find vloc_psi_k USE wavefunctions block!"
src = src.replace(old_use, new_use, 1)

old_loop = """     DO ibnd = 1, m
        !
        CALL wave_g2r( psi(1:n,ibnd:ibnd), psic, dffts, igk=igk_k(:,current_k) )
        !
!        write (6,*) 'wfc R '
!        write (6,99) (psic(i), i=1,400)
        !
        !$omp parallel do
        DO j = 1, dffts_nnr
           psic(j) = psic(j) * v(j)
        ENDDO
        !$omp end parallel do
        !
!        write (6,*) 'v psi R '
!        write (6,99) (psic(i), i=1,400)
        !
        CALL wave_r2g( psic(1:dffts_nnr), vpsi(1:n,:), dffts, igk=igk_k(:,current_k) )
        !
        !$omp parallel do
        DO i = 1, n
           hpsi(i,ibnd) = hpsi(i,ibnd) + vpsi(i,1)
        ENDDO
        !$omp end parallel do
     ENDDO"""

new_loop = """     IF ( dffts%nr1 * dffts%nr2 * dffts%nr3 == dffts_nnr ) THEN
        qec_rc = qecann_vloc_psi_3d_sparse( &
             INT(lda, c_int32_t), INT(n, c_int32_t), INT(m, c_int32_t), &
             INT(dffts%nr1, c_int32_t), INT(dffts%nr2, c_int32_t), INT(dffts%nr3, c_int32_t), &
             igk_k(1, current_k), dffts%nl(1), psi(1, 1), v(1), hpsi(1, 1) )
        IF ( qec_rc /= 0_c_int ) THEN
           WRITE(*,*) '[QECANN-VLOC] SPARSE ERROR rc=', qec_rc
           STOP 1
        ENDIF
     ELSE
        DO ibnd = 1, m
           CALL wave_g2r( psi(1:n,ibnd:ibnd), psic, dffts, igk=igk_k(:,current_k) )
           !$omp parallel do
           DO j = 1, dffts_nnr
              psic(j) = psic(j) * v(j)
           ENDDO
           !$omp end parallel do
           CALL wave_r2g( psic(1:dffts_nnr), vpsi(1:n,:), dffts, igk=igk_k(:,current_k) )
           !$omp parallel do
           DO i = 1, n
              hpsi(i,ibnd) = hpsi(i,ibnd) + vpsi(i,1)
           ENDDO
           !$omp end parallel do
        ENDDO
     ENDIF"""

old_end = """        !$omp end parallel do
        !
!        write (6,*) 'v psi G ', ibnd
!        write (6,99) (psic(i), i=1,400)
        !
     ENDDO"""

m_start = src.find("     DO ibnd = 1, m\n")
assert m_start != -1, "Could not find DO ibnd = 1, m!"
m_end = src.find(old_end, m_start)
assert m_end != -1, "Could not find closing ENDDO block!"
src = src[:m_start] + new_loop + src[m_end + len(old_end):]

VLOC_F90.write_text(src, encoding="utf-8")
print(f"Patched {VLOC_F90} (sparse zero-staging)")
