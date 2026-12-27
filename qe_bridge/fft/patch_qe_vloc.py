#!/usr/bin/env python3
"""Patch QE 7.3.1 PW/src/vloc_psi.f90 (vloc_psi_k) to offload batched 3D vloc_psi to libqecann_vloc.so."""
from pathlib import Path
import shutil

QE_ROOT = Path("/mnt/workspace/qe_ascend/q-e")
VLOC_F90 = QE_ROOT / "PW" / "src" / "vloc_psi.f90"
VLOC_BAK = QE_ROOT / "PW" / "src" / "vloc_psi.f90.bak"
MAKE_INC = QE_ROOT / "make.inc"
LIB_DIR = "/mnt/workspace/qe_ascend/qe_bridge/fft/build"

if not VLOC_BAK.exists():
    shutil.copy2(VLOC_F90, VLOC_BAK)
    print(f"Backed up {VLOC_F90} -> {VLOC_BAK}")

src = VLOC_BAK.read_text(encoding="utf-8")

# 1. Inject iso_c_binding interface right after USE wavefunctions in vloc_psi_k
old_use = """  USE wavefunctions,          ONLY : psic
  !
  IMPLICIT NONE
  !
  INTEGER, INTENT(IN) :: lda"""

new_use = """  USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_float
  USE wavefunctions,          ONLY : psic
  !
  IMPLICIT NONE
  !
  INTERFACE
     FUNCTION qecann_vloc_psi_3d(m, nr1, nr2, nr3, in_re, in_im, v_r, out_re, out_im) &
          BIND(C, name="qecann_vloc_psi_3d") RESULT(rc)
       IMPORT :: c_int, c_int32_t, c_float
       INTEGER(c_int32_t), VALUE :: m, nr1, nr2, nr3
       REAL(c_float), INTENT(IN) :: in_re(*), in_im(*), v_r(*)
       REAL(c_float), INTENT(OUT) :: out_re(*), out_im(*)
       INTEGER(c_int) :: rc
     END FUNCTION qecann_vloc_psi_3d
  END INTERFACE
  INTEGER(c_int) :: qec_rc
  INTEGER :: qec_idx, qec_use_npu
  REAL(c_float), ALLOCATABLE, SAVE :: qec_ire(:,:), qec_iim(:,:), qec_ore(:,:), qec_oim(:,:), qec_vr(:)
  !
  INTEGER, INTENT(IN) :: lda"""

assert old_use in src, "Could not find vloc_psi_k USE wavefunctions block!"
src = src.replace(old_use, new_use, 1)

# 2. Replace the non-TG band loop in vloc_psi_k with batched Cube Core offload (with CPU fallback)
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
        IF ( .NOT. ALLOCATED(qec_ire) ) THEN
           ALLOCATE( qec_ire(dffts_nnr, m), qec_iim(dffts_nnr, m) )
           ALLOCATE( qec_ore(dffts_nnr, m), qec_oim(dffts_nnr, m) )
           ALLOCATE( qec_vr(dffts_nnr) )
        ELSE IF ( SIZE(qec_ire, 1) < dffts_nnr .OR. SIZE(qec_ire, 2) < m ) THEN
           DEALLOCATE( qec_ire, qec_iim, qec_ore, qec_oim, qec_vr )
           ALLOCATE( qec_ire(dffts_nnr, m), qec_iim(dffts_nnr, m) )
           ALLOCATE( qec_ore(dffts_nnr, m), qec_oim(dffts_nnr, m) )
           ALLOCATE( qec_vr(dffts_nnr) )
        ENDIF
        !$omp parallel do
        DO j = 1, dffts_nnr
           qec_vr(j) = REAL(v(j), c_float)
        ENDDO
        !$omp end parallel do
        !$omp parallel do private(i, qec_idx)
        DO ibnd = 1, m
           qec_ire(1:dffts_nnr, ibnd) = 0.0_c_float
           qec_iim(1:dffts_nnr, ibnd) = 0.0_c_float
           DO i = 1, n
              qec_idx = dffts%nl(igk_k(i, current_k))
              qec_ire(qec_idx, ibnd) = REAL(REAL(psi(i, ibnd), DP), c_float)
              qec_iim(qec_idx, ibnd) = REAL(AIMAG(psi(i, ibnd)), c_float)
           ENDDO
        ENDDO
        !$omp end parallel do
        qec_rc = qecann_vloc_psi_3d( INT(m, c_int32_t), INT(dffts%nr1, c_int32_t), &
             INT(dffts%nr2, c_int32_t), INT(dffts%nr3, c_int32_t), &
             qec_ire, qec_iim, qec_vr, qec_ore, qec_oim )
        IF ( qec_rc /= 0_c_int ) THEN
           WRITE(*,*) '[QECANN-VLOC] ERROR rc=', qec_rc
           STOP 1
        ENDIF
        !$omp parallel do private(i, qec_idx)
        DO ibnd = 1, m
           DO i = 1, n
              qec_idx = dffts%nl(igk_k(i, current_k))
              hpsi(i, ibnd) = hpsi(i, ibnd) + &
                   CMPLX(DBLE(qec_ore(qec_idx, ibnd)), DBLE(qec_oim(qec_idx, ibnd)), KIND=DP)
           ENDDO
        ENDDO
        !$omp end parallel do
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

assert old_loop in src, "Could not find vloc_psi_k DO ibnd=1,m loop!"
src = src.replace(old_loop, new_loop, 1)

VLOC_F90.write_text(src, encoding="utf-8")
print(f"Patched {VLOC_F90}")

# 3. Link libqecann_vloc.so in make.inc (append cleanly to LD_LIBS)
mk = MAKE_INC.read_text(encoding="utf-8")
flag = f"-L{LIB_DIR} -Wl,-rpath,{LIB_DIR} -lqecann_vloc"
if "lqecann_vloc" not in mk:
    lines = mk.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("LD_LIBS"):
            lines[i] = ln + f" {flag}"
            break
    MAKE_INC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Patched {MAKE_INC} with {flag}")
else:
    print(f"{MAKE_INC} already links libqecann_vloc")
