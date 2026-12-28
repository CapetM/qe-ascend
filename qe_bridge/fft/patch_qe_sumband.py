#!/usr/bin/env python3
"""Patch QE 7.3.1 PW/src/sum_band.f90 (sum_band_k) to offload invFFT3D + |psi|^2 to libqecann_vloc.so."""
import os
from pathlib import Path
import shutil
import sys

def resolve_qe_root() -> Path:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QE_ROOT", "/mnt/workspace/qe_ascend/q-e")
    root = Path(raw).expanduser().resolve()
    if not (root / "PW" / "src" / "sum_band.f90").exists():
        raise SystemExit(f"ERROR: Could not find PW/src/sum_band.f90 under {root}\nUsage: python3 {sys.argv[0]} /path/to/q-e")
    return root

QE_ROOT = resolve_qe_root()
SB_F90 = QE_ROOT / "PW" / "src" / "sum_band.f90"
SB_BAK = QE_ROOT / "PW" / "src" / "sum_band.f90.bak"

if not SB_BAK.exists():
    shutil.copy2(SB_F90, SB_BAK)
    print(f"Backed up {SB_F90} -> {SB_BAK}")

src = SB_BAK.read_text(encoding="utf-8")

old_decl = """       USE klist,        ONLY : nelec
       !
       IMPLICIT NONE"""
new_decl = """       USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_float, c_double
       USE klist,        ONLY : nelec
       !
       IMPLICIT NONE
       INTERFACE
          FUNCTION qecann_sum_band_3d(m, nr1, nr2, nr3, in_re, in_im, wg, rho_r) &
               BIND(C, name="qecann_sum_band_3d") RESULT(rc)
            IMPORT :: c_int, c_int32_t, c_float, c_double
            INTEGER(c_int32_t), VALUE :: m, nr1, nr2, nr3
            REAL(c_float), INTENT(IN) :: in_re(*), in_im(*)
            REAL(c_double), INTENT(IN) :: wg(*)
            REAL(c_double), INTENT(INOUT) :: rho_r(*)
            INTEGER(c_int) :: rc
          END FUNCTION qecann_sum_band_3d
       END INTERFACE
       INTEGER(c_int) :: qec_sb_rc
       INTEGER :: qec_sb_m, qec_sb_b, qec_sb_idx, qec_sb_i
       LOGICAL :: qec_sb_done
       REAL(c_float), ALLOCATABLE :: qec_sb_re(:,:), qec_sb_im(:,:)
       REAL(c_double), ALLOCATABLE :: qec_sb_w(:)"""

assert old_decl in src, "Could not find IMPLICIT NONE in sum_band_k!"
src = src.replace(old_decl, new_decl, 1)

# Reset done flag once per k-point before the band loop (right before DO ibnd = ibnd_start, ibnd_end)
old_loop = """          DO ibnd = ibnd_start, ibnd_end"""
new_loop = """          qec_sb_done = .FALSE.
          DO ibnd = ibnd_start, ibnd_end"""
# Only replace the occurrence inside sum_band_k (after the declaration)
pos = src.index("SUBROUTINE sum_band_k()")
sub_pos = src.find(old_loop, pos)
assert sub_pos != -1, "Could not find DO ibnd = ibnd_start, ibnd_end in sum_band_k!"
src = src[:sub_pos] + new_loop + src[sub_pos + len(old_loop):]

old_call = """                   CALL wave_g2r( evc(1:npw,ibnd:ibnd), psic, dffts, igk=igk_k(:,ik) )
                   !
                   ! ... increment the charge density ...
                   !
                   CALL get_rho( rho%of_r(:,current_spin), dffts%nnr, w1, psic )"""

new_call = """                   IF ( (dffts%nr1 * dffts%nr2 * dffts%nr3 == dffts%nnr) .AND. &
                        (.NOT. (xclib_dft_is('meta') .OR. lxdm)) ) THEN
                      IF ( .NOT. qec_sb_done ) THEN
                         qec_sb_m = ibnd_end - ibnd_start + 1
                         ALLOCATE( qec_sb_re(dffts%nnr, qec_sb_m), qec_sb_im(dffts%nnr, qec_sb_m) )
                         ALLOCATE( qec_sb_w(qec_sb_m) )
                         qec_sb_re = 0.0_c_float
                         qec_sb_im = 0.0_c_float
                         DO qec_sb_b = 1, qec_sb_m
                            qec_sb_w(qec_sb_b) = wg(ibnd_start + qec_sb_b - 1, ik) / omega
                            DO qec_sb_i = 1, npw
                               qec_sb_idx = dffts%nl(igk_k(qec_sb_i, ik))
                               qec_sb_re(qec_sb_idx, qec_sb_b) = REAL(REAL(evc(qec_sb_i, ibnd_start + qec_sb_b - 1), DP), c_float)
                               qec_sb_im(qec_sb_idx, qec_sb_b) = REAL(AIMAG(evc(qec_sb_i, ibnd_start + qec_sb_b - 1)), c_float)
                            ENDDO
                         ENDDO
                         qec_sb_rc = qecann_sum_band_3d( INT(qec_sb_m, c_int32_t), &
                              INT(dffts%nr1, c_int32_t), INT(dffts%nr2, c_int32_t), INT(dffts%nr3, c_int32_t), &
                              qec_sb_re, qec_sb_im, qec_sb_w, rho%of_r(:, current_spin) )
                         IF ( qec_sb_rc /= 0_c_int ) THEN
                            WRITE(*,*) '[QECANN-SUMBAND] ERROR rc=', qec_sb_rc
                            STOP 1
                         ENDIF
                         DEALLOCATE( qec_sb_re, qec_sb_im, qec_sb_w )
                         qec_sb_done = .TRUE.
                      ENDIF
                   ELSE
                      CALL wave_g2r( evc(1:npw,ibnd:ibnd), psic, dffts, igk=igk_k(:,ik) )
                      CALL get_rho( rho%of_r(:,current_spin), dffts%nnr, w1, psic )
                   ENDIF"""

assert old_call in src, "Could not find wave_g2r/get_rho block in sum_band_k!"
src = src.replace(old_call, new_call, 1)

SB_F90.write_text(src, encoding="utf-8")
print(f"Patched {SB_F90}")
