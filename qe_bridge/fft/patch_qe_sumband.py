#!/usr/bin/env python3
"""Patch QE 7.3.1 PW/src/sum_band.f90 (sum_band_k) to offload invFFT3D + |psi|^2
directly via zero-staging sparse qecann_sum_band_3d_sparse in libqecann_vloc.so,
guarded against noncollinear (nspin=4) / meta-GGA / XDM with graceful CPU fallback."""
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


def patch_sum_band(qe_root: Path) -> None:
    sb_f90 = qe_root / "PW" / "src" / "sum_band.f90"
    sb_bak = qe_root / "PW" / "src" / "sum_band.f90.bak"

    if not sb_bak.exists():
        shutil.copy2(sb_f90, sb_bak)
        print(f"Backed up {sb_f90} -> {sb_bak}")

    src = sb_bak.read_text(encoding="utf-8")

    old_decl = """       USE klist,        ONLY : nelec
       !
       IMPLICIT NONE"""
    new_decl = """       USE, INTRINSIC :: iso_c_binding, ONLY : c_int, c_int32_t, c_double
       USE klist,        ONLY : nelec
       !
       IMPLICIT NONE
       INTERFACE
          FUNCTION qecann_sum_band_3d_sparse(lda, n, m, nr1, nr2, nr3, igk, nl, psi, wg, rho_r) &
               BIND(C, name="qecann_sum_band_3d_sparse") RESULT(rc)
            IMPORT :: c_int, c_int32_t, c_double
            INTEGER(c_int32_t), VALUE :: lda, n, m, nr1, nr2, nr3
            INTEGER(c_int32_t), INTENT(IN) :: igk(*), nl(*)
            COMPLEX(c_double), INTENT(IN) :: psi(*)
            REAL(c_double), INTENT(IN) :: wg(*)
            REAL(c_double), INTENT(INOUT) :: rho_r(*)
            INTEGER(c_int) :: rc
          END FUNCTION qecann_sum_band_3d_sparse
       END INTERFACE
       INTEGER(c_int) :: qec_sb_rc
       INTEGER :: qec_sb_m, qec_sb_b
       LOGICAL :: qec_sb_done, qec_sb_fail
       REAL(c_double), ALLOCATABLE :: qec_sb_w(:)"""

    assert old_decl in src, "Could not find IMPLICIT NONE in sum_band_k!"
    src = src.replace(old_decl, new_decl, 1)

    old_loop = """          DO ibnd = ibnd_start, ibnd_end"""
    new_loop = """          qec_sb_done = .FALSE.
          qec_sb_fail = .FALSE.
          DO ibnd = ibnd_start, ibnd_end"""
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
                        (.NOT. noncolin) .AND. (.NOT. (xclib_dft_is('meta') .OR. lxdm)) .AND. &
                        (.NOT. qec_sb_fail) ) THEN
                      IF ( .NOT. qec_sb_done ) THEN
                         qec_sb_m = ibnd_end - ibnd_start + 1
                         ALLOCATE( qec_sb_w(qec_sb_m) )
                         DO qec_sb_b = 1, qec_sb_m
                            qec_sb_w(qec_sb_b) = wg(ibnd_start + qec_sb_b - 1, ik) / omega
                         ENDDO
                         qec_sb_rc = qecann_sum_band_3d_sparse( INT(SIZE(evc,1), c_int32_t), &
                              INT(npw, c_int32_t), INT(qec_sb_m, c_int32_t), &
                              INT(dffts%nr1, c_int32_t), INT(dffts%nr2, c_int32_t), INT(dffts%nr3, c_int32_t), &
                              igk_k(1, ik), dffts%nl(1), evc(1, ibnd_start), qec_sb_w, rho%of_r(1, current_spin) )
                         DEALLOCATE( qec_sb_w )
                         IF ( qec_sb_rc == 0_c_int ) THEN
                            qec_sb_done = .TRUE.
                         ELSE
                            qec_sb_fail = .TRUE.
                            CALL wave_g2r( evc(1:npw,ibnd:ibnd), psic, dffts, igk=igk_k(:,ik) )
                            CALL get_rho( rho%of_r(:,current_spin), dffts%nnr, w1, psic )
                         ENDIF
                      ENDIF
                   ELSE
                      CALL wave_g2r( evc(1:npw,ibnd:ibnd), psic, dffts, igk=igk_k(:,ik) )
                      CALL get_rho( rho%of_r(:,current_spin), dffts%nnr, w1, psic )
                   ENDIF"""

    assert old_call in src, "Could not find wave_g2r/get_rho block in sum_band_k!"
    src = src.replace(old_call, new_call, 1)

    sb_f90.write_text(src, encoding="utf-8")
    print(f"Patched {sb_f90} (zero-staging sparse + noncolin guard + CPU fallback)")


if __name__ == "__main__":
    patch_sum_band(resolve_qe_root())
