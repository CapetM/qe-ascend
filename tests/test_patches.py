#!/usr/bin/env python3
"""CPU-only verification for qe-7.3.1-qecann.patch and QE patch scripts."""
import pathlib
import re
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCH_FILE = REPO_ROOT / "qe-7.3.1-qecann.patch"
ALLOWED_FILES = {
    "KS_Solvers/DENSE/rotate_wfc_k.f90",
    "KS_Solvers/Davidson/cegterg.f90",
    "Modules/becmod.f90",
    "PW/src/add_vuspsi.f90",
    "PW/src/sum_band.f90",
    "PW/src/vloc_psi.f90",
}


def check_patch_file() -> None:
    raw = PATCH_FILE.read_bytes()
    assert b"\r\n" not in raw, f"CRLF line endings found in {PATCH_FILE.name}; git apply fails on Linux!"
    text = raw.decode("utf-8")
    assert "Subproject commit" not in text, "Dirty submodule entry leaked into patch!"
    files = set(re.findall(r"^diff --git a/(\S+) b/", text, flags=re.MULTILINE))
    extra = files - ALLOWED_FILES
    missing = ALLOWED_FILES - files
    assert not extra, f"Unexpected files in patch: {sorted(extra)}"
    assert not missing, f"Missing expected files in patch: {sorted(missing)}"
    print(f"OK: {PATCH_FILE.name} is LF-clean and contains exactly {len(files)} allowed QE core files.")


def check_patch_zgemm_idempotent() -> None:
    script = REPO_ROOT / "qe_bridge" / "fft" / "patch_qe_zgemm.py"
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td) / "q-e"
        (root / "PW" / "src").mkdir(parents=True)
        (root / "Modules").mkdir(parents=True)
        (root / "KS_Solvers" / "Davidson").mkdir(parents=True)
        (root / "KS_Solvers" / "DENSE").mkdir(parents=True)

        add_v = root / "PW" / "src" / "add_vuspsi.f90"
        add_v.write_text("\n".join([
            "     SUBROUTINE add_vuspsi_k()",
            "       !-----------------------------------------------------------------------",
            "       !! See add_vuspsi_gamma for comments",
            "       !",
            "       IMPLICIT NONE",
            "       CALL ZGEMM( 'N', 'N', n, m, nkb, ( 1.D0, 0.D0 ) , vkb, &",
            "                   lda, ps, nkb, ( 1.D0, 0.D0 ) , hpsi, lda )",
            "     END SUBROUTINE add_vuspsi_k",
            "",
        ]), encoding="utf-8")

        bec = root / "Modules" / "becmod.f90"
        bec.write_text("\n".join([
            "    SUBROUTINE calbec_k(npw, beta, psi, betapsi, m)",
            "    IMPLICIT NONE",
            "       CALL ZGEMM( 'C', 'N', nkb, m, npw, (1.0_DP,0.0_DP), &",
            "                 beta, npwx, psi, npwx, (0.0_DP,0.0_DP), betapsi, nkb )",
            "    END SUBROUTINE calbec_k",
            "",
        ]), encoding="utf-8")

        ceg = root / "KS_Solvers" / "Davidson" / "cegterg.f90"
        ceg.write_text("\n".join([
            "SUBROUTINE cegterg(uspp, ethr)",
            "  IMPLICIT NONE",
            "  CALL start_clock('cegterg')",
            "  CALL ZGEMM('C', 'N', nbase, nbase, npw, (1.D0,0.D0), psi, npwx, hpsi, npwx, (0.D0,0.D0), hc, nvecx)",
            "  CALL ZGEMM('C', 'N', nbase, nbase, npw, (1.D0,0.D0), spsi(1,1), npwx, psi(1,1), npwx, (0.D0,0.D0), sc(1,1), nvecx)",
            "  IF (cond) RETURN",
            "  10 RETURN",
            "  CALL stop_clock('cegterg')",
            "  RETURN",
            "END SUBROUTINE cegterg",
            "",
        ]), encoding="utf-8")

        rot = root / "KS_Solvers" / "DENSE" / "rotate_wfc_k.f90"
        rot.write_text("\n".join([
            "SUBROUTINE rotate_wfc_k(overlap)",
            "  CALL ZGEMM('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, aux, kdmx, (0.D0,0.D0), hc, nstart)",
            "  IF ( overlap ) THEN",
            "     CALL s_psi_ptr(npwx, npw, nstart, psi, aux)",
            "     CALL ZGEMM('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, aux, kdmx, (0.D0,0.D0), sc, nstart)",
            "  ELSE",
            "     CALL ZGEMM('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, psi, kdmx, (0.D0,0.D0), sc, nstart)",
            "  END IF",
            "  CALL ZGEMM('N','N', kdim, nbnd, my_n, (1.D0,0.D0), psi, kdmx, vc, nstart, (0.D0,0.D0), aux, kdmx)",
            "END SUBROUTINE rotate_wfc_k",
            "",
        ]), encoding="utf-8")

        subprocess.run([sys.executable, str(script), str(root)], check=True)
        first = (add_v.read_text(), bec.read_text(), ceg.read_text(), rot.read_text())

        assert "qecann_add_vuspsi_k" in first[0]
        assert "qecann_calbec_k" in first[1]
        assert "CALL qzgmm(" in first[2]
        assert "CALL ZGEMM('C', 'N', nbase, nbase, npw, (1.D0,0.D0), spsi(1,1)" in first[2]
        assert first[2].count("CALL qzeth(1.0d0)") >= 4, f"Missing qzeth resets:\n{first[2]}"
        assert "CALL qzgmm('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, aux, kdmx, (0.D0,0.D0), hc" in first[3]
        assert "CALL ZGEMM('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, aux, kdmx, (0.D0,0.D0), sc" in first[3]
        assert "CALL qzgmm('C','N', nstart, my_n, kdim, (1.D0,0.D0), psi, kdmx, psi, kdmx, (0.D0,0.D0), sc" in first[3]

        subprocess.run([sys.executable, str(script), str(root)], check=True)
        second = (add_v.read_text(), bec.read_text(), ceg.read_text(), rot.read_text())
        assert first == second, "patch_qe_zgemm.py is not idempotent!"
        print("OK: patch_qe_zgemm.py (incl. rotate_wfc_k) mock & idempotency checks passed.")


if __name__ == "__main__":
    check_patch_file()
    check_patch_zgemm_idempotent()
