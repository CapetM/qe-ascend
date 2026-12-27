#!/usr/bin/env python3
"""Patch QE 7.3.1 dft-d3/core.f90 (pbcedisp version==3) to offload 2-body DFT-D3 to libqecann_d3.so."""
from pathlib import Path
import shutil

QE_ROOT = Path("/mnt/workspace/qe_ascend/q-e")
CORE_F90 = QE_ROOT / "dft-d3" / "core.f90"
CORE_BAK = QE_ROOT / "dft-d3" / "core.f90.bak"
MAKE_INC = QE_ROOT / "make.inc"
MAKE_BAK = QE_ROOT / "make.inc.bak"
BRIDGE_LIB_DIR = "/mnt/workspace/qe_ascend/qe_bridge/build"

if not CORE_BAK.exists():
    shutil.copy2(CORE_F90, CORE_BAK)
    print(f"Backed up {CORE_F90} -> {CORE_BAK}")

src = CORE_BAK.read_text(encoding="utf-8")

# 1. Inject iso_c_binding interface and helper locals into pbcedisp
old_header = """    USE mp_images,    ONLY : me_image , nproc_image, intra_image_comm
    USE mp,           ONLY : mp_sum
    integer :: mykey, na_s, na_e"""

new_header = """    use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_float, c_double
    USE mp_images,    ONLY : me_image , nproc_image, intra_image_comm
    USE mp,           ONLY : mp_sum
    interface
      function qecann_d3_zero_2body(n_pairs, dx, dy, dz, c6, c8, r0, &
          s6, s8, sr6, sr8, out_e6, out_e8, out_fx, out_fy, out_fz) &
          bind(C, name="qecann_d3_zero_2body") result(rc)
        import :: c_int, c_int32_t, c_float, c_double
        integer(c_int32_t), value :: n_pairs
        real(c_float), intent(in) :: dx(*), dy(*), dz(*), c6(*), c8(*), r0(*)
        real(c_float), value :: s6, s8, sr6, sr8
        real(c_double), intent(out) :: out_e6, out_e8
        real(c_float), intent(out) :: out_fx(*), out_fy(*), out_fz(*)
        integer(c_int) :: rc
      end function qecann_d3_zero_2body
    end interface
    integer :: mykey, na_s, na_e
    integer(c_int32_t) :: qec_np, qec_cap, qec_rc
    real(c_float), allocatable :: qec_dx(:), qec_dy(:), qec_dz(:)
    real(c_float), allocatable :: qec_c6(:), qec_c8(:), qec_r0(:)
    real(c_float), allocatable :: qec_fx(:), qec_fy(:), qec_fz(:)
    real(c_float), allocatable :: qec_tmp(:)
    real(c_double) :: qec_e6, qec_e8"""

assert old_header in src, "Could not find pbcedisp header!"
src = src.replace(old_header, new_header, 1)

# 2. Replace the version==3 / version==5 block body with Ascend 910C offload for version==3
old_block = """    else if ((version.eq.3).or.(version.eq.5)) then
      ! DFT-D3(zero-damping)

      call pbcncoord(n,rcov,iz,xyz,cn,lat,rep_cn,crit_cn)"""

new_block = """    else if ((version.eq.3).or.(version.eq.5)) then
      ! DFT-D3(zero-damping) -> Ascend 910C offload for version==3
      call pbcncoord(n,rcov,iz,xyz,cn,lat,rep_cn,crit_cn)
      if (version.eq.3) then
        qec_np = 0_c_int32_t
        qec_cap = 4096_c_int32_t
        allocate(qec_dx(qec_cap), qec_dy(qec_cap), qec_dz(qec_cap))
        allocate(qec_c6(qec_cap), qec_c8(qec_cap), qec_r0(qec_cap))
        do iat=na_s,min(na_e,n-1)
          do jat=iat+1,n
            call getc6(maxc,max_elem,c6ab,mxc,iz(iat),iz(jat),cn(iat),cn(jat),c6)
            if (.not.noabc) then
              ij=lin(jat,iat)
              cc6ab(ij)=sqrt(c6)
            end if
            c8 = 3.0d0*r2r4(iz(iat))*r2r4(iz(jat))*c6
            R0 = r0ab(iz(jat),iz(iat))
            do taux=-rep_vdw(1),rep_vdw(1)
              do tauy=-rep_vdw(2),rep_vdw(2)
                do tauz=-rep_vdw(3),rep_vdw(3)
                  tau=taux*lat(:,1)+tauy*lat(:,2)+tauz*lat(:,3)
                  dx=xyz(1,iat)-xyz(1,jat)+tau(1)
                  dy=xyz(2,iat)-xyz(2,jat)+tau(2)
                  dz=xyz(3,iat)-xyz(3,jat)+tau(3)
                  r2=dx*dx+dy*dy+dz*dz
                  if (r2.gt.rthr) cycle
                  qec_np = qec_np + 1_c_int32_t
                  if (qec_np .gt. qec_cap) then
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_dx; call move_alloc(qec_tmp,qec_dx)
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_dy; call move_alloc(qec_tmp,qec_dy)
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_dz; call move_alloc(qec_tmp,qec_dz)
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_c6; call move_alloc(qec_tmp,qec_c6)
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_c8; call move_alloc(qec_tmp,qec_c8)
                    allocate(qec_tmp(qec_cap*2))
                    qec_tmp(1:qec_cap)=qec_r0; call move_alloc(qec_tmp,qec_r0)
                    qec_cap = qec_cap * 2_c_int32_t
                  end if
                  qec_dx(qec_np)=real(dx,c_float)
                  qec_dy(qec_np)=real(dy,c_float)
                  qec_dz(qec_np)=real(dz,c_float)
                  qec_c6(qec_np)=real(c6,c_float)
                  qec_c8(qec_np)=real(c8,c_float)
                  qec_r0(qec_np)=real(R0,c_float)
                end do
              end do
            end do
          end do
        end do
        do iat=na_s,na_e
          jat=iat
          call getc6(maxc,max_elem,c6ab,mxc,iz(iat),iz(jat),cn(iat),cn(jat),c6)
          if (.not.noabc) then
            ij=lin(jat,iat)
            cc6ab(ij)=sqrt(c6)
          end if
          c8 = 3.0d0*r2r4(iz(iat))*r2r4(iz(jat))*c6
          R0 = r0ab(iz(jat),iz(iat))
          do taux=-rep_vdw(1),rep_vdw(1)
            do tauy=-rep_vdw(2),rep_vdw(2)
              do tauz=-rep_vdw(3),rep_vdw(3)
                if (taux.eq.0 .and. tauy.eq.0 .and. tauz.eq.0) cycle
                tau=taux*lat(:,1)+tauy*lat(:,2)+tauz*lat(:,3)
                dx=tau(1); dy=tau(2); dz=tau(3)
                r2=dx*dx+dy*dy+dz*dz
                if (r2.gt.rthr) cycle
                qec_np = qec_np + 1_c_int32_t
                if (qec_np .gt. qec_cap) then
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_dx; call move_alloc(qec_tmp,qec_dx)
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_dy; call move_alloc(qec_tmp,qec_dy)
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_dz; call move_alloc(qec_tmp,qec_dz)
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_c6; call move_alloc(qec_tmp,qec_c6)
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_c8; call move_alloc(qec_tmp,qec_c8)
                  allocate(qec_tmp(qec_cap*2))
                  qec_tmp(1:qec_cap)=qec_r0; call move_alloc(qec_tmp,qec_r0)
                  qec_cap = qec_cap * 2_c_int32_t
                end if
                qec_dx(qec_np)=real(dx,c_float)
                qec_dy(qec_np)=real(dy,c_float)
                qec_dz(qec_np)=real(dz,c_float)
                qec_c6(qec_np)=real(0.5d0*c6,c_float)
                qec_c8(qec_np)=real(0.5d0*c8,c_float)
                qec_r0(qec_np)=real(R0,c_float)
                counter=counter+1
              end do
            end do
          end do
        end do
        allocate(qec_fx(max(1_c_int32_t,qec_np)), qec_fy(max(1_c_int32_t,qec_np)), qec_fz(max(1_c_int32_t,qec_np)))
        qec_e6 = 0.0_c_double
        qec_e8 = 0.0_c_double
        qec_rc = qecann_d3_zero_2body(qec_np, qec_dx, qec_dy, qec_dz, &
            qec_c6, qec_c8, qec_r0, 1.0_c_float, 1.0_c_float, &
            real(rs6,c_float), real(rs8,c_float), qec_e6, qec_e8, &
            qec_fx, qec_fy, qec_fz)
        if (qec_rc .ne. 0_c_int) then
          write(*,*) '[QECANN-D3] ERROR rc=', qec_rc
          stop 1
        end if
        e6 = -dble(qec_e6)
        e8 = -dble(qec_e8)
        deallocate(qec_dx,qec_dy,qec_dz,qec_c6,qec_c8,qec_r0,qec_fx,qec_fy,qec_fz)
      else"""

assert old_block in src, "Could not find version==3 block!"
src = src.replace(old_block, new_block, 1)

end_marker = """      ! write(*,*)'counter(edisp): ',counter
    else if((version.eq.4).or.(version.eq.6)) then"""
new_end_marker = """      ! write(*,*)'counter(edisp): ',counter
      end if
    else if((version.eq.4).or.(version.eq.6)) then"""

assert end_marker in src, "Could not find version==3 end marker!"
src = src.replace(end_marker, new_end_marker, 1)

CORE_F90.write_text(src, encoding="utf-8")
print(f"Patched {CORE_F90}")

# 3. Ensure make.inc links libqecann_d3.so with rpath
if not MAKE_BAK.exists():
    shutil.copy2(MAKE_INC, MAKE_BAK)
mk = MAKE_BAK.read_text(encoding="utf-8")
flag = f"-L{BRIDGE_LIB_DIR} -Wl,-rpath,{BRIDGE_LIB_DIR} -lqecann_d3"
if "lqecann_d3" not in mk:
    lines = mk.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("LD_LIBS"):
            lines[i] = ln + f" {flag}"
            break
    MAKE_INC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Patched {MAKE_INC} with {flag}")
else:
    print(f"{MAKE_INC} already links libqecann_d3")
