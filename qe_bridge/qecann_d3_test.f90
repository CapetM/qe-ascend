program qecann_d3_test
  use, intrinsic :: iso_c_binding
  implicit none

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

    subroutine qecann_d3_finalize() bind(C, name="qecann_d3_finalize")
    end subroutine qecann_d3_finalize
  end interface

  integer(c_int32_t), parameter :: n = 4
  real(c_float) :: dx(n), dy(n), dz(n), c6(n), c8(n), r0(n)
  real(c_float) :: fx(n), fy(n), fz(n)
  real(c_double) :: e6, e8, r2, r6, r8, sr6, sr8, damp6, damp8, ref_e6, ref_e8
  real(c_float), parameter :: s6 = 1.0_c_float, s8 = 0.722_c_float
  real(c_float), parameter :: rs6 = 1.217_c_float, rs8 = 1.0_c_float
  integer(c_int) :: rc, i

  dx = [2.7_c_float, 3.2_c_float, 4.1_c_float, 5.5_c_float]
  dy = [0.5_c_float, 1.1_c_float, 0.2_c_float, 1.0_c_float]
  dz = [0.1_c_float, 0.4_c_float, 3.3_c_float, 2.0_c_float]
  c6 = [20.0_c_float, 22.0_c_float, 18.0_c_float, 25.0_c_float]
  c8 = [500.0_c_float, 550.0_c_float, 420.0_c_float, 600.0_c_float]
  r0 = [5.5_c_float, 5.5_c_float, 5.5_c_float, 5.5_c_float]

  rc = qecann_d3_zero_2body(n, dx, dy, dz, c6, c8, r0, &
      s6, s8, rs6, rs8, e6, e8, fx, fy, fz)

  ref_e6 = 0.0_c_double
  ref_e8 = 0.0_c_double
  do i = 1, n
    r2 = dble(dx(i))**2 + dble(dy(i))**2 + dble(dz(i))**2
    r6 = r2**3
    r8 = r6 * r2
    sr6 = (dble(rs6) * dble(r0(i)) / sqrt(r2))**14
    sr8 = (dble(rs8) * dble(r0(i)) / sqrt(r2))**16
    damp6 = 1.0_c_double / (1.0_c_double + 6.0_c_double * sr6)
    damp8 = 1.0_c_double / (1.0_c_double + 6.0_c_double * sr8)
    ref_e6 = ref_e6 - dble(s6) * dble(c6(i)) / r6 * damp6
    ref_e8 = ref_e8 - dble(s8) * dble(c8(i)) / r8 * damp8
  end do

  write(*,'(A,I0)') 'rc = ', rc
  write(*,'(A,ES18.10,A,ES18.10,A,ES10.2)') 'E6: NPU=', e6, '  REF=', ref_e6, '  diff=', abs(e6 - ref_e6)
  write(*,'(A,ES18.10,A,ES18.10,A,ES10.2)') 'E8: NPU=', e8, '  REF=', ref_e8, '  diff=', abs(e8 - ref_e8)
  write(*,'(A,4ES13.5)') 'fx: ', fx
  call qecann_d3_finalize()
end program qecann_d3_test
