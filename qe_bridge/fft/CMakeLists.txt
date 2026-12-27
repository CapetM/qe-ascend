cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED HINTS $ENV{ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

project(qecann_fft LANGUAGES ASC CXX)

if((NOT DEFINED NPU_ARCH OR "${NPU_ARCH}" STREQUAL "") AND DEFINED ENV{NPU_ARCH} AND NOT "$ENV{NPU_ARCH}" STREQUAL "")
    set(NPU_ARCH "$ENV{NPU_ARCH}" CACHE STRING "AscendC --npu-arch" FORCE)
endif()
if(NOT DEFINED NPU_ARCH OR "${NPU_ARCH}" STREQUAL "")
    set(NPU_ARCH "dav-2201" CACHE STRING "AscendC --npu-arch")
endif()

add_library(qecann_fft SHARED qecann_fft.asc)
set_target_properties(qecann_fft PROPERTIES POSITION_INDEPENDENT_CODE ON OUTPUT_NAME "qecann_fft")
target_compile_options(qecann_fft PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
    -O2
    -lineinfo
    "-gdwarf-4"
)
