cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED HINTS $ENV{ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

project(qecann_d3 LANGUAGES ASC CXX)

if((NOT DEFINED NPU_ARCH OR "${NPU_ARCH}" STREQUAL "") AND DEFINED ENV{NPU_ARCH} AND NOT "$ENV{NPU_ARCH}" STREQUAL "")
    set(NPU_ARCH "$ENV{NPU_ARCH}" CACHE STRING "AscendC --npu-arch" FORCE)
endif()
if(NOT DEFINED NPU_ARCH OR "${NPU_ARCH}" STREQUAL "")
    set(NPU_ARCH "dav-2201" CACHE STRING "AscendC --npu-arch")
endif()

message(STATUS "qecann_d3 NPU_ARCH='${NPU_ARCH}'")

add_library(qecann_d3 SHARED
    qecann_d3.asc
)

set_target_properties(qecann_d3 PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "qecann_d3"
)

target_compile_options(qecann_d3 PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
    -O2
    -lineinfo
    "-gdwarf-4"
)
