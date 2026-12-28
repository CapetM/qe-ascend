cmake_minimum_required(VERSION 3.16)
project(qecann_vloc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_ROOT "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_INSTALL_PATH} AND NOT "$ENV{ASCEND_INSTALL_PATH}" STREQUAL "")
    set(ASCEND_ROOT "$ENV{ASCEND_INSTALL_PATH}")
else()
    set(ASCEND_ROOT "/usr/local/Ascend/ascend-toolkit/latest")
endif()

find_program(BISHENG_COMPILER bisheng
    HINTS "${ASCEND_ROOT}/compiler/ccec_compiler/bin" "$ENV{ASCEND_HOME_PATH}/compiler/ccec_compiler/bin"
)

add_library(qecann_vloc SHARED qecann_vloc.cpp)
target_include_directories(qecann_vloc PRIVATE "${ASCEND_ROOT}/include")
target_link_directories(qecann_vloc PRIVATE "${ASCEND_ROOT}/lib64")
target_link_libraries(qecann_vloc PRIVATE
    ascendcl
    nnopbase
    opapi
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
)
target_compile_options(qecann_vloc PRIVATE -O3 -fPIC)
set_target_properties(qecann_vloc PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "${ASCEND_ROOT}/lib64;\$ORIGIN"
    INSTALL_RPATH "${ASCEND_ROOT}/lib64;\$ORIGIN"
)

set(QECANN_NPU_ARCH "dav-2201" CACHE STRING "Target NPU architecture for bisheng (e.g. dav-2201 for Ascend 910C)")
if(BISHENG_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/qecann_scatter.asc")
    set(SCATTER_LIB "${CMAKE_CURRENT_BINARY_DIR}/libqecann_scatter.so")
    add_custom_command(
        OUTPUT "${SCATTER_LIB}"
        COMMAND "${BISHENG_COMPILER}" -O3 -shared -fPIC -x asc "--npu-arch=${QECANN_NPU_ARCH}"
            "${CMAKE_CURRENT_SOURCE_DIR}/qecann_scatter.asc"
            -o "${SCATTER_LIB}"
            "-I${ASCEND_ROOT}/include" "-L${ASCEND_ROOT}/lib64" -lascendcl
            "-Wl,-rpath,${ASCEND_ROOT}/lib64"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/qecann_scatter.asc"
        COMMENT "Building AscendC fused zero-fill + UB row scatter library (libqecann_scatter.so)"
        VERBATIM
    )
    add_custom_target(qecann_scatter ALL DEPENDS "${SCATTER_LIB}")
    add_dependencies(qecann_vloc qecann_scatter)
else()
    message(WARNING "bisheng not found or qecann_scatter.asc missing; skipping libqecann_scatter.so (runtime will fall back to QECANN_COMPACT=1)")
endif()
