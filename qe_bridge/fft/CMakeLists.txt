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

add_library(qecann_vloc SHARED qecann_vloc.cpp)
target_include_directories(qecann_vloc PRIVATE "${ASCEND_ROOT}/include")
target_link_directories(qecann_vloc PRIVATE "${ASCEND_ROOT}/lib64")
target_link_libraries(qecann_vloc PRIVATE
    ascendcl
    nnopbase
    opapi
    OpenMP::OpenMP_CXX
)
target_compile_options(qecann_vloc PRIVATE -O3 -fPIC)
set_target_properties(qecann_vloc PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    BUILD_RPATH "${ASCEND_ROOT}/lib64"
    INSTALL_RPATH "${ASCEND_ROOT}/lib64"
)
