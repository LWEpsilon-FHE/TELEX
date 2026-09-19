cmake_minimum_required(VERSION 3.21)
project(telex_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GMP REQUIRED IMPORTED_TARGET gmp)
find_path(NTL_INCLUDE_DIR NTL/ZZ.h REQUIRED)
find_library(NTL_LIBRARY ntl REQUIRED)
add_library(PkgConfig::NTL UNKNOWN IMPORTED)
set_target_properties(PkgConfig::NTL PROPERTIES IMPORTED_LOCATION "${NTL_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${NTL_INCLUDE_DIR}")

foreach(option SEAL_BUILD_DEPS SEAL_USE_MSGSL SEAL_USE_ZLIB SEAL_USE_ZSTD
    SEAL_USE_INTEL_HEXL SEAL_BUILD_EXAMPLES SEAL_BUILD_TESTS SEAL_BUILD_BENCH)
  set(${option} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(thirdparty/SEAL EXCLUDE_FROM_ALL)
add_subdirectory(src/he)
add_subdirectory(src/telex)

add_executable(telex_cpu examples/demo.cpp)
target_link_libraries(telex_cpu PRIVATE TELEX::core OpenMP::OpenMP_CXX)
enable_testing()
add_test(NAME ciphertext_smoke COMMAND telex_cpu --smoke)
set_tests_properties(ciphertext_smoke PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=FALSE")
add_test(NAME encrypted_e2e_small COMMAND telex_cpu --profile small --layers 2 --steps 2 --threads 2)
set_tests_properties(encrypted_e2e_small PROPERTIES RUN_SERIAL TRUE TIMEOUT 900)
