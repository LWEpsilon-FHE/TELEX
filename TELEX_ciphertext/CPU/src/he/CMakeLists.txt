add_library(he_core STATIC
  bootstrapping/bootstrapper.cpp
  bootstrapping/modular_reducer.cpp
  bootstrapping/parallel_bootstrap.cpp
  bootstrapping/timing.cpp
  bootstrapping/common/choose_max.cpp
  bootstrapping/common/functions.cpp
  bootstrapping/common/minicomp_func.cpp
  bootstrapping/common/minicomp_remez.cpp
  bootstrapping/common/point.cpp
  bootstrapping/common/poly_update.cpp
  bootstrapping/common/polynomial.cpp
  bootstrapping/common/remez.cpp
  bootstrapping/common/remez_app.cpp
  nonlinear/layer_norm.cpp
  nonlinear/softmax.cpp
  timing/plaintext_encode.cpp
)
add_library(HE::core ALIAS he_core)

target_compile_features(he_core PUBLIC cxx_std_17)

target_include_directories(he_core
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
)

target_link_libraries(he_core
  PUBLIC
    PkgConfig::NTL
    SEAL::seal
  PRIVATE
    OpenMP::OpenMP_CXX
    PkgConfig::GMP
    Threads::Threads
)
