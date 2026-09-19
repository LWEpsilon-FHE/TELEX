add_library(telex_core STATIC
  types.cpp
  matrix/batch_vector_encode_encrypt.cpp
  matrix/ciphertext_vector_ops.cpp
  matrix/RotateMerge.cpp
  matrix/VecMatrixMult.cpp
  matrix/VecMatrixMultCache.cpp
  attention/decode_attention.cpp
  nonlinear/softmax.cpp
  nonlinear/RMSNorm.cpp
  nonlinear/chebyshev.cpp
  nonlinear/silu.cpp
  layer/bootstrap_adapter.cpp
  layer/decode_preprocessing.cpp
  layer/decode.cpp

)
add_library(TELEX::core ALIAS telex_core)

target_compile_features(telex_core PUBLIC cxx_std_17)

target_include_directories(telex_core
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)

target_link_libraries(telex_core
  PUBLIC
    HE::core
  PRIVATE
    OpenMP::OpenMP_CXX
)
