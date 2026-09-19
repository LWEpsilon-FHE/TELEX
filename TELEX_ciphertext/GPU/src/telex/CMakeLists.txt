add_library(telex_foundation STATIC
  types.cpp
  experiment/error_metrics.cpp
  experiment/plaintext_bridge.cpp
  experiment/real_weights.cpp
  layer/decode_benchmark.cpp
  layer/decode_preprocessing.cpp
  nonlinear/chebyshev.cpp
)
add_library(TELEX::foundation ALIAS telex_foundation)

target_compile_features(telex_foundation PUBLIC cxx_std_17)

target_include_directories(telex_foundation
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)

add_library(telex_gpu_nonlinear STATIC
  nonlinear/RMSNorm.cpp
  nonlinear/silu.cpp
  nonlinear/softmax.cpp
  nonlinear/gelu.cpp
  nonlinear/layernorm.cpp
)
add_library(TELEX::gpu_nonlinear ALIAS telex_gpu_nonlinear)

set_source_files_properties(
  nonlinear/RMSNorm.cpp
  nonlinear/silu.cpp
  nonlinear/softmax.cpp
  nonlinear/gelu.cpp
  nonlinear/layernorm.cpp
  PROPERTIES LANGUAGE CUDA)

target_compile_features(telex_gpu_nonlinear PUBLIC cxx_std_17)
target_include_directories(telex_gpu_nonlinear
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(telex_gpu_nonlinear
  PUBLIC
    TELEX::foundation
    HE::gpu
)

add_library(telex_matrix_gpu STATIC
  matrix/batch_vector_encode_encrypt.cpp
  matrix/ciphertext_vector_ops.cpp
  matrix/RotateMerge.cpp
  matrix/VecMatrixMult.cpp
  matrix/VecMatrixMultCache.cpp
)
add_library(TELEX::matrix_gpu ALIAS telex_matrix_gpu)

set_source_files_properties(
  matrix/batch_vector_encode_encrypt.cpp
  matrix/ciphertext_vector_ops.cpp
  matrix/RotateMerge.cpp
  matrix/VecMatrixMult.cpp
  matrix/VecMatrixMultCache.cpp
  PROPERTIES LANGUAGE CUDA
)

target_compile_features(telex_matrix_gpu PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(telex_matrix_gpu
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(telex_matrix_gpu
  PUBLIC
    telex_foundation
    HE::gpu
)

add_library(telex_gpu_attention STATIC
  attention/decode_attention.cpp
)
add_library(TELEX::gpu_attention ALIAS telex_gpu_attention)

set_source_files_properties(
  attention/decode_attention.cpp
  PROPERTIES LANGUAGE CUDA
)

target_compile_features(telex_gpu_attention PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(telex_gpu_attention
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(telex_gpu_attention
  PUBLIC
    TELEX::matrix_gpu
    TELEX::gpu_nonlinear
)

add_library(telex_bootstrap_adapter STATIC
  layer/bootstrap_adapter.cu
  layer/multi_gpu_bootstrap.cu
)
add_library(TELEX::bootstrap_adapter ALIAS telex_bootstrap_adapter)
target_compile_features(telex_bootstrap_adapter PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(telex_bootstrap_adapter
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(telex_bootstrap_adapter
  PUBLIC
    HE::bootstrap
    TELEX::matrix_gpu
)
set_target_properties(telex_bootstrap_adapter PROPERTIES
  CUDA_ARCHITECTURES "${TELEX_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON)

add_library(telex_gpu_layer STATIC
  layer/single_layer.cpp
  layer/target_model.cpp
  layer/encrypted_bridge.cpp
)
add_library(TELEX::gpu_layer ALIAS telex_gpu_layer)
set_source_files_properties(
  layer/single_layer.cpp
  layer/target_model.cpp
  layer/encrypted_bridge.cpp
  PROPERTIES LANGUAGE CUDA)
target_compile_features(telex_gpu_layer PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(telex_gpu_layer
  PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
)
target_link_libraries(telex_gpu_layer
  PUBLIC
    TELEX::gpu_attention
    TELEX::bootstrap_adapter
)
set_target_properties(telex_gpu_layer PROPERTIES
  CUDA_ARCHITECTURES "${TELEX_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON)
