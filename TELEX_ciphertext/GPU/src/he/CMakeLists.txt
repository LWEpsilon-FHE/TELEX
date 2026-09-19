add_library(telex_he_gpu STATIC
  gpu/nonlinear.cpp
  gpu/parameter_contract.cpp
  gpu/runtime.cpp
  gpu/secret_key_io.cpp
  gpu/transfer.cpp
  gpu/parallel/stream.cpp
)
add_library(HE::gpu ALIAS telex_he_gpu)

set_source_files_properties(
  gpu/nonlinear.cpp
  gpu/parameter_contract.cpp
  gpu/runtime.cpp
  gpu/secret_key_io.cpp
  gpu/transfer.cpp
  gpu/parallel/stream.cpp
  PROPERTIES LANGUAGE CUDA)

target_compile_features(telex_he_gpu PUBLIC cxx_std_17)
target_include_directories(telex_he_gpu
  PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>")
target_link_libraries(telex_he_gpu
  PUBLIC Phantom::Phantom CUDA::cudart Threads::Threads)

add_library(telex_he_bootstrap STATIC
  bootstrapping/timing.cpp
  bootstrapping/bootstrapper.cu
  bootstrapping/parallel_bootstrap.cu
)
add_library(HE::bootstrap ALIAS telex_he_bootstrap)
target_compile_features(telex_he_bootstrap PUBLIC cxx_std_17 cuda_std_17)
target_include_directories(telex_he_bootstrap
  PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>")
target_link_libraries(telex_he_bootstrap
  PUBLIC HE::gpu Phantom::Bootstrap CUDA::cudart Threads::Threads)
set_target_properties(telex_he_bootstrap PROPERTIES
  CUDA_ARCHITECTURES "${TELEX_CUDA_ARCHITECTURES}"
  CUDA_SEPARABLE_COMPILATION ON)
