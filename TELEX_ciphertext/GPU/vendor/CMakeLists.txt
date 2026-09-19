add_subdirectory(phantom/src)
add_library(Phantom::Phantom ALIAS Phantom)
target_include_directories(Phantom PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/phantom/include")
target_compile_definitions(Phantom PUBLIC PHANTOM_USE_CUDA_PTX)
target_compile_options(Phantom PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>")
target_link_libraries(Phantom PUBLIC CUDA::cudart)
set_target_properties(Phantom PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

set(BOOT "${CMAKE_CURRENT_SOURCE_DIR}/bootstrap")
set(COMMON "${BOOT}/bootstrapping/common")
add_library(telex_phantom_bootstrap STATIC
  "${BOOT}/ckks_evaluator_parallel.cu"
  "${BOOT}/bootstrapping/Bootstrapper.cu"
  "${BOOT}/bootstrapping/ModularReducer.cu"
  "${COMMON}/Choosemax.cu" "${COMMON}/MinicompFunc.cu"
  "${COMMON}/MinicompRemez.cu" "${COMMON}/Point.cu"
  "${COMMON}/PolyUpdate.cu" "${COMMON}/Polynomial.cu"
  "${COMMON}/Remez.cu" "${COMMON}/RemezApp.cu" "${COMMON}/func.cu")
add_library(Phantom::Bootstrap ALIAS telex_phantom_bootstrap)
target_include_directories(telex_phantom_bootstrap PUBLIC
  "${BOOT}" "${BOOT}/bootstrapping" "${COMMON}")
target_compile_options(telex_phantom_bootstrap PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>")
find_library(NTL_LIBRARY ntl REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
target_link_libraries(telex_phantom_bootstrap PUBLIC Phantom::Phantom Threads::Threads "${NTL_LIBRARY}" "${GMP_LIBRARY}")
set_target_properties(telex_phantom_bootstrap PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
