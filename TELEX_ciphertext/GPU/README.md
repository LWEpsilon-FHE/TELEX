# GPU ciphertext algorithms

Requires CMake 3.22+, CUDA 11.8+, a CUDA GPU, NTL and GMP. Phantom and the
classic bootstrap dependency are included under their original licenses.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTELEX_CUDA_ARCHITECTURES=90
cmake --build build -j4
./build/bin/telex_gpu_demo
TELEX_GPU_THREADS=4 ./build/bin/telex_gpu_demo
ctest --test-dir build --output-on-failure
```

Set the CUDA architecture for your GPU. Use `CUDACXX=/path/to/nvcc` if CUDA
is not on PATH; `-DTELEX_USE_GOLD=ON` selects GNU gold when needed.
The small encrypted example checks fused gate/up baby-rotation reuse and both
BSGS layouts against direct plaintext multiplication. It needs no model weights.

```bash
TELEX_BOOTSTRAP_KEY_STORAGE=host ./build/bin/telex_gpu_demo
./build/bin/key_storage_test --bootstrap
```

`TELEX_BOOTSTRAP_KEY_STORAGE=device` (default) keeps evaluation keys on GPU.
`host` stores generated rotation/relinearization keys in CPU RAM and stages
one active key per consumer on its CUDA stream; it does not regenerate keys
or decrypt ciphertexts. It also applies to local and auxiliary-GPU bootstrap
key generation. Bootstrap LT coefficient vectors are already host-resident.
Context, ciphertexts, active key replicas and arithmetic scratch still require
GPU memory. Host mode includes key transfer/wait costs and is not the original
resident-cache timing result; it does not by itself establish full-model
single-GPU memory feasibility.

The optional `--bootstrap` check uses `N=65536`, about 70 GiB host RAM and
one GPU. A measured run stored 59.06 GiB of keys on host, used a 2.71 GiB
GPU allocator peak, and refreshed all 32768 slots with maximum error
`1.05e-4`. This tests one bootstrap, not a full model run.

Core APIs in `include/telex/` cover fused projections, cache/vector attention,
scaled nonlinear functions, encrypted CODI projection, and connected decode.
`LocalBootstrapExecutor` uses the application GPU; `MultiGpuBootstrapExecutor`
uses selected helper GPUs. Exported float32 weights are loaded by
`experiment::FixedFloat32ModelLoader` from the separate ciphertext archive.
