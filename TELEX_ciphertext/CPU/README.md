# CPU ciphertext core

Requires CMake 3.21+, a C++17 compiler, OpenMP, NTL and GMP. The bundled SEAL
fork is built locally; no model download is needed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
OMP_NUM_THREADS=2 ./build/telex_cpu --smoke
```

The smoke unit encrypts synthetic inputs and checks shape-aware BSGS, shared
QKV/gate-up rotations, normalized SiLU, and cache/vector attention against
plaintext. Its small ring and deep modulus chain are correctness-only parameters,
not secure deployment parameters.

```sh
OMP_NUM_THREADS=2 ./build/telex_cpu --decode-small 6
OMP_NUM_THREADS=24 ./build/telex_cpu --decode 6
```

Both decode modes use real `bootstrap_3`, persist encrypted KV tails, and feed
each layer output into the next step. `--decode-small` uses reduced dimensions
and correctness-only parameters, and checks each recurrent output against an
independent exact plaintext trajectory. `--decode` runs one target-shaped layer for six
steps (`N=65536`, batch 256, hidden 3072); allow roughly 512 GiB RAM and hours.
Reported decode wall time includes online encoding, not the prepared-plaintext
optimal timing protocol. Model-specific CODI post-projection is in the GPU core.
