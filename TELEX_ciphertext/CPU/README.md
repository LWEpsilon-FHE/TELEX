# 1. Requirements and installation

Linux, CMake 3.21+, C++17, OpenMP, NTL and GMP. Target profile: approximately
512 GiB RAM; small profile: 16 GiB RAM. SEAL is bundled.

```sh
sudo apt install cmake g++ libntl-dev libgmp-dev pkg-config
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

# 2. How to run

```sh
./build/telex_cpu --profile target --layers 1 --steps 6 --threads 24
```

Runs connected **1 layer × 6 steps** with synthetic weights, encrypted KV tails
and real bootstrapping. Online time includes encoding; setup and plaintext
verification are excluded.

# 3. Parameters

- `--profile target`: N=65536, batch=256, hidden=3072; default.
- `--profile small`: N=4096, batch=16, hidden=256; correctness-only parameters,
  with exact plaintext comparison after every step, not a secure deployment.
- `--layers 1`: one recurrent layer; other layer counts are not supported.
- `--steps 6`: number of connected decoding steps; default 6.
- `--threads 24`: OpenMP workers; reduce for lower memory use.

```sh
./build/telex_cpu --profile small --layers 1 --steps 6 --threads 2
```
