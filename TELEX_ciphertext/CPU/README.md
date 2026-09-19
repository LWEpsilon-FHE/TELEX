# 1. Requirements and installation

For Linux, install CMake 3.21+, C++17, OpenMP, NTL and GMP; SEAL is bundled.
The target run requires approximately 512 GiB RAM and can take days.

```sh
sudo apt install cmake g++ libntl-dev libgmp-dev pkg-config
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

# 2. How to run

```sh
./build/telex_cpu --profile target --layers 28 --steps 5 --threads 24
```

Runs **28 connected layers × 5 steps** at Llama-3.2-3B dimensions with real
bootstrapping and per-layer KV tails. Synthetic weights/prefix are shared,
output/down weights use `1/layers` scaling, and online time includes encoding.

### Quick test

```sh
./build/telex_cpu --profile small --layers 1 --steps 5 --threads 2
```
Runs **1 layer × 5 steps** with exact plaintext checks; needs approximately
16 GiB RAM. The small profile is correctness-only, not for deployment.
