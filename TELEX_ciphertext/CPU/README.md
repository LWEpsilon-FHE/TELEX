# 1. Requirements and installation

For Linux, install CMake 3.21+, C++17, OpenMP, NTL, GMP, and SEAL

```sh
sudo apt install cmake g++ libntl-dev libgmp-dev pkg-config
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

# 2. How to run

```sh
./build/telex_cpu --profile target --layers 28 --steps 5 --threads 24
```

Runs **28 layers × 5 steps** for the server model Llama-3.2-3B latent reasoning model

### Quick test

```sh
./build/telex_cpu --profile small --layers 1 --steps 5 --threads 2
```
Runs **1 layer × 5 steps** for a quick test.
