# GPU ciphertext experiment

## 1. Requirements and installation

Requires CMake 3.22+, CUDA 11.8+, NTL and GMP; PhantomFHE is bundled. Target runs require high-memory GPUs and substantial host RAM.

```bash
sudo apt install cmake g++ libntl-dev libgmp-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTELEX_CUDA_ARCHITECTURES=90
cmake --build build -j4
```

Use your GPU architecture, `CUDACXX=/path/to/nvcc` if needed, and `-DTELEX_USE_GOLD=ON` for GNU gold.

## 2. How to run

```bash
./build/bin/telex_gpu_e2e --profile target --layers 28 --steps 5 --threads 2 --device 0 --helpers 1,2
```
This runs 28 layers × 5 steps with Llama-3.2-3B dimensions. GPU 0 executes the transformer stages; GPUs 1 and 2 execute bootstrap and prepare plaintexts.

```bash
TELEX_BOOTSTRAP_KEY_STORAGE=host ./build/bin/telex_gpu_e2e --profile target --layers 28 --steps 5 --threads 2
```
This runs the same 28 layers × 5 steps on one GPU with host-backed evaluation keys.

Synthetic weights use public output/down scaling `1/layers`; every layer is computed. KV tails default to ciphertext-preserving host paging; timing excludes setup/validation and includes all key/KV transfers.

### Quick test

```bash
./build/bin/telex_gpu_e2e --profile small --layers 1 --steps 5 --threads 2
```
One layer × 5 steps with exact plaintext checks at reduced, non-secure correctness parameters.
