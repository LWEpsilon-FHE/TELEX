# GPU ciphertext experiment

## 1. Requirements and installation

For Linux, install CMake 3.22+, CUDA 11.8+, NTL, GMP and PhantomFHE.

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
This run includes **28 layers x 5 steps** for the server model Llama3.2-3B with latent reasoning. If you have more than 3 GPUs, you can use this command to speed up reproduction by using auxiliary GPUs for data storage, avoiding data transmission between host and GPU memory; computation runs only on the first GPU.

```bash
TELEX_BOOTSTRAP_KEY_STORAGE=host ./build/bin/telex_gpu_e2e --profile target --layers 28 --steps 5 --threads 2
```
Optionally, this run includes **28 layers x 5 steps** with host memory and 1 GPU.

### Quick test

```bash
./build/bin/telex_gpu_e2e --profile small --layers 1 --steps 5 --threads 2
```
This is a quick test including 1 layer x 5 steps.
