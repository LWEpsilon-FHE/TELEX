# GPU ciphertext experiment

## 1. Requirements and installation

Requires CMake 3.22+, CUDA 11.8+, a CUDA GPU, NTL and GMP; Phantom is bundled.

```bash
sudo apt install cmake g++ libntl-dev libgmp-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTELEX_CUDA_ARCHITECTURES=90
cmake --build build -j4
```

Use your GPU architecture, `CUDACXX=/path/to/nvcc` if needed, and `-DTELEX_USE_GOLD=ON` for GNU gold.

## 2. How to run

```bash
./build/bin/telex_gpu_e2e --profile target --layers 1 --steps 6 --threads 2 --device 0 --helpers 1,2
TELEX_BOOTSTRAP_KEY_STORAGE=host ./build/bin/telex_gpu_e2e --profile target --layers 1 --steps 6 --threads 2
./build/bin/telex_gpu_e2e --profile small --layers 1 --steps 6 --threads 2
ctest --test-dir build --output-on-failure
```

## 3. Parameters

- `--profile target`: LLaMA-3.2-3B shapes, repeating synthetic BSGS weights, setup-preencoded projections; requires high-memory GPUs.
- `--profile small`: every stage and real bootstrap at reduced, non-secure correctness parameters; exact plaintext checks and online encoding. Add `--preencode` to check setup encoding too.
- `--layers 1 --steps 1..6`: one transformer layer with connected encrypted hidden states and persistent KV tails, not a 28-layer run.
- `--threads 1|2|4`, `--device N`, `--helpers 1,2`: application workers/device and optional bootstrap GPUs.
- `TELEX_BOOTSTRAP_KEY_STORAGE=host|device`: host RAM or GPU evaluation keys; defaults to host without helpers and device with helpers. Active ciphertexts/scratch remain on GPU.

Both target modes exclude setup/validation; execution time includes host key transfers or auxiliary-GPU communication. Host mode is slower and still requires substantial GPU/host memory.
