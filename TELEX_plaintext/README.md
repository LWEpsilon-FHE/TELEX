# Plaintext latent transfer

## 1. Requirements and installation

Python 3.10+, PyTorch, Transformers, Datasets, and a CUDA GPU.

```bash
python -m pip install -r requirements.txt
```

## 2. How to run

Download and prepare ID [GSM8K-Aug](https://huggingface.co/datasets/zen-E/GSM8k-Aug)
train/dev/test and OOD [GSM-Hard](https://huggingface.co/datasets/reasoning-machines/gsm-hard),
[MultiArith](https://huggingface.co/datasets/ChilleD/MultiArith), and
[SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP) evaluation sets.

```bash
python prepare_data.py --output results/data
```

Export server latents for the training, development, ID test, and OOD datasets.

```bash
for split in train dev gsm8k_test gsm_hard_test multiarith_test svamp_test; do
  python server.py --checkpoint /path/to/SIM_COT-LLaMA3-CODI-3B \
    --base-config /path/to/Llama-3.2-3B-Instruct --data results/data/$split.json \
    --output results/cache/$split.pt --device cuda
done
```

Train the L2C and HP clients.

```bash
python training.py --branch l2c --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache results/cache/train.pt --output results/clients/l2c --epochs 1 --device cuda
python training.py --branch hp --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache results/cache/train.pt --output results/clients/hp --epochs 1 --device cuda
```

Fit and calibrate the selector on the development set.

```bash
python fit_selector.py --bundle results/clients --base-model /path/to/Llama-3.2-1B-Instruct \
  --dev-cache results/cache/dev.pt --device cuda
```

Evaluate ID and OOD accuracy using the clients and the frozen selector.

```bash
for dataset in gsm8k gsm_hard multiarith svamp; do
  python evaluate.py --bundle results/clients --base-model /path/to/Llama-3.2-1B-Instruct \
    --cache results/cache/${dataset}_test.pt --device cuda \
    --output results/evaluation/$dataset.json
done
```
