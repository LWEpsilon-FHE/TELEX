# Plaintext latent transfer

## 1. Requirements and installation

Python 3.10+ and a CUDA GPU for full-model training; weights and data are separate.

```bash
python -m pip install -r requirements.txt
```

## 2. How to run

CPU smoke: `python smoke.py`. Training below uses independently initialized branches
and the main objectives; it does not recreate historical checkpoint selection.
Prepare disjoint `train.json`, `dev.json`, `test.json` arrays (`question`, `answer`, `cot`).

```bash
for split in train dev test; do
  python server.py --checkpoint /path/to/SIM_COT-LLaMA3-CODI-3B \
    --base-config /path/to/Llama-3.2-3B-Instruct --data /path/to/$split.json \
    --output results/$split.pt --device cuda
done
python training.py --branch l2c --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache results/train.pt --output results/clients/l2c --epochs 1 --device cuda
python training.py --branch hp --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache results/train.pt --output results/clients/hp --epochs 1 --device cuda
python fit_selector.py --bundle results/clients --base-model /path/to/Llama-3.2-1B-Instruct \
  --dev-cache results/dev.pt --device cuda
python evaluate.py --bundle results/clients --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache results/test.pt --device cuda
```

To evaluate released weights, use the extracted client bundle in `evaluate.py`;
keep its selector frozen and skip training/calibration.

## 3. Parameters

- Defaults: batch 4 × accumulation 4, AdamW LR `2e-5`, decay `0.01`, 3% cosine warmup;
  LoRA rank/alpha/dropout `16/32/0.05`, seeds L2C/HP `67/11`.
- `--init-checkpoint /path/to/bundle/l2c` (or `hp`) continues a saved branch.
- HP freezes its decoder; `--train-decoder` enables decoder LoRA updates.
- `--gradient-checkpointing` reduces memory; `--max-updates` limits training.
- Selector: development-only 2500-row fit, remaining rows for calibration.
- Cache: `question`, `answer`, `cot`, `teacher_latents_post_prj` `[samples,6,3072]`.
- Evaluation: `--limit 1` runs one example.
