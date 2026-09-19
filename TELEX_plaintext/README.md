# Plaintext latent transfer

Core CODI latent recurrence, residual latent adapters, HP/L2C objectives, candidate
scoring, and the frozen HP/L2C selector. Six post-projection server states condition
each client. Server prefix padding remains masked throughout recurrence.

```bash
python -m pip install -r requirements.txt
python smoke.py
```

The CPU smoke uses small random Llama models and exercises six-step server inference,
client training/backpropagation, candidate scoring, and label-blind selector replay.
It is a functional test, not an accuracy result.

With the separately distributed client weights and a latent cache:

```bash
python evaluate.py --bundle /path/to/llama_clients \
  --base-model /path/to/Llama-3.2-1B-Instruct \
  --cache /path/to/cache.pt --device cuda --limit 1
```

The bundle contains `hp/`, `l2c/`, and `selector.json`; each branch contains
`inference_config.json`, `interlat_adapter.pt`, and its PEFT `base_model/` directory.
The cache contains `question`, `answer`, and `teacher_latents_post_prj` of shape
`[samples, 6, 3072]`. Omit `--limit` for full evaluation. The selector is never
refit on evaluation labels.

To export that cache from JSON rows with `question`, `answer`, and optional `cot`:

```bash
python server.py --checkpoint /path/to/SIM_COT-LLaMA3-CODI-3B \
  --base-config /path/to/Llama-3.2-3B-Instruct \
  --data /path/to/questions.json --output results/cache.pt --device cuda
```

Weights and datasets are not included. The original model and dataset licenses apply.
