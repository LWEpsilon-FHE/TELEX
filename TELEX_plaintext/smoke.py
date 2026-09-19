import copy
import json
import os

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from core import InterlatActor
from scoring import sequence_scores
from selector import (
    RICH_KEYS,
    fit_selector,
    frozen_scores,
    scores,
    tune_delta_threshold,
)
from server import CodiServer
from training import transfer_loss


def main():
    torch.manual_seed(11)
    torch.set_num_threads(2)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    server = CodiServer(
        LlamaForCausalLM(config),
        nn.Sequential(
            nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 32), nn.LayerNorm(32)
        ),
        bot_id=61,
    ).eval()
    questions = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]])
    latent = server.latents(questions, questions.ne(0).long()).clone()
    assert latent.shape == (2, 6, 32) and torch.isfinite(latent).all()
    client = InterlatActor(
        LlamaForCausalLM(config),
        32,
        63,
        "basic",
        2,
        2,
        6,
        4,
        0,
        0.2,
        True,
        "slot_query",
        0.1,
    )
    ids = torch.tensor(
        [[5, 6, 61] + [63] * 6 + [62, 11, 12], [7, 8, 61] + [63] * 6 + [62, 13, 14]]
    )
    labels = ids.clone()
    labels[:, :10] = -100
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "position_ids": torch.arange(ids.shape[1]).expand_as(ids),
        "labels": labels,
    }
    plain_ids = ids[:, [0, 1, 10, 11]]
    plain_labels = plain_ids.clone()
    plain_labels[:, :2] = -100
    plain_batch = {
        "input_ids": plain_ids,
        "attention_mask": torch.ones_like(plain_ids),
        "position_ids": torch.arange(4).expand_as(plain_ids),
        "labels": plain_labels,
    }
    optimizer = torch.optim.AdamW(
        [p for p in client.parameters() if p.requires_grad], lr=1e-3
    )
    loss = transfer_loss(client, batch, latent.detach(), plain_batch)
    loss.backward()
    assert (
        torch.isfinite(loss)
        and client.adapter.delta_adapter.input_proj.weight.grad.norm() > 0
    )
    assert all(p.grad is None for p in client.adapter.base_adapter.parameters())
    optimizer.step()
    client.eval()
    with torch.no_grad():
        output = client(**batch, latents=latent, output_hidden_states=True)
        feature_scores = sequence_scores(
            output.logits, labels, output.hidden_states[-1]
        )
    assert torch.isfinite(feature_scores["avg_logp"]).all()
    hp, l2c, hf, cf = [], [], [], []
    rng = np.random.default_rng(11)
    for i in range(24):
        hp.append({"text": "The answer is: 2", "pred": 2.0, "correct": i % 3 == 0})
        l2c.append(
            {"text": "<<1+1=2>>\nThe answer is: 2", "pred": 2.0, "correct": i % 4 == 0}
        )
        hf.append(dict(zip(RICH_KEYS, rng.normal(size=len(RICH_KEYS)))))
        cf.append(dict(zip(RICH_KEYS, rng.normal(size=len(RICH_KEYS)))))
    parts = (hp, l2c, hf, cf)
    heads, frozen = fit_selector(parts)
    live = scores(heads, parts)
    np.testing.assert_allclose(live, frozen_scores(frozen, parts), atol=1e-7)
    threshold, _ = tune_delta_threshold(live, hp, l2c)
    blind = copy.deepcopy(parts)
    for branch in blind[:2]:
        for row in branch:
            row["correct"] = not row["correct"]
            row["gold"] = -12345
    np.testing.assert_array_equal(
        frozen_scores(frozen, parts), frozen_scores(frozen, blind)
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "device": "cpu",
                "latent_shape": list(latent.shape),
                "training_loss": float(loss.detach()),
                "selector_features": frozen["feature_dimension"],
                "selected_l2c": int((live > threshold).sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
