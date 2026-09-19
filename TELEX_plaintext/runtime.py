from __future__ import annotations

import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

os.environ.setdefault("USE_TF", "0")
import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from core import InterlatActor, generate_batch, init_added_token_embeddings
from scoring import (
    build_latent_batch,
    build_plain_batch,
    sequence_scores,
    tensor_row,
    tok,
)
from selector import frozen_scores


def numeric_answer(text):
    numbers = re.findall(r"-?\d+\.?\d*", str(text).replace(",", ""))
    return float(numbers[-1]) if numbers else None


class Branch:
    def __init__(self, root, base_model, device="cpu"):
        root = Path(root)
        self.config = json.loads((root / "inference_config.json").read_text())
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "base_model", use_fast=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<bop>", "<eop>", "<latent>"]}
        )
        self.bop, self.eop, self.latent_id = [
            self.tokenizer.convert_tokens_to_ids(t)
            for t in ("<bop>", "<eop>", "<latent>")
        ]
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, attn_implementation="sdpa"
        )
        with safe_open(
            root / "base_model/adapter_model.safetensors", framework="pt", device="cpu"
        ) as state:
            for name in state.keys():
                if name.endswith(("embed_tokens.weight", "embed_in.weight")):
                    base.resize_token_embeddings(state.get_slice(name).get_shape()[0])
                    break
        base = PeftModel.from_pretrained(base, root / "base_model", is_trainable=True)
        base.resize_token_embeddings(len(self.tokenizer))
        base.config.pad_token_id = self.tokenizer.pad_token_id
        init_added_token_embeddings(
            base, self.tokenizer, [self.bop, self.eop, self.latent_id]
        )
        cfg = self.config
        self.model = InterlatActor(
            base,
            cfg["latent_width"],
            self.latent_id,
            cfg["adapter_type"],
            cfg["adapter_layers"],
            cfg["adapter_ff_mult"],
            cfg["latent_steps"],
            cfg["adapter_heads"],
            cfg["adapter_dropout"],
            cfg["adapter_output_scale_init"],
            cfg["residual_adapter"],
            cfg["residual_delta_adapter_type"],
            cfg["residual_scale_init"],
        )
        self.model.adapter.load_state_dict(
            torch.load(
                root / "interlat_adapter.pt", map_location="cpu", weights_only=True
            )
        )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, question, latents):
        cfg = self.config
        latents = latents.to(self.device)
        ids = tok(self.tokenizer, question.strip() + "\n", cfg["max_prompt_length"])
        ids += [self.bop] + [self.latent_id] * cfg["latent_steps"] + [self.eop]
        ids = torch.tensor([ids], device=self.device)
        text = generate_batch(
            self.model,
            self.tokenizer,
            ids,
            ids.ne(self.tokenizer.pad_token_id).long(),
            latents,
            SimpleNamespace(**cfg),
        )[0]
        batch = build_latent_batch(
            self.tokenizer,
            [question],
            [text],
            cfg["latent_steps"],
            self.latent_id,
            self.bop,
            self.eop,
            cfg["max_prompt_length"],
            cfg["feature_max_candidate_tokens"],
            self.device,
        )
        plain_batch = build_plain_batch(
            self.tokenizer,
            [question],
            [text],
            cfg["max_prompt_length"],
            cfg["feature_max_candidate_tokens"],
            self.device,
        )
        matched = self.model(**batch, latents=latents, output_hidden_states=True)
        matched_scores = sequence_scores(
            matched.logits, batch["labels"], matched.hidden_states[-1]
        )
        zero = self.model(**batch, latents=torch.zeros_like(latents))
        zero_scores = sequence_scores(zero.logits, batch["labels"], None)
        plain = self.model.base_model(
            **plain_batch, output_hidden_states=True, use_cache=False, return_dict=True
        )
        plain_scores = sequence_scores(
            plain.logits, plain_batch["labels"], plain.hidden_states[-1]
        )
        features = {
            **tensor_row(matched_scores, 0, "matched"),
            **tensor_row(zero_scores, 0, "zero"),
            **tensor_row(plain_scores, 0, "plain"),
        }
        features["latent_gain_avg_logp"] = (
            features["matched_avg_logp"] - features["plain_avg_logp"]
        )
        features["matched_vs_zero_avg_logp"] = (
            features["matched_avg_logp"] - features["zero_avg_logp"]
        )
        return {"text": text, "pred": numeric_answer(text)}, features


def choose_candidate(selector, hp, l2c, hp_features, l2c_features):
    delta = float(
        frozen_scores(selector["models"], ([hp], [l2c], [hp_features], [l2c_features]))[
            0
        ]
    )
    return (l2c, "l2c", delta) if delta > selector["threshold"] else (hp, "hp", delta)
