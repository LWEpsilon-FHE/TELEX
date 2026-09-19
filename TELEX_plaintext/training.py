from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)

from core import (
    InterlatActor,
    init_added_token_embeddings,
    js_separation_loss,
    latent_preference_loss,
)
from runtime import Branch
from scoring import pad, position_ids, tok


def transfer_loss(model, batch, latents, plain_batch=None, branch="l2c"):
    matched = model(**batch, latents=latents)
    logits_only = {**batch, "labels": None}
    shuffled = model(
        **logits_only,
        latents=latents[torch.randperm(len(latents), device=latents.device)],
    )
    zero = model(**logits_only, latents=torch.zeros_like(latents))
    labels = batch["labels"]
    loss = (0.5 if branch == "hp" else 1.0) * matched.loss
    loss = loss + 0.02 * js_separation_loss(
        matched.logits, shuffled.logits, labels, labels, 0.69
    )
    loss = loss + 0.05 * latent_preference_loss(
        matched.logits, shuffled.logits, labels, 5.0, 0.0
    )
    loss = loss + 0.05 * latent_preference_loss(
        matched.logits, zero.logits, labels, 5.0, 0.0
    )
    if branch == "hp":
        loss = loss + 0.1 * model.adapter.residual_l2_loss(latents)
    if plain_batch is not None and branch == "l2c":
        plain = model.base_model(
            **{**plain_batch, "labels": None}, use_cache=False, return_dict=True
        )
        loss = loss + 0.05 * latent_preference_loss(
            matched.logits,
            plain.logits,
            labels,
            5.0,
            0.0,
            rejected_labels=plain_batch["labels"],
        )
    return loss


class CachedLatents(Dataset):
    def __init__(self, cache, limit=None):
        self.cache = cache
        self.count = (
            len(cache["question"])
            if limit is None
            else min(limit, len(cache["question"]))
        )

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return {
            "question": self.cache["question"][index],
            "answer": self.cache["answer"][index],
            "cot": self.cache["cot"][index],
            "latents": self.cache["teacher_latents_post_prj"][index],
        }


def training_batch(rows, tokenizer, branch, latent_steps):
    bop, eop, latent_id = [
        tokenizer.convert_tokens_to_ids(t) for t in ("<bop>", "<eop>", "<latent>")
    ]
    inputs, labels = [], []
    for row in rows:
        prefix = tok(tokenizer, row["question"].strip() + "\n", 192)
        prefix += [bop] + [latent_id] * latent_steps + [eop]
        answer = "The answer is: " + str(row["answer"]).replace("####", "").strip()
        cot = str(row["cot"]).strip()
        target = f"{cot}\n{answer}" if branch == "l2c" and cot else answer
        target_ids = tok(tokenizer, target, 240 if branch == "l2c" else 48) + [
            tokenizer.eos_token_id
        ]
        inputs.append(prefix + target_ids)
        labels.append([-100] * len(prefix) + target_ids)
    ids = pad(inputs, tokenizer.pad_token_id, "cpu")
    labs = pad(labels, -100, "cpu")
    mask = torch.zeros_like(ids)
    for row, tokens in enumerate(inputs):
        mask[row, : len(tokens)] = 1
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "position_ids": position_ids(mask),
        "labels": labs,
    }
    plain_ids, plain_labels = [], []
    for row in range(len(rows)):
        keep = mask[row].bool() & ~torch.isin(
            ids[row], torch.tensor([bop, eop, latent_id])
        )
        plain_ids.append(ids[row, keep].tolist())
        plain_labels.append(labs[row, keep].tolist())
    plain = pad(plain_ids, tokenizer.pad_token_id, "cpu")
    plain_mask = torch.zeros_like(plain)
    for row, tokens in enumerate(plain_ids):
        plain_mask[row, : len(tokens)] = 1
    plain_batch = {
        "input_ids": plain,
        "attention_mask": plain_mask,
        "position_ids": position_ids(plain_mask),
        "labels": pad(plain_labels, -100, "cpu"),
    }
    return batch, plain_batch, torch.stack([r["latents"] for r in rows])


def create_client(
    base_model, latent_width, latent_steps, branch, device, init_checkpoint=None
):
    if init_checkpoint is not None:
        restored = Branch(init_checkpoint, base_model, device)
        model, tokenizer, config = restored.model, restored.tokenizer, restored.config
        if (config["latent_width"], config["latent_steps"]) != (
            latent_width,
            latent_steps,
        ):
            raise ValueError("Checkpoint and training cache latent dimensions differ")
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<bop>", "<eop>", "<latent>"]}
        )
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, attn_implementation="sdpa"
        )
        base = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
        base.resize_token_embeddings(len(tokenizer))
        base.config.pad_token_id = tokenizer.pad_token_id
        special_ids = [
            tokenizer.convert_tokens_to_ids(t) for t in ("<bop>", "<eop>", "<latent>")
        ]
        init_added_token_embeddings(base, tokenizer, special_ids)
        config = {
            "adapter_type": "basic",
            "adapter_layers": 2,
            "adapter_ff_mult": 2.0,
            "adapter_output_steps": None,
            "adapter_heads": 8,
            "adapter_dropout": 0.05,
            "adapter_output_scale_init": 0.2,
            "residual_adapter": True,
            "residual_delta_adapter_type": "slot_query",
            "residual_scale_init": 0.1,
            "max_prompt_length": 192,
            "prompt_style": "raw",
            "torch_dtype": "bfloat16",
            "latent_steps": latent_steps,
            "latent_width": latent_width,
            "eval_do_sample": False,
            "eval_temperature": 0.7,
            "eval_top_k": 40,
            "eval_top_p": 0.95,
            "feature_max_candidate_tokens": 192,
        }
        model = InterlatActor(
            base,
            latent_width,
            special_ids[2],
            "basic",
            2,
            2.0,
            latent_steps,
            8,
            0.05,
            0.2,
            True,
            "slot_query",
            0.1,
        ).to(device)
    config["latent_target"] = "cot_answer" if branch == "l2c" else "answer"
    config["max_new_tokens"] = 128 if branch == "l2c" else 64
    if branch == "hp":
        model.base_model.requires_grad_(False)
    return model, tokenizer, config


def save_client(model, tokenizer, config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.base_model.save_pretrained(output / "base_model", save_embedding_layers=True)
    tokenizer.save_pretrained(output / "base_model")
    torch.save(model.adapter.state_dict(), output / "interlat_adapter.pt")
    (output / "inference_config.json").write_text(json.dumps(config, indent=2) + "\n")


def train(args):
    set_seed(
        args.seed if args.seed is not None else (67 if args.branch == "l2c" else 11)
    )
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    latent_steps, latent_width = cache["teacher_latents_post_prj"].shape[1:]
    model, tokenizer, config = create_client(
        args.base_model,
        latent_width,
        latent_steps,
        args.branch,
        args.device,
        args.init_checkpoint,
    )
    if args.train_decoder:
        for name, param in model.base_model.named_parameters():
            param.requires_grad_("lora_" in name)
    if args.gradient_checkpointing:
        model.base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    loader = DataLoader(
        CachedLatents(cache, args.max_samples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda rows: training_batch(
            rows, tokenizer, args.branch, latent_steps
        ),
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    total_updates = math.ceil(len(loader) / args.accumulation_steps) * args.epochs
    if args.max_updates is not None:
        total_updates = min(total_updates, args.max_updates)
    schedule = get_cosine_schedule_with_warmup(
        optimizer, int(0.03 * total_updates), total_updates
    )
    updates = 0
    model.train()
    optimizer.zero_grad()
    for epoch in range(args.epochs):
        for index, (batch, plain, latents) in enumerate(loader):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            plain = {k: v.to(args.device) for k, v in plain.items()}
            loss = transfer_loss(
                model, batch, latents.to(args.device), plain, args.branch
            )
            group_start = (index // args.accumulation_steps) * args.accumulation_steps
            group_size = min(args.accumulation_steps, len(loader) - group_start)
            (loss / group_size).backward()
            if (index + 1) % args.accumulation_steps == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                updates += 1
                if updates == 1 or updates % 100 == 0:
                    print(
                        json.dumps(
                            {
                                "epoch": epoch + 1,
                                "updates": updates,
                                "loss": float(loss.detach()),
                            }
                        ),
                        flush=True,
                    )
                if updates == total_updates:
                    break
        save_client(model, tokenizer, config, args.output)
        if updates == total_updates:
            break
    return {
        "branch": args.branch,
        "optimizer_updates": updates,
        "samples": len(loader.dataset),
        "output": str(args.output),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=("l2c", "hp"), required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--train-decoder",
        action="store_true",
        help="Enable decoder LoRA updates for HP (L2C already enables them)",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args(argv)
    for name in (
        "epochs",
        "batch_size",
        "accumulation_steps",
        "max_samples",
        "max_updates",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


if __name__ == "__main__":
    print(json.dumps(train(parse_args())))
