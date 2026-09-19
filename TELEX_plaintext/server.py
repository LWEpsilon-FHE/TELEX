from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
from accelerate import init_empty_weights
from torch import nn
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class CodiServer(nn.Module):
    def __init__(self, model, projector, bot_id):
        super().__init__()
        self.codi = model
        self.prj = projector
        self.bot_id = bot_id

    @torch.inference_mode()
    def latents(self, input_ids, attention_mask, steps=6):
        bot = torch.full(
            (input_ids.shape[0], 1),
            self.bot_id,
            device=input_ids.device,
            dtype=torch.long,
        )
        ids = torch.cat((input_ids, bot), dim=1)
        mask = torch.cat((attention_mask, torch.ones_like(bot)), dim=1)
        output = self.codi(
            input_ids=ids,
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
        )
        latent = self.prj(output.hidden_states[-1][:, -1:, :])
        trajectory = [latent.squeeze(1)]
        for _ in range(steps - 1):
            mask = torch.cat((mask, torch.ones_like(bot)), dim=1)
            output = self.codi(
                inputs_embeds=latent,
                attention_mask=mask,
                past_key_values=output.past_key_values,
                use_cache=True,
                output_hidden_states=True,
            )
            latent = self.prj(output.hidden_states[-1][:, -1:, :])
            trajectory.append(latent.squeeze(1))
        return torch.stack(trajectory, dim=1)


def load_server(checkpoint, base_config, device="cpu"):
    checkpoint = Path(checkpoint)
    config = AutoConfig.from_pretrained(base_config)
    original_vocab = config.vocab_size
    config.vocab_size += 3
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
        model = get_peft_model(
            model,
            LoraConfig(
                r=128,
                lora_alpha=32,
                lora_dropout=0.1,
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
        projector = nn.Sequential(
            nn.Dropout(0),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        projector.add_module("ln", nn.LayerNorm(config.hidden_size))
        server = CodiServer(model, projector, original_vocab + 1)
    state = {}
    for shard in sorted(checkpoint.glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            state.update(
                {
                    name: tensors.get_tensor(name)
                    for name in tensors.keys()
                    if name.startswith(("codi.", "prj."))
                }
            )
    server.load_state_dict(state, strict=True, assign=True)
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    return server.to(device=device, dtype=dtype).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    server = load_server(args.checkpoint, args.base_config, args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_config, use_fast=True)
    rows = json.loads(args.data.read_text())
    trajectory = []
    for row in rows:
        question = str(row["question"]).strip().replace("  ", " ")
        tokens = tokenizer([question], return_tensors="pt")
        trajectory.append(
            server.latents(
                tokens["input_ids"].to(args.device),
                tokens["attention_mask"].to(args.device),
            )
            .cpu()
            .half()
        )
    latents = torch.cat(trajectory)
    cache = {
        "question": [str(r["question"]).strip().replace("  ", " ") for r in rows],
        "answer": [str(r["answer"]) for r in rows],
        "cot": [str(r.get("cot", "")) for r in rows],
        "teacher_latents_post_prj": latents,
        "teacher_latents": latents,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.output)
    print(json.dumps({"samples": len(rows), "latent_shape": list(latents.shape)}))


if __name__ == "__main__":
    main()
