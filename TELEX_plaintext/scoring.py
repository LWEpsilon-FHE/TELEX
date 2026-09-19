from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import torch
from torch.nn import functional as F

IGNORE_INDEX = -100


def tok(
    tokenizer: transformers.PreTrainedTokenizer, text: str, max_length: int
) -> List[int]:
    return tokenizer(
        text, add_special_tokens=False, truncation=True, max_length=max_length
    )["input_ids"]


def pad(
    seqs: Sequence[Sequence[int]], pad_value: int, device: torch.device
) -> torch.Tensor:
    max_len = max((len(x) for x in seqs))
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long, device=device)
    for i, seq in enumerate(seqs):
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return out


def position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    return attention_mask.long().cumsum(dim=1).sub(1).clamp(min=0)


def sequence_scores(
    logits: torch.Tensor, labels: torch.Tensor, hidden: Optional[torch.Tensor]
) -> Dict[str, torch.Tensor]:
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(IGNORE_INDEX)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    logps = (
        F.log_softmax(shifted_logits, dim=-1)
        .gather(-1, safe_labels.unsqueeze(-1))
        .squeeze(-1)
    )
    logps = logps * mask.float()
    lengths = mask.float().sum(dim=-1).clamp_min(1.0)
    out = {
        "avg_logp": logps.sum(dim=-1) / lengths,
        "sum_logp": logps.sum(dim=-1),
        "length": lengths,
    }
    if hidden is not None:
        shifted_hidden = hidden[:, 1:, :].float()
        norms = shifted_hidden.norm(dim=-1) * mask.float()
        mean = norms.sum(dim=-1) / lengths
        var = (((norms - mean.unsqueeze(-1)) * mask.float()) ** 2).sum(dim=-1) / lengths
        out["hidden_norm_mean"] = mean
        out["hidden_norm_std"] = var.clamp_min(0).sqrt()
    return out


def build_latent_batch(
    tokenizer: transformers.PreTrainedTokenizer,
    questions: Sequence[str],
    texts: Sequence[str],
    latent_steps: int,
    latent_token_id: int,
    bop_id: int,
    eop_id: int,
    max_prompt_length: int,
    max_candidate_tokens: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    input_ids: List[List[int]] = []
    labels: List[List[int]] = []
    latent_ids = [latent_token_id] * latent_steps
    for question, text in zip(questions, texts):
        prompt_ids = tok(tokenizer, f"{question.strip()}\n", max_prompt_length)
        prefix = prompt_ids + [bop_id] + latent_ids + [eop_id]
        target = tok(tokenizer, str(text).strip(), max_candidate_tokens) + [
            tokenizer.eos_token_id
        ]
        input_ids.append(prefix + target)
        labels.append([IGNORE_INDEX] * len(prefix) + target)
    ids = pad(input_ids, tokenizer.pad_token_id, device)
    labs = pad(labels, IGNORE_INDEX, device)
    attn = ids.ne(tokenizer.pad_token_id).long()
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "position_ids": position_ids(attn),
        "labels": labs,
    }


def build_plain_batch(
    tokenizer: transformers.PreTrainedTokenizer,
    questions: Sequence[str],
    texts: Sequence[str],
    max_prompt_length: int,
    max_candidate_tokens: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    input_ids: List[List[int]] = []
    labels: List[List[int]] = []
    for question, text in zip(questions, texts):
        prefix = tok(tokenizer, f"{question.strip()}\n", max_prompt_length)
        target = tok(tokenizer, str(text).strip(), max_candidate_tokens) + [
            tokenizer.eos_token_id
        ]
        input_ids.append(prefix + target)
        labels.append([IGNORE_INDEX] * len(prefix) + target)
    ids = pad(input_ids, tokenizer.pad_token_id, device)
    labs = pad(labels, IGNORE_INDEX, device)
    attn = ids.ne(tokenizer.pad_token_id).long()
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "position_ids": position_ids(attn),
        "labels": labs,
    }


def tensor_row(
    scores: Dict[str, torch.Tensor], row: int, prefix: str
) -> Dict[str, float]:
    return {
        f"{prefix}_{key}": float(value[row].detach().cpu())
        for (key, value) in scores.items()
    }
