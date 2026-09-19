from __future__ import annotations
from typing import List, Optional, Sequence
import torch
from torch import nn
from torch.nn import functional as F

IGNORE_INDEX = -100
EPS = 1e-8


class ProjectionInterlatAdapter(nn.Module):

    def __init__(
        self, latent_dim: int, hidden_size: int, output_scale_init: float
    ) -> None:
        super().__init__()
        self.input_ln = nn.LayerNorm(latent_dim)
        self.input_proj = nn.Linear(latent_dim, hidden_size)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init)))

    def forward(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (self.input_proj(self.input_ln(latents.float())) * self.output_scale).to(
            dtype=dtype
        )


class InterlatAdapter(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        hidden_size: int,
        num_heads: int,
        dropout: float,
        output_scale_init: float,
        bottleneck_dim: int = 0,
    ) -> None:
        super().__init__()
        self.input_ln = nn.LayerNorm(latent_dim)
        self.bottleneck_dim = int(bottleneck_dim or 0)
        if self.bottleneck_dim > 0:
            self.input_proj = nn.Sequential(
                nn.Linear(latent_dim, self.bottleneck_dim),
                nn.GELU(),
                nn.LayerNorm(self.bottleneck_dim),
                nn.Linear(self.bottleneck_dim, hidden_size),
            )
        else:
            self.input_proj = nn.Linear(latent_dim, hidden_size)
        self.mha = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.post_ln = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.out_ln = nn.LayerNorm(hidden_size)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init)))

    def forward(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        x = self.input_ln(latents.float())
        x = self.input_proj(x)
        attn, _ = self.mha(x, x, x, need_weights=False)
        x = self.post_ln(x + attn)
        ff = self.ff(x)
        x = self.out_ln(x + ff)
        return (x * self.output_scale).to(dtype=dtype)


class SlotQueryInterlatAdapter(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        hidden_size: int,
        num_heads: int,
        dropout: float,
        output_scale_init: float,
        num_layers: int,
        ff_mult: float,
        output_steps: Optional[int] = None,
        max_latent_steps: int = 32,
    ) -> None:
        super().__init__()
        ff_size = max(hidden_size, int(hidden_size * ff_mult))
        layers = max(1, int(num_layers))
        self.max_latent_steps = int(max_latent_steps)
        self.output_steps = int(output_steps) if output_steps is not None else None
        self.input_ln = nn.LayerNorm(latent_dim)
        self.input_proj = nn.Linear(latent_dim, hidden_size)
        self.source_pos = nn.Parameter(
            torch.zeros(1, self.max_latent_steps, hidden_size)
        )
        self.slot_queries = nn.Parameter(
            torch.empty(1, self.max_latent_steps, hidden_size)
        )
        nn.init.normal_(self.slot_queries, mean=0.0, std=0.02)
        self.encoder = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=ff_size,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_ln = nn.LayerNorm(hidden_size)
        self.slot_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=ff_size,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.out_ln = nn.LayerNorm(hidden_size)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init)))

    def forward(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        steps = latents.size(1)
        output_steps = self.output_steps or steps
        max_steps = max(steps, output_steps)
        if max_steps > self.max_latent_steps:
            raise ValueError(
                f"SlotQueryInterlatAdapter supports at most {self.max_latent_steps} input/output steps, got input={steps} output={output_steps}."
            )
        x = self.input_ln(latents.float())
        x = self.input_proj(x)
        x = x + self.source_pos[:, :steps, :]
        for layer in self.encoder:
            x = layer(x)
        slots = self.slot_queries[:, :output_steps, :].expand(latents.size(0), -1, -1)
        attended, _ = self.cross_attn(slots, x, x, need_weights=False)
        slots = self.cross_ln(slots + attended)
        for layer in self.slot_layers:
            slots = layer(slots)
        return (self.out_ln(slots) * self.output_scale).to(dtype=dtype)


def build_interlat_adapter(
    adapter_type: str,
    latent_dim: int,
    hidden_size: int,
    num_heads: int,
    dropout: float,
    output_scale_init: float,
    adapter_layers: int,
    adapter_ff_mult: float,
    adapter_output_steps: Optional[int] = None,
    latent_bottleneck_dim: int = 0,
) -> nn.Module:
    if latent_bottleneck_dim and adapter_type != "basic":
        raise ValueError(
            "--latent_bottleneck_dim is currently supported only with --adapter_type basic"
        )
    if adapter_type == "basic" and adapter_output_steps is not None:
        raise ValueError(
            "basic adapter cannot change latent output steps; use slot_query for expanded soft slots."
        )
    if adapter_type == "projection":
        if adapter_output_steps is not None:
            raise ValueError("projection adapter preserves the number of latent steps")
        return ProjectionInterlatAdapter(latent_dim, hidden_size, output_scale_init)
    if adapter_type == "basic":
        return InterlatAdapter(
            latent_dim,
            hidden_size,
            num_heads,
            dropout,
            output_scale_init,
            latent_bottleneck_dim,
        )
    if adapter_type == "slot_query":
        return SlotQueryInterlatAdapter(
            latent_dim,
            hidden_size,
            num_heads,
            dropout,
            output_scale_init,
            adapter_layers,
            adapter_ff_mult,
            output_steps=adapter_output_steps,
        )
    raise ValueError(f"Unsupported adapter_type: {adapter_type}")


class ResidualInterlatAdapter(nn.Module):

    def __init__(
        self,
        base_adapter: nn.Module,
        delta_adapter_type: str,
        latent_dim: int,
        hidden_size: int,
        num_heads: int,
        dropout: float,
        output_scale_init: float,
        adapter_layers: int,
        adapter_ff_mult: float,
        adapter_output_steps: Optional[int],
        residual_scale_init: float,
    ) -> None:
        super().__init__()
        self.base_adapter = base_adapter
        for param in self.base_adapter.parameters():
            param.requires_grad = False
        self.delta_adapter = build_interlat_adapter(
            delta_adapter_type,
            latent_dim,
            hidden_size,
            num_heads,
            dropout,
            output_scale_init,
            adapter_layers,
            adapter_ff_mult,
            adapter_output_steps,
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    @staticmethod
    def _resize_sequence(states: torch.Tensor, target_steps: int) -> torch.Tensor:
        if states.size(1) == target_steps:
            return states
        return F.interpolate(
            states.transpose(1, 2), size=target_steps, mode="linear", align_corners=True
        ).transpose(1, 2)

    def forward(self, latents: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        with torch.no_grad():
            base = self.base_adapter(latents, torch.float32).float()
        delta = self.delta_adapter(latents, torch.float32).float()
        base = self._resize_sequence(base, delta.size(1))
        return (base + self.residual_scale.float() * delta).to(dtype=dtype)

    def residual_l2_loss(self, latents: torch.Tensor) -> torch.Tensor:
        delta = self.delta_adapter(latents, torch.float32).float()
        return delta.pow(2).mean() * self.residual_scale.float().pow(2)


class InterlatActor(nn.Module):

    def __init__(
        self,
        base_model: nn.Module,
        latent_dim: int,
        latent_token_id: int,
        adapter_type: str,
        adapter_layers: int,
        adapter_ff_mult: float,
        adapter_output_steps: Optional[int],
        adapter_heads: int,
        adapter_dropout: float,
        adapter_output_scale_init: float,
        residual_adapter: bool = False,
        residual_delta_adapter_type: str = "",
        residual_scale_init: float = 0.05,
        latent_bottleneck_dim: int = 0,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.latent_token_id = latent_token_id
        hidden_size = base_model.config.hidden_size
        self.adapter = build_interlat_adapter(
            adapter_type,
            latent_dim,
            hidden_size,
            adapter_heads,
            adapter_dropout,
            adapter_output_scale_init,
            adapter_layers,
            adapter_ff_mult,
            None if residual_adapter else adapter_output_steps,
            latent_bottleneck_dim,
        )
        if residual_adapter:
            delta_adapter_type = residual_delta_adapter_type or adapter_type
            self.adapter = ResidualInterlatAdapter(
                self.adapter,
                delta_adapter_type,
                latent_dim,
                hidden_size,
                adapter_heads,
                adapter_dropout,
                adapter_output_scale_init,
                adapter_layers,
                adapter_ff_mult,
                adapter_output_steps,
                residual_scale_init,
            )

    def embed_with_latents(
        self,
        input_ids: torch.Tensor,
        latents: torch.Tensor,
        adapter: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        inputs_embeds = self.base_model.get_input_embeddings()(input_ids)
        active_adapter = self.adapter if adapter is None else adapter
        adapted = active_adapter(latents.to(input_ids.device), inputs_embeds.dtype)
        for row in range(input_ids.size(0)):
            positions = torch.nonzero(
                input_ids[row].eq(self.latent_token_id), as_tuple=False
            ).flatten()
            if positions.numel() != adapted.size(1):
                raise ValueError(
                    f"Expected {adapted.size(1)} latent placeholders, found {positions.numel()} in row {row}."
                )
            inputs_embeds[row, positions, :] = adapted[row]
        return inputs_embeds

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        labels,
        latents,
        output_hidden_states=False,
    ):
        inputs_embeds = self.embed_with_latents(input_ids, latents)
        return self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            output_hidden_states=output_hidden_states,
            use_cache=False,
            return_dict=True,
        )

    def forward_with_adapter(
        self,
        input_ids,
        attention_mask,
        position_ids,
        labels,
        latents,
        adapter: nn.Module,
        output_hidden_states=False,
    ):
        inputs_embeds = self.embed_with_latents(input_ids, latents, adapter=adapter)
        return self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            output_hidden_states=output_hidden_states,
            use_cache=False,
            return_dict=True,
        )

    def plan_forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        labels,
        output_hidden_states=False,
    ):
        return self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            output_hidden_states=output_hidden_states,
            use_cache=False,
            return_dict=True,
        )


def shifted_answer_logits(
    logits: torch.Tensor, labels: torch.Tensor
) -> List[torch.Tensor]:
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    result = []
    for row in range(labels.size(0)):
        mask = shifted_labels[row].ne(IGNORE_INDEX)
        result.append(shifted_logits[row, mask])
    return result


def answer_sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(IGNORE_INDEX)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    token_logps = (
        F.log_softmax(shifted_logits, dim=-1)
        .gather(-1, safe_labels.unsqueeze(-1))
        .squeeze(-1)
    )
    token_logps = token_logps * mask.float()
    lengths = mask.float().sum(dim=-1).clamp_min(1.0)
    return token_logps.sum(dim=-1) / lengths


def latent_preference_loss(
    chosen_logits: torch.Tensor,
    rejected_logits: torch.Tensor,
    labels: torch.Tensor,
    beta: float,
    margin: float,
    rejected_labels: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    chosen_logps = answer_sequence_logps(chosen_logits, labels)
    rejected_logps = answer_sequence_logps(
        rejected_logits, rejected_labels if rejected_labels is not None else labels
    )
    preference_logit = float(beta) * (chosen_logps - rejected_logps - float(margin))
    return -F.logsigmoid(preference_logit).mean()


def js_separation_loss(
    normal_logits: torch.Tensor,
    other_logits: torch.Tensor,
    normal_labels: torch.Tensor,
    other_labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    normal_rows = shifted_answer_logits(normal_logits, normal_labels)
    other_rows = shifted_answer_logits(other_logits, other_labels)
    losses = []
    for n, o in zip(normal_rows, other_rows):
        length = min(n.size(0), o.size(0))
        if length == 0:
            continue
        log_p = F.log_softmax(n[:length].float(), dim=-1)
        log_q = F.log_softmax(o[:length].float().detach(), dim=-1)
        p = log_p.exp().clamp_min(EPS)
        q = log_q.exp().clamp_min(EPS)
        m = 0.5 * (p + q)
        log_m = m.clamp_min(EPS).log()
        js = 0.5 * (p * (log_p - log_m)).sum(dim=-1).mean()
        js = js + 0.5 * (q * (log_q - log_m)).sum(dim=-1).mean()
        losses.append(torch.clamp(margin - js, min=0.0))
    if not losses:
        return normal_logits.new_zeros(())
    return torch.stack(losses).mean()


def init_added_token_embeddings(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    token_ids: Sequence[int],
) -> None:
    unk_id = getattr(tokenizer, "unk_token_id", None)
    vocab = tokenizer.get_vocab()
    init_id = tokenizer.eos_token_id
    for token in ["<", ">", "<<", "Ġ", " "]:
        if token in vocab and (unk_id is None or vocab[token] != unk_id):
            init_id = vocab[token]
            break
    if init_id is None:
        return
    input_emb = model.get_input_embeddings()
    output_emb = model.get_output_embeddings()
    with torch.no_grad():
        for token_id in token_ids:
            input_emb.weight[token_id].copy_(input_emb.weight[init_id])
            if output_emb is not None and output_emb.weight.size(0) > token_id:
                output_emb.weight[token_id].copy_(output_emb.weight[init_id])


def sample_next_token_from_logits(
    logits: torch.Tensor, do_sample: bool, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    logits = logits.float() / max(float(temperature), 1e-06)
    if top_k > 0 and top_k < logits.size(-1):
        top_k_values, _ = torch.topk(logits, top_k, dim=-1)
        min_top_k = top_k_values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < min_top_k, -float("inf"))
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative_probs > float(top_p)
        remove = remove.roll(1, dims=-1)
        remove[:, 0] = False
        filtered = logits.clone()
        for row in range(logits.size(0)):
            filtered[row, sorted_indices[row, remove[row]]] = -float("inf")
        logits = filtered
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def sanitize_generation_logits(
    logits: torch.Tensor, tokenizer: transformers.PreTrainedTokenizer
) -> torch.Tensor:
    vocab_limit = min(logits.size(-1), len(tokenizer))
    logits = logits[..., :vocab_limit].clone()
    eos_id = tokenizer.eos_token_id
    for token_id in set(tokenizer.all_special_ids):
        if token_id is None or token_id == eos_id:
            continue
        if 0 <= int(token_id) < vocab_limit:
            logits[..., int(token_id)] = -float("inf")
    return logits


@torch.no_grad()
def generate_batch(
    model: InterlatActor,
    tokenizer: transformers.PreTrainedTokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    latents: torch.Tensor,
    args: Args,
    use_latents: bool = True,
) -> List[str]:
    input_ids = input_ids.to(next(model.parameters()).device)
    attention_mask = attention_mask.to(input_ids.device)
    latents = latents.to(input_ids.device)
    position_ids = attention_mask.long().cumsum(dim=1).sub(1).clamp(min=0)
    config = getattr(model.base_model, "config", None)
    use_cache = (getattr(config, "model_type", "") or "").lower() != "mobilellm"
    if use_latents:
        inputs_embeds = model.embed_with_latents(input_ids, latents)
        outputs = model.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
        )
        running_inputs_embeds = inputs_embeds
    else:
        running_inputs_embeds = model.base_model.get_input_embeddings()(input_ids)
        outputs = model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
        )
    past_key_values = outputs.past_key_values if use_cache else None
    token_positions = torch.arange(
        input_ids.size(1), device=input_ids.device
    ).unsqueeze(0)
    last_token_idx = (
        token_positions.masked_fill(attention_mask.eq(0), 0).max(dim=1).values
    )
    next_token = sample_next_token_from_logits(
        sanitize_generation_logits(
            outputs.logits[
                torch.arange(input_ids.size(0), device=input_ids.device),
                last_token_idx,
                :,
            ],
            tokenizer,
        ),
        args.eval_do_sample,
        args.eval_temperature,
        args.eval_top_k,
        args.eval_top_p,
    )
    generated = [[] for _ in range(input_ids.size(0))]
    finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
    running_attention_mask = attention_mask
    for _ in range(args.max_new_tokens):
        for row, token_id in enumerate(next_token.tolist()):
            if not finished[row]:
                generated[row].append(token_id)
                if token_id == tokenizer.eos_token_id:
                    finished[row] = True
        if finished.all():
            break
        token_embeds = model.base_model.get_input_embeddings()(next_token.unsqueeze(1))
        running_attention_mask = torch.cat(
            [
                running_attention_mask,
                torch.ones(
                    (running_attention_mask.size(0), 1),
                    device=input_ids.device,
                    dtype=running_attention_mask.dtype,
                ),
            ],
            dim=1,
        )
        if use_cache:
            step_position_ids = (
                running_attention_mask.long().cumsum(dim=1)[:, -1:].sub(1).clamp(min=0)
            )
            cache_position = torch.tensor(
                [running_attention_mask.size(1) - 1],
                device=input_ids.device,
                dtype=torch.long,
            )
            outputs = model.base_model(
                inputs_embeds=token_embeds,
                attention_mask=running_attention_mask,
                position_ids=step_position_ids,
                cache_position=cache_position,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
        else:
            running_inputs_embeds = torch.cat(
                [running_inputs_embeds, token_embeds], dim=1
            )
            running_position_ids = (
                running_attention_mask.long().cumsum(dim=1).sub(1).clamp(min=0)
            )
            outputs = model.base_model(
                inputs_embeds=running_inputs_embeds,
                attention_mask=running_attention_mask,
                position_ids=running_position_ids,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits[:, -1, :]
        next_token = sample_next_token_from_logits(
            sanitize_generation_logits(logits, tokenizer),
            args.eval_do_sample,
            args.eval_temperature,
            args.eval_top_k,
            args.eval_top_p,
        )
    return [tokenizer.decode(ids, skip_special_tokens=True) for ids in generated]
