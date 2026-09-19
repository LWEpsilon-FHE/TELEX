import torch

from core import js_separation_loss, latent_preference_loss


def transfer_loss(model, batch, latents, plain_batch=None, branch="l2c"):
    matched = model(**batch, latents=latents)
    logits_only = {**batch, "labels": None}
    shuffled = model(
        **logits_only,
        latents=latents[torch.randperm(len(latents), device=latents.device)]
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
