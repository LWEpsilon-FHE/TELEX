import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("USE_TF", "0")

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from core import InterlatActor
from scoring import sequence_scores
from selector import block_validity, step_consistency_features
from server import CodiServer, load_server


def tiny_config(vocab_size=64):
    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        tie_word_embeddings=False,
    )


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def test_prefix_mask_and_connected_recurrence(self):
        server = CodiServer(
            LlamaForCausalLM(tiny_config()), nn.Linear(32, 32), 61
        ).eval()
        calls = []
        hook = server.codi.register_forward_pre_hook(
            lambda model, args, kwargs: calls.append(kwargs), with_kwargs=True
        )
        ids = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]])
        actual = server.latents(ids, ids.ne(0).long())
        hook.remove()
        self.assertEqual(actual.shape, (2, 6, 32))
        self.assertEqual(len(calls), 6)
        for step, call in enumerate(calls):
            self.assertEqual(call["attention_mask"].shape[1], 5 + step)
            self.assertEqual(call["attention_mask"][0, :2].tolist(), [0, 0])
            if step:
                torch.testing.assert_close(
                    call["inputs_embeds"][:, 0], actual[:, step - 1]
                )

    def test_codi_checkpoint_loader(self):
        config = tiny_config(67)
        codi = get_peft_model(
            LlamaForCausalLM(config),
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
            nn.Dropout(0), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 32)
        )
        projector.add_module("ln", nn.LayerNorm(32))
        original = CodiServer(codi, projector, 65).eval()
        with tempfile.TemporaryDirectory() as directory:
            tiny_config(64).save_pretrained(directory)
            state = {k: v.contiguous() for k, v in original.state_dict().items()}
            state["decoder.unused"] = torch.ones(1)
            save_file(state, str(Path(directory) / "model.safetensors"))
            restored = load_server(directory, directory)
            ids = torch.tensor([[5, 6, 7]])
            torch.testing.assert_close(
                original.latents(ids, torch.ones_like(ids)),
                restored.latents(ids, torch.ones_like(ids)),
            )

    def test_embedding_replacement_and_roundtrip(self):
        model = InterlatActor(
            LlamaForCausalLM(tiny_config()),
            24,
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
        ).eval()
        ids = torch.tensor([[1] + [63] * 6 + [2]])
        latents = torch.randn(1, 6, 24)
        embedded = model.embed_with_latents(ids, latents)
        torch.testing.assert_close(
            embedded[:, 1:7], model.adapter(latents, torch.float32)
        )
        torch.testing.assert_close(
            embedded[:, [0, 7]], model.base_model.get_input_embeddings()(ids[:, [0, 7]])
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            torch.save(model.adapter.state_dict(), path)
            model.adapter.load_state_dict(torch.load(path, weights_only=True))
            torch.testing.assert_close(embedded, model.embed_with_latents(ids, latents))

    def test_sequence_scores_ignore_prompt(self):
        logits = torch.randn(1, 4, 8)
        labels = torch.tensor([[-100, -100, 3, 4]])
        hidden = torch.randn(1, 4, 5)
        baseline = sequence_scores(logits, labels, hidden)
        logits[:, 0] = 123
        changed = sequence_scores(logits, labels, hidden)
        torch.testing.assert_close(baseline["avg_logp"], changed["avg_logp"])
        self.assertEqual(baseline["length"].item(), 2)

    def test_legacy_arithmetic_features(self):
        text = "<<56,214,464-32=56,214,432>>"
        self.assertEqual(block_validity(text), (0, 1))
        features = step_consistency_features({"text": text, "pred": 56214432})
        self.assertEqual(features[1], 1)


if __name__ == "__main__":
    unittest.main()
