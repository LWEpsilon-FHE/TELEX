import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from fit_selector import fit_on_development
from runtime import Branch, choose_candidate
from selector import RICH_KEYS, frozen_scores
from training import create_client, parse_args, train, training_batch


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def write_base(self, root):
        vocab = {
            "[PAD]": 0,
            "[EOS]": 1,
            "[UNK]": 2,
            "<": 3,
            "Question": 4,
            "one": 5,
            "two": 6,
            "The": 7,
            "answer": 8,
            "is": 9,
            ":": 10,
            "2": 11,
            "1": 12,
            "+": 13,
            "=": 14,
            "?": 15,
        }
        vocab.update({f"token{i}": i for i in range(16, 64)})
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            pad_token="[PAD]",
            eos_token="[EOS]",
            unk_token="[UNK]",
        )
        tokenizer.save_pretrained(root)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=1,
            tie_word_embeddings=False,
        )
        LlamaForCausalLM(config).save_pretrained(root)

    def test_real_training_checkpoint_and_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_base(root / "base")
            cache = {
                "question": ["one + one ?", "two ?", "one ?"],
                "cot": ["1 + 1 = 2", "2 = 2", "1 = 1"],
                "answer": ["2", "2", "1"],
                "teacher_latents_post_prj": torch.randn(3, 6, 24),
            }
            torch.save(cache, root / "cache.pt")
            for branch in ("l2c", "hp"):
                output = root / "clients" / branch
                args = parse_args(
                    [
                        "--branch",
                        branch,
                        "--base-model",
                        str(root / "base"),
                        "--cache",
                        str(root / "cache.pt"),
                        "--output",
                        str(output),
                        "--device",
                        "cpu",
                        "--batch-size",
                        "2",
                        "--accumulation-steps",
                        "2",
                    ]
                )
                args.gradient_checkpointing = branch == "l2c"
                report = train(args)
                self.assertEqual(report["optimizer_updates"], 1)
                restored = Branch(output, root / "base")
                self.assertEqual(
                    restored.config["latent_target"],
                    "cot_answer" if branch == "l2c" else "answer",
                )
                before = (
                    restored.model.adapter.delta_adapter.input_proj.weight.detach().clone()
                )
                args.init_checkpoint = output
                args.output = root / "continued" / branch
                args.learning_rate = 1e-3
                train(args)
                continued = Branch(args.output, root / "base")
                self.assertFalse(
                    torch.equal(
                        before, continued.model.adapter.delta_adapter.input_proj.weight
                    )
                )
                continued.config["max_new_tokens"] = 2
                prediction, feature = continued.predict(
                    cache["question"][0], cache["teacher_latents_post_prj"][:1]
                )
                self.assertTrue(all(np.isfinite(feature[k]) for k in RICH_KEYS))
                self.assertIn("text", prediction)

    def test_training_targets_and_no_placeholder_control(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_base(directory)
            model, tokenizer, _ = create_client(directory, 24, 6, "hp", "cpu")
            tokenizer.pad_token = tokenizer.eos_token
            self.assertFalse(
                any(p.requires_grad for p in model.base_model.parameters())
            )
            self.assertTrue(model.adapter.delta_adapter.input_proj.weight.requires_grad)
            rows = [
                {
                    "question": "one ?",
                    "cot": "1 + 1 = 2",
                    "answer": "2",
                    "latents": torch.randn(6, 24),
                }
            ]
            l2c, plain, _ = training_batch(rows, tokenizer, "l2c", 6)
            hp, _, _ = training_batch(rows, tokenizer, "hp", 6)
            self.assertGreater(
                l2c["labels"].ne(-100).sum(), hp["labels"].ne(-100).sum()
            )
            self.assertEqual(
                l2c["labels"].ne(-100).sum(), plain["labels"].ne(-100).sum()
            )
            latent_id = tokenizer.convert_tokens_to_ids("<latent>")
            self.assertEqual(l2c["input_ids"].eq(latent_id).sum(), 6)
            self.assertEqual(plain["input_ids"].eq(latent_id).sum(), 0)

    def test_constant_score_can_select_all_l2c(self):
        hp = [
            {"text": "The answer is: 1", "pred": 1.0, "correct": False}
            for _ in range(6)
        ]
        l2c = [
            {"text": "The answer is: 2", "pred": 2.0, "correct": True} for _ in range(6)
        ]
        features = [dict.fromkeys(RICH_KEYS, 0.0) for _ in range(6)]
        fitted = fit_on_development((hp, l2c, features, features), fit_size=3)
        scores = frozen_scores(fitted["models"], (hp, l2c, features, features))
        self.assertTrue(np.isfinite(fitted["threshold"]))
        self.assertTrue(np.all(scores > fitted["threshold"]))
        self.assertEqual(fitted["calibration_accuracy"], 1.0)
        json.dumps(fitted, allow_nan=False)

    def test_development_selector_roundtrip(self):
        rng = np.random.default_rng(11)
        hp = [
            {"text": "The answer is: 2", "pred": 2.0, "correct": i % 3 == 0}
            for i in range(32)
        ]
        l2c = [{"text": "1+1=2", "pred": 2.0, "correct": i % 4 == 0} for i in range(32)]
        hf = [dict(zip(RICH_KEYS, rng.normal(size=len(RICH_KEYS)))) for _ in hp]
        cf = [dict(zip(RICH_KEYS, rng.normal(size=len(RICH_KEYS)))) for _ in hp]
        fitted = fit_on_development((hp, l2c, hf, cf), fit_size=16)
        restored = json.loads(json.dumps(fitted))
        np.testing.assert_array_equal(
            frozen_scores(fitted["models"], (hp, l2c, hf, cf)),
            frozen_scores(restored["models"], (hp, l2c, hf, cf)),
        )
        self.assertEqual(fitted["num_fit"], 16)
        self.assertEqual(fitted["num_calibration"], 16)
        _, branch, _ = choose_candidate(restored, hp[0], l2c[0], hf[0], cf[0])
        self.assertIn(branch, ("hp", "l2c"))


if __name__ == "__main__":
    unittest.main()
