import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from prepare_data import normalize, prepare, question_key, split_id


class PrepareDataTests(unittest.TestCase):
    def test_gsm8k_list_cot_and_steps(self):
        row = {
            "question": "  How many?  ",
            "answer": " 12 ",
            "steps": [" 1 + 2 = 3 ", "", " 3 * 4 = 12 "],
        }
        self.assertEqual(
            normalize("gsm8k", row),
            {"question": "How many?", "answer": "12", "cot": "1 + 2 = 3 3 * 4 = 12"},
        )
        row["cot"] = ["  Preferred step ", " ", " answer "]
        self.assertEqual(normalize("gsm8k", row)["cot"], "Preferred step answer")

    def test_gsm_hard_scientific_answer(self):
        self.assertEqual(
            normalize(
                "gsm_hard", {"input": " A large number? ", "target": "1.23456789e+12"}
            ),
            {"question": "A large number?", "answer": "1234567890000", "cot": ""},
        )
        self.assertEqual(
            normalize("gsm_hard", {"input": "A small number?", "target": "-4.125e-7"})[
                "answer"
            ],
            "-0.0000004125",
        )

    def test_ood_field_mapping(self):
        self.assertEqual(
            normalize("multiarith", {"question": " How many? ", "final_ans": " 3 "}),
            {"question": "How many?", "answer": "3", "cot": ""},
        )
        row = {
            "question_concat": " Full question? ",
            "Body": "Body.",
            "Question": "Question?",
            "Answer": 4.0,
            "Equation": " (2+2) ",
        }
        self.assertEqual(
            normalize("svamp", row),
            {"question": "Full question?", "answer": "4.0", "cot": "(2+2)"},
        )
        row.pop("question_concat")
        self.assertEqual(normalize("svamp", row)["question"], "Body. Question?")

    def test_seed42_split_preserves_source_order(self):
        rows = [
            {"question": f"Question {i}", "answer": str(i), "cot": ""}
            for i in range(10)
        ]
        train, dev = split_id(rows, [], dev_size=3, seed=42)
        self.assertEqual([int(row["answer"]) for row in train], [0, 1, 4, 5, 6, 8, 9])
        self.assertEqual([int(row["answer"]) for row in dev], [2, 3, 7])

    def test_separation_preserves_training_duplicates(self):
        rows = [
            {"question": f"Question {i}", "answer": str(i), "cot": ""}
            for i in range(10)
        ]
        rows[0]["question"] = rows[1]["question"] = "Dup Key"
        rows[2]["question"] = "Ｄｕｐ\u3000  Key"
        rows[3]["question"] = "Test\ntarget"
        rows[4]["question"] = "Ｔｅｓｔ\t target"
        test = [{"question": "Test target", "answer": "99", "cot": ""}]
        train, dev = split_id(rows, test, dev_size=3, seed=42)
        self.assertEqual([int(row["answer"]) for row in train], [0, 1, 5, 6, 8, 9])
        self.assertEqual([int(row["answer"]) for row in dev], [7])
        keys = [{question_key(row) for row in split} for split in (train, dev, test)]
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
        self.assertEqual(sum(row["question"] == "Dup Key" for row in train), 2)
        self.assertNotEqual(
            question_key({"question": "Question"}),
            question_key({"question": "question"}),
        )

    def test_prepare_exact_sources_and_six_files(self):
        sources = {
            ("zen-E/GSM8k-Aug", "train"): [
                {"question": f"Train {i}", "answer": str(i), "steps": [f"step {i}"]}
                for i in range(10)
            ],
            ("zen-E/GSM8k-Aug", "test"): [
                {"question": "ID test", "answer": "2", "steps": ["1+1=2"]}
            ],
            ("reasoning-machines/gsm-hard", "train"): [
                {"input": "Hard test", "target": "1e10"}
            ],
            ("ChilleD/MultiArith", "test"): [
                {"question": "Multi test", "final_ans": "3"}
            ],
            ("ChilleD/SVAMP", "test"): [
                {
                    "Body": "Four apples.",
                    "Question": "How many?",
                    "Answer": 4,
                    "Equation": "4",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "prepare_data.load_dataset",
                side_effect=lambda repo, split: sources[(repo, split)],
            ) as loader:
                with contextlib.redirect_stdout(io.StringIO()):
                    prepared = prepare(directory, dev_size=3, seed=42)
            self.assertEqual(
                loader.call_args_list,
                [
                    call("zen-E/GSM8k-Aug", split="test"),
                    call("reasoning-machines/gsm-hard", split="train"),
                    call("ChilleD/MultiArith", split="test"),
                    call("ChilleD/SVAMP", split="test"),
                    call("zen-E/GSM8k-Aug", split="train"),
                ],
            )
            names = {
                "train",
                "dev",
                "gsm8k_test",
                "gsm_hard_test",
                "multiarith_test",
                "svamp_test",
            }
            self.assertEqual(set(prepared), names)
            self.assertEqual(
                {p.name for p in Path(directory).iterdir()},
                {f"{name}.json" for name in names},
            )
            for name in names:
                saved = json.loads((Path(directory) / f"{name}.json").read_text())
                self.assertEqual(saved, prepared[name])
                self.assertTrue(
                    all(set(row) == {"question", "answer", "cot"} for row in saved)
                )
            self.assertEqual((len(prepared["train"]), len(prepared["dev"])), (7, 3))
            self.assertEqual(prepared["gsm_hard_test"][0]["answer"], "10000000000")


if __name__ == "__main__":
    unittest.main()
