import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from answers import answers_equal, numeric_answer


class AnswerTests(unittest.TestCase):
    def test_numbers(self):
        cases = {
            ".5": 0.5,
            "-.5": -0.5,
            "−.5": -0.5,
            "+.5": 0.5,
            "1/2": 0.5,
            "-1 / 2": -0.5,
            "1 / -2": -0.5,
            "1 1/2": 1.5,
            "-1 1/2": -1.5,
            "1e10": 1e10,
            "-1e-3": -0.001,
            "2.5E+3": 2500,
            "$150,000": 150000,
            "$1,080.50": 1080.5,
            "12.": 12,
            r"\frac{1}{2}": 0.5,
            r"\boxed{\frac{-1}{2}}": -0.5,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(numeric_answer(text), expected)

    def test_times(self):
        for text, expected in {
            "8:00": "08:00",
            "8 : 00": "08:00",
            "08:00": "08:00",
            "8:00 a.m.": "08:00",
            "8:00 PM": "20:00",
            "12:00am": "00:00",
            "12:00 pm": "12:00",
            "23:59": "23:59",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(numeric_answer(text), expected)

    def test_invalid_answers(self):
        for text in (
            "",
            "no answer",
            "1/0",
            "1e",
            "1e9999",
            "8:60",
            "25:00",
            "13:00pm",
            "1/2/3",
            "1 / 2 / 3",
            "1 / nope",
            "1 / 2x",
            "1e+2.3",
            "1e + 2.3",
            "1.2.3",
            "1 /",
        ):
            with self.subTest(text=text):
                self.assertIsNone(numeric_answer(text))
                self.assertIsNone(
                    numeric_answer(f"Earlier result: 42. The answer is: {text}")
                )
        self.assertIsNone(numeric_answer(None))

    def test_final_answer_precedes_reasoning_numbers(self):
        for text in (
            "<<1/2=.5>>\nThe answer is: .5",
            "Work: 42\n#### 1/2",
            "Final answer: 1/2 (computed in 2 steps)",
            "The answer is: 4. Correction: The answer is: .5",
            r"Result: \boxed{\frac{1}{2}}",
            "The answer is: **.5**",
            "The answer is: `1/2`",
        ):
            with self.subTest(text=text):
                self.assertEqual(numeric_answer(text), 0.5)
        self.assertEqual(numeric_answer("1 + 1 = 2"), 2)

    def test_comparison_and_time_regression(self):
        self.assertTrue(answers_equal(numeric_answer(".5"), numeric_answer("1/2")))
        self.assertTrue(answers_equal(numeric_answer("8:00"), numeric_answer("08:00")))
        gold = numeric_answer("8:00")
        for text in ("0", "8", "9:00"):
            self.assertFalse(answers_equal(numeric_answer(text), gold))
        self.assertFalse(answers_equal(None, None))
        self.assertFalse(answers_equal(None, 0))
        self.assertFalse(answers_equal(0.50001, 0.5))

    def candidates(self):
        from selector import RICH_KEYS

        answers = {
            "hp": ["0", ".5", "1e10", "unavailable"],
            "l2c": ["9:00", "1/2", "10", "unavailable"],
        }
        predictions = {
            name: [{"text": text, "pred": numeric_answer(text)} for text in texts]
            for name, texts in answers.items()
        }
        features = {
            name: [dict.fromkeys(RICH_KEYS, 0.0) for _ in texts]
            for name, texts in answers.items()
        }
        return predictions, features

    def test_selector_features_accept_times(self):
        import numpy as np
        from selector import RICH_KEYS, blind_pair_matrix, pair_features

        clock = {"text": "The answer is: 8:00", "pred": numeric_answer("8:00")}
        missing = {"text": "unavailable", "pred": None}
        features = dict.fromkeys(RICH_KEYS, 0.0)
        matrix = blind_pair_matrix(([clock], [missing], [features], [features]))
        self.assertEqual(matrix.shape, (1, 105))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertEqual(pair_features(clock, clock)[-1], 1)
        self.assertEqual(pair_features(missing, missing)[-1], 0)

    def test_fit_entry_uses_corrected_labels(self):
        import fit_selector

        predictions, features = self.candidates()
        cache = {"answer": ["8:00", "0.5", "10000000000", "unavailable"]}
        with tempfile.TemporaryDirectory() as directory:
            args = [
                "fit_selector.py",
                "--bundle",
                directory,
                "--base-model",
                "unused",
                "--dev-cache",
                "unused",
            ]
            with patch("sys.argv", args), patch.object(
                fit_selector.torch, "load", return_value=cache
            ), patch.object(
                fit_selector,
                "generate_candidates",
                return_value=(predictions, features),
            ), patch.object(
                fit_selector, "fit_on_development", return_value={"models": {}}
            ) as fit:
                with contextlib.redirect_stdout(io.StringIO()):
                    fit_selector.main()
            parts = fit.call_args.args[0]
            self.assertEqual(
                [r["correct"] for r in parts[0]], [False, True, True, False]
            )
            self.assertEqual(
                [r["correct"] for r in parts[1]], [False, True, False, False]
            )

    def test_evaluate_entry_uses_corrected_metrics(self):
        import evaluate

        predictions, features = self.candidates()
        cache = {
            "question": ["Q"] * 4,
            "answer": ["8:00", "0.5", "10000000000", "unavailable"],
        }
        selector = {
            "models": {
                "candidate_rescue": {"constant_probability": 1.0},
                "hp_rescue": {"constant_probability": 0.0},
            },
            "threshold": 0.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "selector.json").write_text(json.dumps(selector))
            args = [
                "evaluate.py",
                "--bundle",
                directory,
                "--base-model",
                "unused",
                "--cache",
                "unused",
                "--output",
                str(root / "evaluation.json"),
            ]
            with patch("sys.argv", args), patch.object(
                evaluate.torch, "load", return_value=cache
            ), patch.object(
                evaluate, "generate_candidates", return_value=(predictions, features)
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate.main()
            result = json.loads((root / "evaluation.json").read_text())
        self.assertEqual(
            result["summary"],
            {
                "n": 4,
                "selector_accuracy": 0.25,
                "hp_accuracy": 0.5,
                "l2c_accuracy": 0.25,
            },
        )
        row = result["predictions"][0]
        self.assertEqual(row["gold_text"], "8:00")
        self.assertEqual(row["gold"], "08:00")
        self.assertEqual(row["prediction"], "09:00")
        self.assertFalse(row["correct"])


if __name__ == "__main__":
    unittest.main()
