"""Dataset loading for streamed LoRA — no GPU or torch required."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / "airllm"

if "airllm" not in sys.modules:
    _pkg = types.ModuleType("airllm")
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules["airllm"] = _pkg

from airllm.lora_data import encode_record, iter_train_items, load_records, record_from_obj


class TestRecordFromObj(unittest.TestCase):
    def test_text(self):
        rec = record_from_obj({"text": "hello world"})
        self.assertEqual(rec["text"], "hello world")
        self.assertIsNone(rec["mask_prefix"])

    def test_prompt_completion(self):
        rec = record_from_obj({"prompt": "Q?", "completion": "A."})
        self.assertEqual(rec["text"], "Q?\nA.")
        self.assertEqual(rec["mask_prefix"], "Q?")

    def test_alpaca(self):
        rec = record_from_obj({
            "instruction": "Translate",
            "input": "hola",
            "output": "hello",
        })
        self.assertEqual(rec["text"], "Translate\nhola\nhello")
        self.assertEqual(rec["mask_prefix"], "Translate\nhola")

    def test_messages(self):
        rec = record_from_obj({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        })
        self.assertIn("user: Hi", rec["text"])
        self.assertTrue(rec["text"].endswith("Hello"))
        self.assertTrue(rec["mask_prefix"].endswith("assistant: "))


class TestLoadRecords(unittest.TestCase):
    def test_jsonl_and_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "a.jsonl"
            jsonl.write_text(
                json.dumps({"text": "one"}) + "\n"
                + json.dumps({"prompt": "Q", "completion": "A"}) + "\n",
                encoding="utf-8",
            )
            recs = load_records(jsonl)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["text"], "one")

            txt = Path(tmp) / "b.txt"
            txt.write_text("first block\n\nsecond block\n", encoding="utf-8")
            recs = load_records(txt)
            self.assertEqual([r["text"] for r in recs], ["first block", "second block"])

    def test_json_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.json"
            path.write_text(json.dumps([{"text": "x"}, "y"]), encoding="utf-8")
            recs = load_records(path)
            self.assertEqual([r["text"] for r in recs], ["x", "y"])

    def test_utf8_bom_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            for suffix, data in (
                (".json", json.dumps([{"text": "hello"}])),
                (".jsonl", json.dumps({"text": "hello"}) + "\n"),
                (".txt", "hello"),
            ):
                path = Path(tmp) / f"data{suffix}"
                path.write_bytes(b"\xef\xbb\xbf" + data.encode("utf-8"))
                with self.subTest(suffix=suffix):
                    self.assertEqual(load_records(path)[0]["text"], "hello")


class TestIterTrainItems(unittest.TestCase):
    def test_epochs_and_step_cap(self):
        recs = [{"text": "a"}, {"text": "b"}]
        items = list(iter_train_items(recs, epochs=2))
        self.assertEqual(len(items), 4)
        capped = list(iter_train_items(recs, epochs=9, steps=3))
        self.assertEqual([s for s, _, _ in capped], [0, 1, 2])


class _FakeTokenizer:
    """Minimal tokenizer exposing either exact offsets or a slow-tokenizer fallback."""

    def __init__(self, ids, offsets=None, prefix_ids=None, reject_offsets=False):
        self.ids = ids
        self.offsets = offsets
        self.prefix_ids = prefix_ids if prefix_ids is not None else [1]
        self.reject_offsets = reject_offsets
        self.calls = []
        self.is_fast = offsets is not None

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if kwargs.get("return_offsets_mapping") and (self.reject_offsets or self.offsets is None):
            if self.reject_offsets:
                raise TypeError("unexpected keyword argument 'return_offsets_mapping'")
            raise NotImplementedError("offsets need a fast tokenizer")
        if "add_special_tokens" in kwargs and kwargs["add_special_tokens"] is True and text != self.text:
            return {
                "input_ids": torch.tensor([self.prefix_ids]),
                "attention_mask": torch.ones(1, len(self.prefix_ids)),
            }
        result = {
            "input_ids": torch.tensor([self.ids]),
            "attention_mask": torch.ones(1, len(self.ids)),
        }
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = torch.tensor([self.offsets])
        return result


class TestEncodeRecordMasking(unittest.TestCase):
    def test_offsets_mask_prompt_and_straddling_tokens(self):
        # Text "Q?\nA." with BOS/EOS specials reporting (0, 0). The token at (1, 2) is wholly
        # in the prompt; (2, 3) is the separator newline and stays trainable.
        tok = _FakeTokenizer(
            ids=[1, 10, 11, 12, 13, 2],
            offsets=[[0, 0], [0, 1], [1, 2], [2, 3], [3, 5], [0, 0]],
        )
        tok.text = "Q?\nA."
        rec = {"text": "Q?\nA.", "mask_prefix": "Q?"}
        input_ids, attention_mask, labels = encode_record(
            tok, rec, seq_len=8, device="cpu")
        self.assertEqual(input_ids.tolist(), [[1, 10, 11, 12, 13, 2]])
        self.assertEqual(attention_mask.tolist(), [[1, 1, 1, 1, 1, 1]])
        # BOS(0,0) and prompt tokens masked; separator, completion and trailing EOS trained.
        self.assertEqual(labels.tolist(), [[-100, -100, -100, 12, 13, 2]])

    def test_token_spanning_prefix_boundary_is_masked(self):
        tok = _FakeTokenizer(ids=[10, 11], offsets=[[0, 4], [4, 6]])
        tok.text = "abcDEF"
        _, _, labels = encode_record(
            tok, {"text": "abcDEF", "mask_prefix": "abc"}, seq_len=8, device="cpu")
        self.assertEqual(labels.tolist(), [[-100, 11]])

    def test_truncation_keeps_at_least_one_target_token(self):
        # All retained tokens lie inside the prompt; the final token must stay trainable.
        tok = _FakeTokenizer(ids=[10, 11, 12], offsets=[[0, 1], [1, 2], [2, 3]])
        tok.text = "abcdef"
        _, _, labels = encode_record(
            tok, {"text": "abcdef", "mask_prefix": "abcdef"}, seq_len=3, device="cpu")
        self.assertEqual(labels.tolist(), [[-100, -100, 12]])

    def test_slow_tokenizer_falls_back_to_separate_prefix_encoding(self):
        tok = _FakeTokenizer(ids=[1, 10, 11, 12, 13], prefix_ids=[1, 10, 11],
                             reject_offsets=True)
        tok.text = "Q?\nA."
        _, _, labels = encode_record(
            tok, {"text": "Q?\nA.", "mask_prefix": "Q?"}, seq_len=8, device="cpu")
        self.assertEqual(labels.tolist(), [[-100, -100, -100, 12, 13]])

    def test_unmasked_text_keeps_all_labels(self):
        tok = _FakeTokenizer(ids=[1, 10, 11], offsets=[[0, 0], [0, 1], [1, 2]])
        tok.text = "hi"
        _, _, labels = encode_record(
            tok, {"text": "hi", "mask_prefix": None}, seq_len=8, device="cpu")
        self.assertEqual(labels.tolist(), [[1, 10, 11]])


if __name__ == "__main__":
    unittest.main()
