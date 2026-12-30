"""Control-flow regressions for AirLLMLlamaMlx.generate / model_generate.

These exercise the *pure* generation loop logic (default token cap, EOS stop, max-token stop,
temperature plumbing) with a stubbed model, so they need no real checkpoint. They are macOS-only
because importing the module pulls in ``mlx``; on other platforms they are skipped.
"""

import sys
import unittest


@unittest.skipUnless(sys.platform == "darwin", "MLX is only available on macOS")
class TestMlxGenerateControlFlow(unittest.TestCase):
    EOS = 7

    class _FakeToken:
        def __init__(self, tid):
            self._tid = tid

        def item(self):
            return self._tid

    class _FakeTokenizer:
        def __init__(self, eos_token_id):
            self.eos_token_id = eos_token_id
            self.last_ids = None

        def decode(self, ids):
            self.last_ids = list(ids)
            return ",".join(str(i) for i in ids)

    def _make_model(self, token_cycle):
        from ..airllm.airllm_llama_mlx import AirLLMLlamaMlx

        outer = self

        class FakeModel:
            # Bind the real methods under test; only model_generate is stubbed.
            generate = AirLLMLlamaMlx.generate
            _eos_token_ids = AirLLMLlamaMlx._eos_token_ids

            def __init__(self):
                self.tokenizer = outer._FakeTokenizer(outer.EOS)

            def model_generate(self, x, temperature=0, max_new_tokens=None, eos_token_ids=None):
                # Infinite stream so a missing stop condition would hang the test rather than
                # silently pass. Records the temperature it was called with.
                self.seen_temperature = temperature
                self.seen_max = max_new_tokens
                self.seen_eos = eos_token_ids
                i = 0
                while True:
                    yield self._FakeToken(token_cycle[i % len(token_cycle)])
                    i += 1

        return FakeModel()

    def test_none_max_new_tokens_does_not_crash_and_caps(self):
        # Regression: max_new_tokens=None used to raise "'>=' not supported between instances of
        # 'int' and 'NoneType'". It must now default to a finite budget and terminate.
        model = self._make_model(token_cycle=[1, 2, 3])
        out = model.generate([1, 2, 3], temperature=0)  # max_new_tokens defaults to 256
        self.assertEqual(model.tokenizer.last_ids[:3], [1, 2, 3])
        self.assertEqual(len(model.tokenizer.last_ids), 256)

    def test_explicit_max_new_tokens_stops(self):
        model = self._make_model(token_cycle=[1, 2, 3])
        model.generate([1], temperature=0, max_new_tokens=5)
        self.assertEqual(len(model.tokenizer.last_ids), 5)

    def test_zero_max_new_tokens_returns_empty(self):
        model = self._make_model(token_cycle=[1, 2, 3])
        model.generate([1], temperature=0, max_new_tokens=0)
        self.assertEqual(model.tokenizer.last_ids, [])

    def test_stops_before_appending_eos(self):
        # Cycle includes EOS at index 3; generation must stop at the first EOS and not include it.
        model = self._make_model(token_cycle=[1, 2, 3, self.EOS])
        model.generate([1], temperature=0, max_new_tokens=100)
        self.assertEqual(model.tokenizer.last_ids, [1, 2, 3])
        self.assertNotIn(self.EOS, model.tokenizer.last_ids)

    def test_temperature_and_eos_are_forwarded(self):
        model = self._make_model(token_cycle=[1, 2, 3])
        model.generate([1], temperature=0.7, max_new_tokens=2)
        self.assertEqual(model.seen_temperature, 0.7)
        self.assertEqual(model.seen_max, 2)
        self.assertIn(self.EOS, model.seen_eos)

    def test_negative_max_new_tokens_rejected(self):
        model = self._make_model(token_cycle=[1, 2, 3])
        with self.assertRaises(ValueError):
            model.generate([1], temperature=0, max_new_tokens=-1)


if __name__ == "__main__":
    unittest.main()