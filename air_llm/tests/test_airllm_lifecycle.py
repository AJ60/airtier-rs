"""AirLLMBaseModel lifecycle: close(), hook removal, prefetch invalidation, rollback."""

import sys
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from accelerate.utils.modeling import set_module_tensor_to_device as _real_set_tensor

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / 'airllm'

if 'airllm' not in sys.modules:
    _pkg = types.ModuleType('airllm')
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules['airllm'] = _pkg

import airllm.airllm_base as base_mod  # noqa: E402
from airllm.airllm_base import AirLLMBaseModel  # noqa: E402


def _bare_model():
    obj = AirLLMBaseModel.__new__(AirLLMBaseModel)
    obj._closed = False
    obj._executor = None
    obj._prefetch_future = None
    obj._prefetched_idx = None
    obj._streamed_modules = []
    obj._expert_modules = []
    obj._forward_hook_handles = []
    obj._expert_hook_handles = []
    obj._mmap_tables = []
    return obj


class TestClose(unittest.TestCase):
    def test_close_is_idempotent_and_releases_resources(self):
        obj = _bare_model()
        calls = []

        class FakeExecutor:
            def shutdown(self, wait=True, cancel_futures=False):
                calls.append((wait, cancel_futures))

        obj._executor = FakeExecutor()
        fut = Future()
        obj._prefetch_future = fut
        obj._prefetched_idx = 3
        obj._mmap_tables = [torch.zeros(2, 2)]

        module = nn.Linear(2, 2)
        fired = []
        handle = module.register_forward_pre_hook(lambda m, args: fired.append(1))
        obj._forward_hook_handles.append(handle)

        obj.close()
        obj.close()  # idempotent

        self.assertTrue(obj._closed)
        self.assertTrue(fut.cancelled())
        self.assertIsNone(obj._prefetch_future)
        self.assertIsNone(obj._prefetched_idx)
        self.assertIsNone(obj._executor)
        self.assertEqual(calls, [(False, True)])
        self.assertEqual(obj._mmap_tables, [])
        module(torch.zeros(1, 2))
        self.assertEqual(fired, [], "hook was not removed by close()")

    def test_context_manager_closes_and_rejects_later_calls(self):
        obj = _bare_model()
        with obj as entered:
            self.assertIs(entered, obj)
        self.assertTrue(obj._closed)
        with self.assertRaises(RuntimeError):
            obj.generate(input_ids=torch.zeros(1, 2, dtype=torch.long))
        with self.assertRaises(RuntimeError):
            obj(torch.zeros(1, 2))

    def test_leftover_weights_are_evicted_after_failed_forward(self):
        obj = _bare_model()
        obj.model = object()
        module = types.SimpleNamespace(_airllm_moved=['a.weight', 'a.bias'])
        obj._streamed_modules = [module]
        record = []

        def fake_set(model, name, device, **kwargs):
            record.append((model, name, device))

        with mock.patch.object(base_mod, 'set_module_tensor_to_device', side_effect=fake_set):
            with mock.patch.object(base_mod, 'clean_memory') as clean:
                obj._release_leftover_weights()
                self.assertTrue(clean.called)
        self.assertEqual(record, [(obj.model, 'a.weight', 'meta'), (obj.model, 'a.bias', 'meta')])
        self.assertEqual(module._airllm_moved, [])


class TestPrefetchHooks(unittest.TestCase):
    def _prepare(self):
        obj = _bare_model()
        obj.prefetching = True
        obj.device = torch.device('cpu')
        loaded = []
        obj._load_streamed_layer = lambda idx: loaded.append(idx) or {'direct': idx}
        obj.move_layer_to_device = lambda sd: [k for k in sd]
        obj._next_streamed_idx = lambda idx: None
        return obj, loaded

    def test_matching_prefetch_is_consumed_and_cleared(self):
        obj, loaded = self._prepare()
        fut = Future()
        fut.set_result({'prefetched': True})
        obj._prefetch_future = fut
        obj._prefetched_idx = 3
        module = types.SimpleNamespace(_airllm_idx=3)
        obj._pre_hook(module, ())
        self.assertEqual(module._airllm_moved, ['prefetched'])
        self.assertEqual(loaded, [])
        self.assertIsNone(obj._prefetch_future)
        self.assertIsNone(obj._prefetched_idx)

    def test_stale_prefetch_is_discarded_not_used(self):
        obj, loaded = self._prepare()
        fut = Future()
        obj._prefetch_future = fut
        obj._prefetched_idx = 5
        module = types.SimpleNamespace(_airllm_idx=3)
        obj._pre_hook(module, ())
        self.assertTrue(fut.cancelled())
        self.assertEqual(module._airllm_moved, ['direct'])
        self.assertEqual(loaded, [3])
        self.assertIsNone(obj._prefetch_future)
        self.assertIsNone(obj._prefetched_idx)

    def test_next_layer_is_prefetched_after_load(self):
        obj, loaded = self._prepare()
        obj._next_streamed_idx = lambda idx: 4

        class FakeExecutor:
            def submit(self, fn, idx):
                fut = Future()
                fut.set_result(fn(idx))
                return fut

        obj._executor = FakeExecutor()
        module = types.SimpleNamespace(_airllm_idx=3)
        obj._pre_hook(module, ())
        self.assertEqual(module._airllm_moved, ['direct'])
        self.assertEqual(obj._prefetched_idx, 4)
        self.assertIsNotNone(obj._prefetch_future)
        self.assertEqual(obj._prefetch_future.result(), {'direct': 4})
        self.assertEqual(loaded, [3, 4])


class TestMoveLayerRollback(unittest.TestCase):
    def test_failed_load_rolls_back_already_moved_params(self):
        class Two(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(2, 2, bias=False, device='meta')
                self.b = nn.Linear(2, 2, bias=False, device='meta')

        model = Two()
        obj = _bare_model()
        obj.model = model
        obj.hf_quantizer = None
        obj._cpu_resident_params = set()
        obj.layer_names_dict = {}
        obj.running_device = 'cpu'
        obj.running_dtype = torch.float32
        state = {
            'a.weight': torch.ones(2, 2),
            'b.weight': torch.ones(2, 2),
        }

        def flaky_set(m, name, device, **kwargs):
            if name == 'b.weight' and device == 'cpu':
                raise RuntimeError('simulated placement failure')
            return _real_set_tensor(m, name, device, **kwargs)

        with mock.patch.object(base_mod, 'set_module_tensor_to_device', side_effect=flaky_set):
            with self.assertRaises(RuntimeError):
                AirLLMBaseModel.move_layer_to_device(obj, state)

        self.assertEqual(model.a.weight.device.type, 'meta')
        self.assertEqual(model.b.weight.device.type, 'meta')


if __name__ == '__main__':
    unittest.main()
