"""Storage hardening tests: atomic shard/mmap writes, mmap validation, split manifest."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / 'airllm'

if 'airllm' not in sys.modules:
    _pkg = types.ModuleType('airllm')
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules['airllm'] = _pkg

from airllm.persist import model_persister as _persister_mod
from airllm.persist.safetensor_model_persister import SafetensorModelPersister

_persister_mod.model_persister = SafetensorModelPersister()

from airllm.utils import (  # noqa: E402
    SPLIT_MANIFEST_NAME,
    ngram_mmap_exists,
    open_ngram_mmap_table,
    persist_ngram_mmap,
    split_and_save_layers,
)

NGRAM = 'model.layers.1.ple.ngram_embedding'


def _build_ngram_checkpoint(root):
    root = Path(root)
    shard0 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    shard1 = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
    save_file({
        f'{NGRAM}.shard_0.weight': shard0,
        f'{NGRAM}.shard_1.weight': shard1,
    }, str(root / 'model-00001-of-00001.safetensors'))
    index = {
        f'{NGRAM}.shard_0.weight': 'model-00001-of-00001.safetensors',
        f'{NGRAM}.shard_1.weight': 'model-00001-of-00001.safetensors',
    }
    return index, torch.cat([shard0, shard1], dim=0)


class TestNgramMmapValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'ckpt'
        self.out = Path(self.tmp.name) / 'out'
        self.root.mkdir()
        self.out.mkdir()
        self.index, self.expected = _build_ngram_checkpoint(self.root)
        persist_ngram_mmap(NGRAM + '.', self.index, self.root, self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def test_written_table_and_meta_are_valid(self):
        self.assertTrue(ngram_mmap_exists(self.out, NGRAM + '.'))
        self.assertTrue(ngram_mmap_exists(self.out, NGRAM))
        self.assertTrue(torch.equal(open_ngram_mmap_table(self.out, NGRAM), self.expected))
        meta = json.loads((self.out / f'{NGRAM}.mmap.json').read_text(encoding='utf-8'))
        self.assertEqual(meta, {'rows': 6, 'cols': 4, 'dtype': 'fp32', 'nbytes': 6 * 4 * 4})
        # No temp files left behind.
        self.assertEqual([p.name for p in self.out.glob('*.tmp')], [])

    def test_truncated_data_file_is_rejected(self):
        raw = self.out / f'{NGRAM}.mmap'
        with open(raw, 'r+b') as handle:
            handle.truncate(raw.stat().st_size - 4)
        self.assertFalse(ngram_mmap_exists(self.out, NGRAM + '.'))
        with self.assertRaises(ValueError):
            open_ngram_mmap_table(self.out, NGRAM)

    def test_corrupt_metadata_is_rejected(self):
        meta_path = self.out / f'{NGRAM}.mmap.json'
        cases = [
            '{not json',
            json.dumps({'rows': 6, 'cols': 4, 'dtype': 'fp32'}),
            json.dumps({'rows': 0, 'cols': 4, 'dtype': 'fp32', 'nbytes': 0}),
            json.dumps({'rows': 6, 'cols': 4, 'dtype': 'int8', 'nbytes': 384}),
            json.dumps({'rows': 6, 'cols': 4, 'dtype': 'fp32', 'nbytes': 123}),
            json.dumps({'rows': 6, 'cols': 4, 'dtype': 'fp32', 'nbytes': 6 * 4 * 4}),
        ]
        for i, payload in enumerate(cases[:-1]):
            with self.subTest(case=i):
                meta_path.write_text(payload, encoding='utf-8')
                with self.assertRaises(ValueError):
                    open_ngram_mmap_table(self.out, NGRAM)
                self.assertFalse(ngram_mmap_exists(self.out, NGRAM + '.'))

    def test_missing_files_report_clear_errors(self):
        (self.out / f'{NGRAM}.mmap.json').unlink()
        with self.assertRaises(FileNotFoundError):
            open_ngram_mmap_table(self.out, NGRAM)
        (self.out / f'{NGRAM}.mmap').unlink()
        with self.assertRaises(FileNotFoundError):
            open_ngram_mmap_table(self.out, NGRAM)

    def test_mismatched_shard_columns_leaves_no_completion_marker(self):
        bad_root = Path(self.tmp.name) / 'bad'
        bad_root.mkdir()
        save_file({
            f'{NGRAM}.shard_0.weight': torch.zeros(2, 4),
            f'{NGRAM}.shard_1.weight': torch.zeros(2, 5),
        }, str(bad_root / 'model-00001-of-00001.safetensors'))
        bad_out = Path(self.tmp.name) / 'bad_out'
        bad_out.mkdir()
        index = {
            f'{NGRAM}.shard_0.weight': 'model-00001-of-00001.safetensors',
            f'{NGRAM}.shard_1.weight': 'model-00001-of-00001.safetensors',
        }
        with self.assertRaises(ValueError):
            persist_ngram_mmap(NGRAM + '.', index, bad_root, bad_out)
        self.assertFalse((bad_out / f'{NGRAM}.mmap.done').exists())
        self.assertFalse((bad_out / f'{NGRAM}.mmap.json').exists())
        self.assertFalse((bad_out / f'{NGRAM}.mmap').exists())
        self.assertEqual(list(bad_out.glob('*.tmp')), [])

    def test_existing_valid_mmap_is_not_rewritten(self):
        raw = self.out / f'{NGRAM}.mmap'
        before = raw.stat().st_mtime_ns
        persist_ngram_mmap(NGRAM + '.', self.index, self.root, self.out)
        self.assertEqual(raw.stat().st_mtime_ns, before)


def _make_simple_checkpoint(root):
    root = Path(root)
    tensors = {
        'model.embed_tokens.weight': torch.randn(8, 4),
        'model.layers.0.mlp.up_proj.weight': torch.randn(4, 4),
        'model.norm.weight': torch.ones(4),
        'lm_head.weight': torch.randn(8, 4),
    }
    save_file(tensors, str(root / 'model.safetensors'))
    return tensors


class TestSplitManifestAndAtomicWrites(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'ckpt'
        self.root.mkdir()
        self.tensors = _make_simple_checkpoint(self.root)
        self.out = Path(split_and_save_layers(self.root))

    def tearDown(self):
        self.tmp.cleanup()

    def test_manifest_lists_artifacts_with_matching_sizes(self):
        manifest_path = self.out / SPLIT_MANIFEST_NAME
        self.assertTrue(manifest_path.is_file())
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(data['version'], 1)
        self.assertIsNone(data['compression'])
        self.assertEqual(set(data['layers']), {
            'model.embed_tokens.',
            'model.layers.0.',
            'model.norm.',
            'lm_head.',
        })
        for layer, files in data['layers'].items():
            self.assertTrue(files, layer)
            for name, size in files.items():
                path = self.out / name
                self.assertTrue(path.is_file(), name)
                self.assertEqual(path.stat().st_size, size)
        self.assertEqual(list(self.out.glob('*.tmp')), [])
        self.assertFalse(any(p.name.endswith('.tmp') for p in self.out.iterdir()))

    def test_reuse_is_noop_when_manifest_matches(self):
        shard = self.out / 'model.layers.0.safetensors'
        before = shard.stat().st_mtime_ns
        again = split_and_save_layers(self.root)
        self.assertEqual(Path(again), self.out)
        self.assertEqual(shard.stat().st_mtime_ns, before)

    def test_corrupt_manifest_forces_rewrite_and_is_rebuilt(self):
        manifest_path = self.out / SPLIT_MANIFEST_NAME
        manifest_path.write_text('{broken', encoding='utf-8')
        shard = self.out / 'model.layers.0.safetensors'
        # Invalidate the just-written shard too, so a rewrite is observable.
        shard.write_bytes(b'garbage')
        again = Path(split_and_save_layers(self.root))
        self.assertEqual(again, self.out)
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(data['version'], 1)
        loaded = load_file(str(shard))
        self.assertTrue(torch.equal(loaded['model.layers.0.mlp.up_proj.weight'],
                                    self.tensors['model.layers.0.mlp.up_proj.weight']))

    def test_manifest_size_mismatch_rejects_cached_split(self):
        manifest_path = self.out / SPLIT_MANIFEST_NAME
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        first = next(iter(data['layers']['lm_head.']))
        data['layers']['lm_head.'][first] += 1
        manifest_path.write_text(json.dumps(data), encoding='utf-8')
        shard = self.out / 'lm_head.safetensors'
        before = shard.stat().st_mtime_ns
        split_and_save_layers(self.root)
        self.assertGreater(shard.stat().st_mtime_ns, before)
        # Rebuilt manifest matches the file again.
        rebuilt = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(rebuilt['layers']['lm_head.'][first], shard.stat().st_size)

    def test_failed_save_publishes_nothing_and_cleans_temp(self):
        persister = SafetensorModelPersister()
        target_dir = Path(self.tmp.name) / 'persist_fail'
        target_dir.mkdir()
        sd = {'model.layers.0.weight': torch.ones(2, 2)}
        with mock.patch(
            'airllm.persist.safetensor_model_persister.save_file',
            side_effect=RuntimeError('disk full'),
        ):
            with self.assertRaises(RuntimeError):
                persister.persist_model(sd, 'model.layers.0.', target_dir)
        self.assertEqual(list(target_dir.iterdir()), [])
        self.assertFalse(persister.model_persist_exist('model.layers.0.', target_dir))

    def test_successful_save_uses_atomic_replace(self):
        persister = SafetensorModelPersister()
        target_dir = Path(self.tmp.name) / 'persist_ok'
        target_dir.mkdir()
        sd = {'model.layers.0.weight': torch.ones(2, 2)}
        persister.persist_model(sd, 'model.layers.0.', target_dir)
        self.assertTrue(persister.model_persist_exist('model.layers.0.', target_dir))
        self.assertTrue((target_dir / 'model.layers.0.safetensors.done').is_file())
        self.assertEqual([p.name for p in target_dir.glob('*.tmp')], [])


if __name__ == '__main__':
    unittest.main()
