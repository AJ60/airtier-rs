

import os
from pathlib import Path
from .model_persister import ModelPersister
from safetensors.torch import load_file, save_file


def _atomic_touch(path):
    """Create an empty completion marker atomically."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


class SafetensorModelPersister(ModelPersister):

    def __init__(self, *args, **kwargs):
        super(SafetensorModelPersister, self).__init__(*args, **kwargs)

    @staticmethod
    def _stem(layer_name):
        layer_name = str(layer_name)
        return layer_name[:-1] if layer_name.endswith('.') else layer_name

    def model_persist_exist(self, layer_name, saving_path):
        saving_path = Path(saving_path)
        stem = self._stem(layer_name)
        mmap_exists = (saving_path / (stem + '.mmap')).is_file()
        mmap_done = (saving_path / (stem + '.mmap.done')).is_file()
        if mmap_exists and mmap_done:
            return True

        safetensor_exists = (saving_path / (stem + '.safetensors')).is_file()
        done_marker_exists = (saving_path / (stem + '.safetensors.done')).is_file()

        return safetensor_exists and done_marker_exists

    def persist_model(self, state_dict, layer_name, saving_path):
        saving_path = Path(saving_path)
        stem = self._stem(layer_name)
        target = saving_path / (stem + '.safetensors')
        marker = saving_path / (stem + '.safetensors.done')
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            save_file(state_dict, str(tmp))
            # Publish the shard atomically, then its completion marker. A crash before the
            # marker leaves a file that model_persist_exist() rejects, so a later split rewrites
            # it instead of trusting a truncated shard.
            os.replace(tmp, target)
            _atomic_touch(marker)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
        print(f"saved as: {target}")

    def load_model(self, layer_name, path):
        layer_state_dict = load_file(
            Path(path) / (self._stem(layer_name) + ".safetensors"), device="cpu")
        return layer_state_dict
