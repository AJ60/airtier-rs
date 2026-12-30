import os
import tempfile
import unittest
from pathlib import Path

from airllm.utils import remove_real_and_linked_file


class TestRemoveRealAndLinkedFile(unittest.TestCase):
    """``remove_real_and_linked_file`` used to delete a symlink's *target* (corrupting shared HF
    cache blobs) and raised ``FileNotFoundError`` on regular files because it removed the resolved
    path twice. It must now unlink only the given path, never follow symlinks, and be idempotent.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, content=b"data"):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        return p

    def test_regular_file_is_deleted_without_error(self):
        # Regression: the old code removed the resolved path twice -> FileNotFoundError on the
        # second remove even though the file was a plain file, not a symlink.
        p = self._write("model.safetensors")
        remove_real_and_linked_file(p)
        self.assertFalse(p.exists())

    def test_accepts_str_and_path(self):
        p = self._write("a.bin")
        remove_real_and_linked_file(str(p))
        self.assertFalse(p.exists())

        p2 = self._write("b.bin")
        remove_real_and_linked_file(Path(p2))
        self.assertFalse(p2.exists())

    def test_missing_path_is_idempotent(self):
        missing = self.dir / "does_not_exist.bin"
        # Must not raise; re-running a split with delete_original=True hits this path.
        remove_real_and_linked_file(missing)
        self.assertFalse(missing.exists())

    def test_symlink_target_is_not_deleted(self):
        # The critical safety property: deleting the link must leave the shared blob intact.
        target = self._write("blobs/shared.blob", b"shared-content")
        link = self.dir / "snapshots" / "model.safetensors"
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as ex:  # Windows without dev mode / admin
            self.skipTest(f"symlink creation unavailable on this platform: {ex}")

        remove_real_and_linked_file(link)
        self.assertFalse(link.exists(), "symlink should be removed")
        self.assertTrue(target.exists(), "symlink TARGET must survive (shared cache blob)")
        self.assertEqual(target.read_bytes(), b"shared-content")

    def test_hardlink_only_drops_that_entry(self):
        target = self._write("original.bin", b"payload")
        link = self.dir / "hardlink.bin"
        try:
            os.link(target, link)
        except (OSError, NotImplementedError) as ex:
            self.skipTest(f"hardlink creation unavailable on this platform: {ex}")

        remove_real_and_linked_file(link)
        self.assertFalse(link.exists())
        self.assertTrue(target.exists(), "the other hardlink must survive")
        self.assertEqual(target.read_bytes(), b"payload")

    def test_directory_is_reported_not_raised(self):
        d = self.dir / "somedir"
        d.mkdir()
        # unlink on a directory raises IsADirectoryError (an OSError); the helper must warn, not raise.
        remove_real_and_linked_file(d)
        self.assertTrue(d.exists(), "helper should not have removed the directory")


if __name__ == "__main__":
    unittest.main()