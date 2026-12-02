import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.build_colab_bundle import DATA_FILES, build_bundle


class ColabBundleTests(unittest.TestCase):
    def test_bundle_includes_only_code_requirements_and_required_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src/comparison.py").write_text("# fixture\n")
            (root / "src/__init__.py").write_text("")
            (root / "requirements-colab.txt").write_text("numpy==2.3.4\n")
            data = root / "data/processed/diabetes"
            data.mkdir(parents=True)
            for name in (*DATA_FILES, "X_test.npz", "y_test.csv", "preprocessor.joblib"):
                (data / name).write_bytes(b"fixture")
            (root / ".env").write_text("secret fixture excluded")
            with zipfile.ZipFile(build_bundle(root, root / "output")) as archive:
                manifest = json.loads(archive.read("bundle_manifest.json"))
                self.assertEqual(set(archive.namelist()), set(manifest["files"]) | {"bundle_manifest.json"})
                self.assertEqual(len(manifest["files"]), len(DATA_FILES) + 3)
                for name, digest in manifest["files"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
                self.assertFalse(any("test" in name or ".env" in name or name.endswith(".joblib")
                                     for name in archive.namelist()))
            full_path = build_bundle(root, root / "output-full", full_train=True)
            self.assertEqual(full_path.name, "colab_full_project.zip")
            with zipfile.ZipFile(full_path) as archive:
                self.assertEqual(json.loads(archive.read("bundle_manifest.json"))["preset"],
                                 "full-train-v3.5-fast")

    def test_missing_preprocessed_split_fails_before_building_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                build_bundle(root, root / "output")
            self.assertFalse((root / "output/colab_project.zip").exists())
