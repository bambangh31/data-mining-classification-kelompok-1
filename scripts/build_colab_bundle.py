"""Buat ZIP kode dan split train/validation untuk notebooks/04_colab_gpu.ipynb."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ("metadata.json", "X_train.npz", "X_validation.npz", "y_train.csv",
              "y_validation.csv", "ids_train.csv", "ids_validation.csv")


def build_bundle(root, output, full_train=False):
    paths = sorted((root / "src").glob("*.py"))
    paths += [root / "requirements-colab.txt"]
    paths += [root / "data/processed/diabetes" / name for name in DATA_FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Berkas belum tersedia: {path}. Jalankan preprocessing terlebih dahulu.")
    if not any(path.name == "comparison.py" for path in paths):
        raise FileNotFoundError("src/comparison.py tidak tersedia.")
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("colab_full_project.zip" if full_train else "colab_project.zip")
    manifest = {"format_version": 1, "purpose": "four-model validation comparison; no test matrices",
                "preset": "full-train-v3.5-fast" if full_train else "subset-v2",
                "files": {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in paths}}
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
    for name in ("04_colab_gpu.ipynb", "05_colab_full_train.ipynb"):
        notebook = root / "notebooks" / name
        if notebook.exists() and notebook.resolve() != (output / notebook.name).resolve():
            shutil.copy2(notebook, output / notebook.name)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--full-train", action="store_true")
    args = parser.parse_args()
    output = args.output or ROOT / ("output/colab-full" if args.full_train else "output/colab")
    path = build_bundle(ROOT, output, full_train=args.full_train)
    print(f"Paket siap: {path} ({path.stat().st_size / 1024 ** 2:.2f} MiB)")
    notebook = "05_colab_full_train.ipynb" if args.full_train else "04_colab_gpu.ipynb"
    print(f"Buka notebooks/{notebook} di Google Colab, lalu unggah ZIP saat diminta.")


if __name__ == "__main__":
    main()
