"""Zip everything Colab needs (code + cleaned data + sample apps + notebook) into colab_bundle.zip.

Upload colab_bundle.zip to Google Drive at MyDrive/tool2lora/ and open notebooks/colab_train.ipynb.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE = ["t2l", "data/v3_2", "sample_apps", "notebooks", "docs/PLAN.md"]

with zipfile.ZipFile(ROOT / "colab_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for inc in INCLUDE:
        p = ROOT / inc
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
print("wrote", ROOT / "colab_bundle.zip", f"{(ROOT / 'colab_bundle.zip').stat().st_size / 1e6:.1f} MB")
