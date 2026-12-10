"""Install an authorized local R0 checkpoint without loading its contents."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(source, target, expected):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if digest(source) != expected:
        raise ValueError("Arquivo de origem diferente do R0 aprovado.")
    if target.exists():
        if digest(target) != expected:
            raise ValueError("Destino existente difere do aprovado; nada foi sobrescrito.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "verified.pt"
        shutil.copyfile(source, staged)
        if digest(staged) != expected:
            raise ValueError("A copia nao passou na verificacao.")
        # On Windows rename refuses to overwrite; on POSIX link has that guarantee.
        if os.name == "nt":
            staged.rename(target)
        else:
            target.hardlink_to(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    expected = json.loads((ROOT / "configs/deployment-selection-v1.json").read_bytes())["deployment"]["checkpoint_sha256"]
    install(parser.parse_args().source, ROOT / "models/serving/age_mlp.pt", expected)
    print("Checkpoint R0 conferido:", expected)
