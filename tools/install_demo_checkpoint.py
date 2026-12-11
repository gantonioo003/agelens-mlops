"""Install an approved combined or legacy R0 checkpoint after verifying its SHA-256."""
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
        raise ValueError("Arquivo de origem diferente do checkpoint aprovado.")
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
    src = parser.parse_args().source
    with src.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    combined = json.loads((ROOT / "configs/deployment-combined.json").read_bytes())["checkpoint_sha256"]
    r0 = json.loads((ROOT / "configs/deployment-selection-v1.json").read_bytes())["deployment"]["checkpoint_sha256"]
    targets = {r0: "age_mlp.pt", combined: "head.pt"}
    if digest not in targets:
        parser.error("SHA-256 nao corresponde a nenhum modelo aprovado.")
    install(src, ROOT / "models/serving" / targets[digest], digest)
    print("Checkpoint conferido:", targets[digest], digest)
