"""Extract frozen FaRL features for the official CLAP2016 splits and FG-NET external test."""

import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps

from agelens.age_mlp import setup_torch
from agelens.farl import encode, file_sha256, load_encoder
from scripts.prepare_assets import ROOT
from tools.compare_lt18_gap import read_json

CACHE = ROOT / "runtime/multiage-two-bases"
MANIFESTS = ROOT / "data/manifests/external"
SPLITS = {
    "clap_train": ("clap2016-train_eligible.csv", "clap2016", "train", 4112),
    "clap_val": ("clap2016-validation.csv", "clap2016", "validation", 1500),
    "clap_test": ("clap2016-test.csv", "clap2016", "test", 1978),
    "fgnet_test": ("fgnet-test_external.csv", "fgnet", "test_external", 1002),
}


def align_fgnet(image, landmarks):
    # Level the eyes, then crop the landmark extent with a 40% context margin.
    left, right = landmarks[36:42].mean(0), landmarks[42:48].mean(0)
    middle = (left + right) / 2
    dx, dy = right - left
    radians = np.arctan2(dy, dx)
    c, s = np.cos(radians), np.sin(radians)
    aligned = (landmarks - middle) @ np.array([[c, -s], [s, c]])
    lo, hi = aligned.min(0), aligned.max(0)
    size = 1.4 * max(hi - lo)
    x0, y0 = (lo + hi - size) / 2
    origin = middle + np.array([c * x0 - s * y0, s * x0 + c * y0])
    a = size / 224
    return image.transform(
        (224, 224), Image.Transform.AFFINE,
        (a * c, -a * s, origin[0], a * s, a * c, origin[1]),
        resample=Image.Resampling.BICUBIC,
    )


def load_image(row, points, names, preprocess):
    path = (ROOT / row["relative_path"]).resolve()
    allowed = (ROOT / "data/raw" / row["source"] / row["split"]).resolve()
    if path.parent != allowed:
        raise ValueError("Image path escaped the designated external split")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
        raise ValueError("Image differs from verified manifest")
    with Image.open(io.BytesIO(content)) as source:
        if points is None:
            image = ImageOps.exif_transpose(source).convert("RGB")
        else:
            values = points.read(names[f"fgnet/points/{path.stem.casefold()}.pts"]).decode("ascii")
            landmarks = np.loadtxt(io.StringIO(values.split("{")[1].split("}")[0]))
            if landmarks.shape != (68, 2) or not np.isfinite(landmarks).all():
                raise ValueError("Invalid FG-NET landmarks")
            image = align_fgnet(source.convert("RGB"), landmarks)
        return preprocess(image)


def split_rows(name):
    filename, source, role, n = SPLITS[name]
    path = MANIFESTS / filename
    proof = read_json(ROOT / "reports/data-sources" / f"{source}.json")
    expected = proof["fit_manifest"] if name == "clap_train" else proof["splits"][role]
    if file_sha256(path) != expected["manifest_sha256"]:
        raise ValueError("External dataset manifest changed")
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != n or any(row["source"] != source or row["split"] != role for row in rows):
        raise ValueError("External split source/role mismatch")
    return path, rows


def prepare():
    setup_torch("cuda", 4)
    protocol = read_json(ROOT / "configs/protocol-v1.json")
    asset = read_json(ROOT / "configs/assets.json")["backbone"]
    encoder, preprocess, _ = load_encoder(
        ROOT / asset["path"], protocol["backbone"]["checkpoint_sha256"], "cuda"
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "data/raw/FGNET.zip"
    if file_sha256(archive) != read_json(ROOT / "reports/data-sources/fgnet.json")["archive_sha256"]:
        raise ValueError("FG-NET archive changed")
    files = {}
    with ZipFile(archive) as points:
        names = {name.casefold(): name for name in points.namelist()}
        for row in split_rows("fgnet_test")[1]:
            stem = row["relative_path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
            if f"fgnet/points/{stem.casefold()}.pts" not in names:
                raise ValueError("Missing FG-NET landmark file")
        for name in SPLITS:
            manifest, rows = split_rows(name)
            data = []
            for start in range(0, len(rows), 24):
                batch = [
                    load_image(row, points if name == "fgnet_test" else None, names, preprocess)
                    for row in rows[start : start + 24]
                ]
                data.append(encode(encoder, torch.stack(batch)))
                if start % 1200 == 0:
                    print(name, min(start + len(batch), len(rows)), "/", len(rows), flush=True)
            out = CACHE / f"{name}.npz"
            features = np.concatenate(data)
            if features.shape != (len(rows), 512) or not np.allclose(
                np.linalg.norm(features, axis=1), 1, atol=1e-5
            ):
                raise ValueError("Unexpected external frozen features")
            np.savez(out, features=features, age=np.array([int(r["age"]) for r in rows]))
            files[name] = {"features": file_sha256(out), "manifest": file_sha256(manifest)}
            print(f"{name}: verified {len(rows)}", flush=True)
    (CACHE / "manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")


def load_split(name):
    path = CACHE / f"{name}.npz"
    expected = read_json(CACHE / "manifest.json")[name]
    manifest, _ = split_rows(name)
    if file_sha256(path) != expected["features"] or file_sha256(manifest) != expected["manifest"]:
        raise ValueError("External feature cache changed")
    with np.load(path, allow_pickle=False) as data:
        return data["features"], data["age"]


if __name__ == "__main__":
    prepare()
