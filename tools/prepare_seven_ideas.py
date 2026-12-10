"""Prepare only the new, private feature sets required by the seven-idea comparison."""

import csv
import hashlib
import io
import json
from contextlib import nullcontext
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)
from torchvision.transforms import functional as TVF

from agelens.age_mlp import setup_torch
from agelens.farl import encode, file_sha256, load_encoder
from scripts.prepare_assets import ROOT
from tools.compare_lt18_gap import read_json
from tools.prepare_multiage_features import align_fgnet, split_rows

CACHE = ROOT / "runtime/age-seven-ideas"
JPEG_QUALITY = 20
JPEG_TRAIN_COUNT = 1536
EVAL_NAMES = ("clap_test", "fgnet_test")


def gallery(protocol):
    manifests = ROOT / "data/manifests"
    names = {
        "utk_train": "train.csv",
        "utk_selection": "val_select.csv",
        "utk_calibration": "val_calibration.csv",
        "utk_extra_train": "external/utkface-train_extra.csv",
        "utk_extra_eval": "external/utkface-evaluation_extra.csv",
    }
    proof = read_json(ROOT / "reports/data-sources/utkface.json")
    rows = {}
    for name, file in names.items():
        path = manifests / file
        expected = (
            proof["additional_splits"][name.removeprefix("utk_extra_").replace("eval", "evaluation")
                                       + "_extra"]["manifest_sha256"]
            if name.startswith("utk_extra_")
            else protocol["data_audit"]["manifest_sha256"][file]
        )
        if file_sha256(path) != expected:
            raise ValueError(f"Invalid manifest: {file}")
        with path.open(newline="", encoding="utf-8") as source:
            rows[name] = list(csv.DictReader(source))
    for name in ("clap_train", "clap_val", *EVAL_NAMES):
        rows[name] = split_rows(name)[1]
    return rows


def photo(row, archive=None, point_names=None):
    path = (ROOT / row["relative_path"]).resolve()
    if not path.is_relative_to((ROOT / "data/raw").resolve()):
        raise ValueError("Image outside private data directory")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
        raise ValueError("Image differs from manifest")
    with Image.open(io.BytesIO(content)) as raw:
        if archive is not None:
            name = point_names[f"fgnet/points/{path.stem.casefold()}.pts"]
            text = archive.read(name).decode("ascii")
            points = np.loadtxt(io.StringIO(text.split("{")[1].split("}")[0]))
            return align_fgnet(raw.convert("RGB"), points)
        return ImageOps.exif_transpose(raw).convert("RGB")


def load_weights(model, weights):
    path = ROOT / "models" / weights.url.rsplit("/", 1)[-1]
    if not file_sha256(path).startswith(path.stem.rsplit("-", 1)[-1]):
        raise ValueError("Official weights checksum prefix does not match")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model.eval().requires_grad_(False).cuda()


def compressed(image):
    with io.BytesIO() as stream:
        image.save(stream, format="JPEG", quality=JPEG_QUALITY)
        stream.seek(0)
        with Image.open(stream) as jpeg:
            return jpeg.convert("RGB")


def mask_background(images, segmenter, person_index):
    pixels = torch.stack([TVF.pil_to_tensor(im) for im in images]).cuda()
    x = TVF.normalize(pixels.float() / 255, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    person = segmenter(x)["out"].argmax(dim=1) == person_index
    axis = torch.linspace(-1, 1, 224, device="cuda")
    center = (axis[:, None] / 0.62) ** 2 + (axis[None, :] / 0.50) ** 2 <= 1
    keep = person | center
    neutral = torch.full_like(pixels, 127)
    changed = torch.where(keep[:, None], pixels, neutral)
    return [TVF.to_pil_image(x) for x in changed.cpu()], (~keep).float().mean(dim=(1, 2)).cpu().numpy()


def save(name, features, ages, **extras):
    if features.shape != (len(ages), 512) or not np.allclose(
        np.linalg.norm(features, axis=1), 1, atol=1e-5
    ):
        raise ValueError(f"Invalid frozen features: {name}")
    path = CACHE / f"{name}.npz"
    np.savez(path, features=features, age=ages, **extras)
    print(f"{name}: {len(ages)}", flush=True)
    return file_sha256(path)


def data_batch(rows, archive, point_names):
    return [photo(row, archive, point_names) for row in rows]


def prepare():
    setup_torch("cuda", 4)
    protocol = read_json(ROOT / "configs/protocol-v1.json")
    rows = gallery(protocol)
    CACHE.mkdir(parents=True, exist_ok=True)
    asset = read_json(ROOT / "configs/assets.json")["backbone"]
    encoder, transform, _ = load_encoder(
        ROOT / asset["path"], protocol["backbone"]["checkpoint_sha256"], "cuda"
    )
    fg_archive = ROOT / "data/raw/FGNET.zip"
    if file_sha256(fg_archive) != read_json(ROOT / "reports/data-sources/fgnet.json")["archive_sha256"]:
        raise ValueError("FG-NET archive hash mismatch")
    lraspp = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    segmenter = load_weights(lraspp_mobilenet_v3_large(weights_backbone=None), lraspp)
    files = {}
    train = rows["utk_train"] + rows["utk_extra_train"] + rows["clap_train"]
    rng = np.random.default_rng(42)
    indices = sorted(rng.choice(len(train), JPEG_TRAIN_COUNT, replace=False).tolist())
    subsets = {
        "jpeg_train": [train[i] for i in indices],
        **{name: rows[name] for name in EVAL_NAMES},
    }
    with ZipFile(fg_archive) as fg, torch.inference_mode():
        point_names = {name.casefold(): name for name in fg.namelist()}
        for name, subset in subsets.items():
            jpeg, stripped, removed = [], [], []
            for start in range(0, len(subset), 24):
                images = data_batch(
                    subset[start : start + 24], fg if name == "fgnet_test" else None, point_names
                )
                canonical = [transform.transforms[1](transform.transforms[0](im)) for im in images]
                jpeg.append(encode(encoder, torch.stack([transform(compressed(im)) for im in canonical])))
                if name != "jpeg_train":
                    masked, fractions = mask_background(canonical, segmenter, lraspp.meta["categories"].index("person"))
                    stripped.append(encode(encoder, torch.stack([transform(im) for im in masked])))
                    removed.append(fractions)
            ages = np.array([int(float(row["age"])) for row in subset])
            if name == "jpeg_train":
                files[name] = save(name, np.concatenate(jpeg), ages, indices=np.array(indices))
            else:
                files[f"jpeg_{name}"] = save(f"jpeg_{name}", np.concatenate(jpeg), ages)
                files[f"no_background_{name}"] = save(
                    f"no_background_{name}", np.concatenate(stripped), ages,
                    mask_fraction=np.concatenate(removed),
                )
    del encoder, segmenter
    torch.cuda.empty_cache()
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = load_weights(resnet18(), weights)
    model.fc = nn.Identity()
    transform = weights.transforms()
    with ZipFile(fg_archive) as fg, torch.inference_mode():
        for name, subset in rows.items():
            features = []
            archive_context = nullcontext(fg if name == "fgnet_test" else None)
            with archive_context as points:
                for start in range(0, len(subset), 64):
                    images = data_batch(subset[start : start + 64], points, point_names)
                    x = torch.stack([transform(im) for im in images]).cuda()
                    features.append(F.normalize(model(x), dim=1).cpu().numpy())
            ages = np.array([int(float(row["age"])) for row in subset])
            key = f"resnet_{name}"
            files[key] = save(key, np.concatenate(features), ages)
    (CACHE / "manifest.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")


def load(kind):
    path = CACHE / f"{kind}.npz"
    if file_sha256(path) != read_json(CACHE / "manifest.json")[kind]:
        raise ValueError("Seven-idea feature cache hash mismatch")
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


if __name__ == "__main__":
    prepare()
