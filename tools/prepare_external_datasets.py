"""Prepare private AgeLens datasets without modifying any existing UTKFace split."""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps

from agelens.farl import file_sha256
from scripts.prepare_assets import ROOT
from tools.expanded_age_data import inventory

RAW = ROOT / "data/raw"
MANIFESTS = ROOT / "data/manifests/external"
REPORTS = ROOT / "reports/data-sources"
CLAP_SPLITS = (("train", "train", 4113), ("valid", "validation", 1500), ("test", "test", 1978))
FG_NAME = re.compile(r"(\d{3})a(\d{2})[a-z]*\.jpg", re.IGNORECASE)


def index_archive(archive):
    files = {}
    for info in archive.infolist():
        if info.is_dir() or info.filename.startswith("__MACOSX/"):
            continue
        name = PurePosixPath(info.filename)
        if name in files or name.is_absolute() or ".." in name.parts or "\\" in info.filename:
            raise ValueError("Duplicate or unsafe archive member")
        files[name] = info
    return files


def clap_records(archive, files):
    for official, split, expected in CLAP_SPLITS:
        label_files = [name for name in files if name.name == f"gt_avg_{official}.csv"]
        if len(label_files) != 1:
            raise ValueError(f"Missing or ambiguous APPA-REAL age labels for {official}")
        label_path = label_files[0]
        text = archive.read(files[label_path]).decode("utf-8-sig")
        labels = list(csv.DictReader(io.StringIO(text)))
        if len(labels) != expected or len({row["file_name"] for row in labels}) != expected:
            raise ValueError(f"Unexpected APPA-REAL population for {official}")
        for row in labels:
            filename = row["file_name"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.jpe?g", filename, re.IGNORECASE):
                raise ValueError("Invalid APPA-REAL filename")
            raw = label_path.parent / official / filename
            crop = raw.with_name(f"{filename}_face.jpg")
            if raw not in files:
                raise ValueError(f"Missing APPA-REAL original image in {official}")
            member = crop if crop in files else raw
            age = float(row["real_age"])
            if not age.is_integer() or not 0 <= age <= 101:
                raise ValueError("Unusable chronological-age label")
            yield split, member, int(age), "", "crop" if member == crop else "original"


def fg_records(_archive, files):
    found = []
    for member in sorted(files):
        if member.parts[:-1] != ("FGNET", "images"):
            continue
        match = FG_NAME.fullmatch(member.name)
        if not match:
            raise ValueError("Unexpected FG-NET image filename")
        subject, age = match.groups()
        found.append(("test_external", member, int(age), subject, "original"))
    if len(found) != 1002 or len({r[3] for r in found}) != 82:
        raise ValueError("Incomplete FG-NET dataset")
    yield from found


DATASETS = {
    "clap2016": (
        "appa-real-release.zip",
        "https://data.chalearnlap.cvc.uab.cat/AppaRealAge/appa-real-release.zip",
        clap_records,
    ),
    "fgnet": ("FGNET.zip", "https://yanweifu.github.io/FG_NET_data/FGNET.zip", fg_records),
}


def hash_image(content):
    with Image.open(io.BytesIO(content)) as image:
        image.verify()
    with Image.open(io.BytesIO(content)) as image:
        pixels = ImageOps.exif_transpose(image).convert("RGB")
        width, height = pixels.size
        return hashlib.sha256(struct.pack(">II", width, height) + pixels.tobytes()).hexdigest()


def clap_fit_manifest():
    def read(split):
        with (MANIFESTS / f"clap2016-{split}.csv").open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    original = read("train")
    held_out = {row["pixel_sha256"] for split in ("validation", "test") for row in read(split)}
    eligible = [row for row in original if row["pixel_sha256"] not in held_out]
    path = MANIFESTS / "clap2016-train_eligible.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(original[0]))
        writer.writeheader()
        writer.writerows(eligible)
    return {
        "photos": len(eligible),
        "removed_exact_matches_to_own_holdouts": len(original) - len(eligible),
        "manifest_sha256": file_sha256(path),
    }


def import_data(dataset, utk_pixels):
    filename, source, parser = DATASETS[dataset]
    src = RAW / filename
    rows = defaultdict(list)
    pixel_groups = defaultdict(set)
    with ZipFile(src) as archive:
        files = index_archive(archive)
        for split, member, age, subject, image_kind in parser(archive, files):
            info = files[member]
            if info.flag_bits & 1 or info.file_size > 32 * 1024 * 1024:
                raise ValueError("Encrypted or oversized image")
            content = archive.read(info)
            image_hash = hashlib.sha256(content).hexdigest()
            pixel_hash = hash_image(content)
            out = RAW / dataset / split / member.name
            if not out.resolve().is_relative_to(RAW.resolve()):
                raise ValueError("Image destination escaped raw data directory")
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                if file_sha256(out) != image_hash:
                    raise ValueError("Will not overwrite a different existing image")
            else:
                out.write_bytes(content)
            rows[split].append({
                "relative_path": out.relative_to(ROOT).as_posix(),
                "source": dataset,
                "split": split,
                "age": age,
                "subject": subject,
                "image_kind": image_kind,
                "image_sha256": image_hash,
                "pixel_sha256": pixel_hash,
            })
            pixel_groups[pixel_hash].add(split)

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, records in rows.items():
        if len({r["relative_path"] for r in records}) != len(records):
            raise ValueError("Duplicate output paths within data split")
        path = MANIFESTS / f"{dataset}-{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary[split] = {
            "photos": len(records),
            "ages_15_to_25": sum(15 <= r["age"] <= 25 for r in records),
            "under_18": sum(r["age"] < 18 for r in records),
            "image_kinds": dict(Counter(r["image_kind"] for r in records)),
            "exact_pixel_matches_with_utkface": sum(
                r["pixel_sha256"] in utk_pixels for r in records
            ),
            "manifest_sha256": file_sha256(path),
        }
    result = {
        "dataset": dataset,
        "source_url": source,
        "archive_sha256": file_sha256(src),
        "photos_total": sum(r["photos"] for r in summary.values()),
        "splits": summary,
        "exact_pixel_groups_crossing_own_splits": sum(len(s) > 1 for s in pixel_groups.values()),
        "models_trained_or_evaluated": False,
    }
    if dataset == "clap2016":
        result["fit_manifest"] = clap_fit_manifest()
    (REPORTS / f"{dataset}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


def index_utkface():
    protocol_path = ROOT / "configs/protocol-v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "reports/task04/audit_summary.json").read_text(encoding="utf-8"))
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    added = {}
    for split, rows in zip(("train_extra", "evaluation_extra"), inventory(protocol), strict=True):
        path = MANIFESTS / f"utkface-{split}.csv"
        fields = ["sample_id", "relative_path", "age", "duplicate_group", "image_sha256"]
        rows.loc[:, fields].assign(split=split).to_csv(path, index=False, lineterminator="\n")
        added[split] = {"photos": len(rows), "manifest_sha256": file_sha256(path)}
    frozen = protocol["data_audit"]["split_sizes"]
    if sum(frozen.values()) + sum(row["photos"] for row in added.values()) != audit["eligible_before_cap"]:
        raise ValueError("UTKFace eligible inventory is incomplete")
    report = {
        "dataset": "utkface",
        "photos_on_download": audit["files_audited"],
        "photos_eligible": audit["eligible_before_cap"],
        "photos_excluded": audit["files_audited"] - audit["eligible_before_cap"],
        "frozen_splits": frozen,
        "additional_splits": added,
        "reserved_test_rows_read": 0,
        "models_trained_or_evaluated": False,
    }
    (REPORTS / "utkface.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("utkface", *DATASETS))
    args = parser.parse_args()
    with (ROOT / "data/manifests/audit.csv").open(newline="", encoding="utf-8") as stream:
        utk_pixels = {r["pixel_sha256"] for r in csv.DictReader(stream) if r["pixel_sha256"]}
    for dataset in args.datasets:
        if dataset == "utkface":
            index_utkface()
        else:
            import_data(dataset, utk_pixels)


if __name__ == "__main__":
    main()
