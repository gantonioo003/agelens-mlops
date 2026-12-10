"""Prepare all eligible off-cap UTKFace photos for an expanded development comparison."""

import json

import numpy as np
import pandas as pd

from agelens.age_mlp import setup_torch
from agelens.farl import file_sha256, load_encoder
from scripts.audit_data import grouped_folds, make_strata
from scripts.prepare_assets import ROOT
from tools.compare_lt18_gap import extra_rows, extract, read_json

CACHE = ROOT / "runtime/expanded-age"


def inventory(protocol):
    path = ROOT / "data/manifests/audit.csv"
    if file_sha256(path) != protocol["data_audit"]["manifest_sha256"]["audit.csv"]:
        raise ValueError("Frozen audit hash changed")
    audit = pd.read_csv(path)
    _, previous_train, previous_panel = extra_rows(protocol)
    group = "duplicate_group"
    occupied = audit.loc[audit.selected, group]
    pool = audit.loc[
        ~audit.selected
        & audit.label_valid
        & audit.image_valid
        & audit.exclusion_reason.eq("outside_sample_cap")
        & ~audit[group].isin(occupied)
    ].sort_values("sample_id")
    fixed_train = pool[group].isin(previous_train[group])
    fixed_panel = pool[group].isin(previous_panel[group])
    remaining = pool[~(fixed_panel | fixed_train)]
    strata = make_strata(remaining, protocol["splits"]["fallback_age_boundaries"])
    folds = grouped_folds(remaining, 5, 42, strata)
    panel = fixed_panel | pool.index.isin(folds[folds.eq(0)].index)
    fit_rows, eval_rows = pool.loc[~panel], pool.loc[panel]
    if (
        set(fit_rows[group]) & set(eval_rows[group])
        or not set(previous_train.sample_id) <= set(fit_rows.sample_id)
        or not set(previous_panel.sample_id) <= set(eval_rows.sample_id)
    ):
        raise ValueError("Development groups overlap or previous assignments changed")
    return fit_rows, eval_rows


def prepare():
    setup_torch("cuda", 4)
    protocol = read_json(ROOT / "configs/protocol-v1.json")
    train, evaluation = inventory(protocol)
    print(f"Extra train: {len(train)}; extra evaluation: {len(evaluation)}", flush=True)
    asset = read_json(ROOT / "configs/assets.json")["backbone"]
    encoder, preprocess, _ = load_encoder(
        ROOT / asset["path"], protocol["backbone"]["checkpoint_sha256"], "cuda"
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in (("train", train), ("eval", evaluation)):
        chunks = []
        for start in range(0, len(rows), 512):
            chunks.append(extract(rows.iloc[start : start + 512], encoder, preprocess, 24))
            print(f"{name}: {min(start + 512, len(rows))}/{len(rows)}", flush=True)
        features = np.concatenate(chunks)
        if features.shape != (len(rows), 512) or not np.allclose(
            np.linalg.norm(features, axis=1), 1, atol=1e-5
        ):
            raise ValueError("Invalid supplemental features")
        out = CACHE / f"{name}.npz"
        np.savez(out, features=features, age=rows.age.to_numpy(dtype=np.int64))
        files[out.name] = file_sha256(out)
    (CACHE / "manifest.json").write_text(
        json.dumps({
            "protocol_sha256": file_sha256(ROOT / "configs/protocol-v1.json"),
            "files": files,
            "reserved_test_used": False,
        }),
        encoding="utf-8",
    )


def load_extra(name):
    meta = read_json(CACHE / "manifest.json")
    path = CACHE / f"{name}.npz"
    if (
        meta["protocol_sha256"] != file_sha256(ROOT / "configs/protocol-v1.json")
        or meta["files"][path.name] != file_sha256(path)
        or meta["reserved_test_used"]
    ):
        raise ValueError("Invalid extra features manifest")
    with np.load(path, allow_pickle=False) as data:
        return data["features"], data["age"]


if __name__ == "__main__":
    prepare()
