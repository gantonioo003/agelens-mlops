"""Compare masking and including ages 15-20, using local development data only."""

import argparse
import hashlib
import json
from statistics import mean, stdev

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from agelens.age_mlp import setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import encode, file_sha256, load_encoder
from agelens.multi_age import (
    COMMON_THRESHOLDS,
    age_gap_bounds,
    binary_probabilities,
    binary_targets,
    masked_bce,
    paired_draws,
    paired_model,
)
from scripts.extract_features import image_tensor
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point

AGES = range(15, 26)
CAP = 20
EPOCHS = 40
LT18 = COMMON_THRESHOLDS.index(18)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extra_rows(protocol):
    path = ROOT / "data/manifests/audit.csv"
    if file_sha256(path) != protocol["data_audit"]["manifest_sha256"]["audit.csv"]:
        raise ValueError("Frozen audit hash changed")
    audit = pd.read_csv(path)
    used_groups = set(audit.loc[audit.selected, "duplicate_group"])
    pool = audit.loc[
        audit.age.between(15, 25)
        & ~audit.selected
        & audit.image_valid
        & audit.label_valid
        & audit.exclusion_reason.eq("outside_sample_cap")
        & ~audit.duplicate_group.isin(used_groups)
    ].sort_values("sample_id")
    # Take at most one eligible image per group, then allocate the panel before training.
    pool = pool.sample(frac=1, random_state=42).drop_duplicates("duplicate_group")
    panel = pool.groupby("age", sort=True).head(CAP)
    train = pool.drop(panel.index).groupby("age", sort=True).head(CAP)
    if set(train.duplicate_group) & set(panel.duplicate_group):
        raise ValueError("Supplemental groups overlap")
    if any(len(rows) == 0 for rows in (train, panel)):
        raise ValueError("Missing supplemental data")
    return pool, train, panel


def extract(rows, encoder, preprocess, batch_size):
    tensors = []
    features = []
    for row in rows.itertuples():
        tensors.append(image_tensor(row, preprocess))
        if len(tensors) == batch_size:
            features.append(encode(encoder, torch.stack(tensors)))
            tensors.clear()
    if tensors:
        features.append(encode(encoder, torch.stack(tensors)))
    return np.concatenate(features)


def fit(x, ages, training, params, seed, include_gap, device, *, thresholds=COMMON_THRESHOLDS):
    model, initialization = paired_model(training, thresholds, seed)
    model.to(device)
    features = torch.as_tensor(x, device=device)
    labels = torch.as_tensor(ages, dtype=torch.long, device=device)
    bounds = age_gap_bounds(model.thresholds, training["age_gap_factor"])
    if bounds[LT18] != (15, 21):
        raise ValueError("Unexpected original age gap")
    targets, valid = binary_targets(labels, model.thresholds, bounds)
    if include_gap:
        valid[:, LT18] = True
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    sampler = hashlib.sha256()
    for sampled in paired_draws(ages, training, seed, EPOCHS):
        sampler.update(sampled.numpy().tobytes())
        for rows in sampled.to(device).split(training["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            age_logits, binary_logits = model.joint_logits(features[rows])
            loss = F.cross_entropy(age_logits, labels[rows])
            loss += training["binary_head_weight"] * masked_bce(
                binary_logits, targets[rows], valid[rows]
            ).sum()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            optimizer.step()
    return model.eval(), initialization, sampler.hexdigest()


def evaluate(model, features, ages, cutoff):
    scores = binary_probabilities(model, features)[:, LT18]
    predicted = scores >= cutoff
    positive = ages < 18
    errors = predicted != positive
    groups = {str(age): ages == age for age in AGES}
    groups["26-29"] = (ages >= 26) & (ages <= 29)
    groups["30+"] = ages >= 30
    groups["0-14"] = ages < 15
    by_age = {
        label: {"n": int(mask.sum()), "errors": int(errors[mask].sum())}
        for label, mask in groups.items()
    }
    metrics = binary_counts(positive, predicted)
    if sum(row["errors"] for row in by_age.values()) != metrics["fn"] + metrics["fp"]:
        raise ValueError("Age breakdown does not reconcile")
    return {"metrics": metrics, "by_age": by_age}


def summarize(runs):
    summary = {}
    for scope in ("val_select", "age_panel"):
        comparison = {}
        for key in ("f2", "recall", "fpr", "fp", "fn"):
            control = [row["masked"][scope]["metrics"][key] for row in runs]
            treatment = [row["included"][scope]["metrics"][key] for row in runs]
            deltas = [b - a for a, b in zip(control, treatment, strict=True)]
            comparison[key] = {
                "masked": mean(control),
                "included": mean(treatment),
                "paired_delta": mean(deltas),
                "paired_delta_sd": stdev(deltas),
            }
        for age, row in runs[0]["masked"][scope]["by_age"].items():
            if row["n"]:
                comparison[age] = {
                    "n": row["n"],
                    **{
                        name: mean(run[name][scope]["by_age"][age]["errors"] for run in runs)
                        for name in ("masked", "included")
                    },
                }
        summary[scope] = comparison
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    setup_torch(args.device, 4)
    protocol, train, selection = load_comparison_data(ROOT)
    x_cal, y_cal = calibration_split(ROOT, protocol)
    pool, extra_train, panel = extra_rows(protocol)
    asset = read_json(ROOT / "configs/assets.json")["backbone"]
    encoder, preprocess, _ = load_encoder(
        ROOT / asset["path"], protocol["backbone"]["checkpoint_sha256"], args.device
    )
    batch_size = read_json(ROOT / "configs/features-v1.json")["batch_size"]
    x_train = np.concatenate((train.features, extract(extra_train, encoder, preprocess, batch_size)))
    y_train = np.concatenate((train.age, extra_train.age.to_numpy(dtype=np.int64)))
    x_panel = extract(panel, encoder, preprocess, batch_size)
    y_panel = panel.age.to_numpy(dtype=np.int64)
    del encoder
    print(f"Train {len(y_train)} (+{len(extra_train)}); new age panel {len(panel)}", flush=True)
    proof = read_json(ROOT / "reports/task08/verification.json")
    training = protocol["training"]
    target = protocol["evaluation"]["target_calibration_recall"]
    runs = []
    for pair in proof["paired_runs"]:
        seed = pair["seed"]
        record = read_json(
            ROOT / "artifacts/private/task08" / proof["campaign"] / f"seed-{seed}.json"
        )
        if record["run_id"] != pair["r4"]:
            raise ValueError("Original R4 settings do not match archived run")
        params = record["params"]
        if params["seed"] != seed or params["variant"] != "R4":
            raise ValueError("Original R4 parameter record is inconsistent")
        run = {"seed": seed, "lr": params["lr"], "weight_decay": params["weight_decay"]}
        for variant in ("masked", "included"):
            model, initial, draws = fit(
                x_train, y_train, training, params, seed, variant == "included", args.device
            )
            if variant == "included" and (initial, draws) != (run["initial"], run["draws"]):
                raise ValueError("Training conditions changed across the pair")
            run.update(initial=initial, draws=draws)
            point = operating_point(binary_probabilities(model, x_cal)[:, LT18], y_cal < 18, target)
            run[variant] = {
                "calibration": point,
                "val_select": evaluate(model, selection.features, selection.age, point["cutoff"]),
                "age_panel": evaluate(model, x_panel, y_panel, point["cutoff"]),
            }
            print(seed, variant, run[variant]["val_select"]["metrics"], flush=True)
        runs.append(run)
    report = {
        "protocol_sha256": file_sha256(ROOT / "configs/protocol-v1.json"),
        "epochs_fixed": EPOCHS,
        "device": args.device,
        "torch_version": str(torch.__version__),
        "source": "UTKFace audited outside_sample_cap, unselected groups only",
        "train_rows": len(y_train),
        "supplemental_cap_per_age_per_partition": CAP,
        "ages": {
            str(a): {
                "pool": int(pool.age.eq(a).sum()),
                "extra_train": int(extra_train.age.eq(a).sum()),
                "age_panel": int(panel.age.eq(a).sum()),
                "val_select": int(np.count_nonzero(selection.age == a)),
                "val_calibration": int(np.count_nonzero(y_cal == a)),
            }
            for a in AGES
        },
        "reserved_test_used": False,
        "summary": summarize(runs),
        "runs": runs,
    }
    out = ROOT / "reports/age-gap/lt18-comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
