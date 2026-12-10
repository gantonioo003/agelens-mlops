"""Run the public MultiAge recipe on local development splits, not the reserved test."""

import argparse
import json
from copy import deepcopy
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import AgeMLP, predict_age, setup_torch
from agelens.baselines import load_comparison_data, mae_years
from agelens.farl import file_sha256
from agelens.multi_age import (
    COMMON_THRESHOLDS,
    MultiAgeMLP,
    age_gap_bounds,
    binary_probabilities,
    binary_targets,
    paired_model,
)
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point

UPSTREAM_COMMIT = "22618dd3e9f8b2ecbc8ce421af6ef04a5181b1f5"
EPOCHS = 20
BATCH = 100
LR = 0.0001
SAMPLER_EPSILON = 10.0
VARIANTS = ("age_ws_uniform", "age_ind_balanced", "multiage_ind_balanced")


class SharedAgeMLP(AgeMLP):
    def __init__(self, width, classes):
        super().__init__((width, width, width), classes)
        linear = self.trunk[0]
        self.trunk = SharedTrunk(linear)


class SharedTrunk(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.bias2 = nn.Parameter(linear.bias.detach().clone())

    def forward(self, features):
        hidden = self.linear(features).relu()
        return F.linear(hidden, self.linear.weight, self.bias2).relu()


def sampler_weights(ages, edges):
    bins = np.searchsorted(edges, ages, side="right")
    counts = np.bincount(bins, minlength=len(edges) + 1)
    return torch.as_tensor(1 / (counts[bins] + SAMPLER_EPSILON))


def train_model(name, seed, training, device, train, selection):
    torch.manual_seed(seed)
    joint = name == "multiage_ind_balanced"
    if joint:
        model, _ = paired_model(training, COMMON_THRESHOLDS, seed)
    elif name == "age_ws_uniform":
        model = SharedAgeMLP(training["shared_mlp_dimensions"][0], training["age_classes"])
    else:
        model = AgeMLP(training["shared_mlp_dimensions"], training["age_classes"])
    model.to(device)
    x = torch.as_tensor(train.features, device=device)
    y = torch.as_tensor(train.age, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = torch.Generator().manual_seed(seed)
    weights = sampler_weights(train.age, training["age_sampling_bin_upper_edges"])
    if joint:
        bounds = age_gap_bounds(model.thresholds, training["age_gap_factor"])
        targets, valid = binary_targets(y, model.thresholds, bounds)
    best_mae, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        if name == "age_ws_uniform":
            ordering = torch.randperm(len(y), generator=rng)
        else:
            ordering = torch.multinomial(weights, len(y), replacement=True, generator=rng)
        for indices in ordering.to(device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            if joint:
                age_logits, minor_logits = model.joint_logits(x[indices])
                loss = F.cross_entropy(age_logits, y[indices])
                binary = F.binary_cross_entropy_with_logits(
                    minor_logits, targets[indices].to(minor_logits.dtype), reduction="none"
                )
                # The released code averages over the batch after zeroing excluded examples.
                loss += training["binary_head_weight"] * (binary * valid[indices]).mean(0).sum()
            else:
                loss = F.cross_entropy(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
        mae = mae_years(selection.age, predict_age(model, selection.features))
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_mae


def evaluate(model, x_eval, ages, target):
    age = predict_age(model, x_eval)
    scores = (
        dict(zip(model.thresholds, binary_probabilities(model, x_eval).T, strict=True))
        if isinstance(model, MultiAgeMLP)
        else {}
    )
    return {
        "mae_years": mae_years(ages, age),
        "thresholds": {
            str(t): operating_point(scores.get(t, -age), ages < t, target)["metrics"]
            for t in COMMON_THRESHOLDS
        },
    }


def stats(values):
    return {"mean": mean(values), "sample_std": stdev(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    setup_torch(args.device, 4)
    protocol, train, selection = load_comparison_data(ROOT)
    x_eval, ages = calibration_split(ROOT, protocol)
    rows = []
    for seed in protocol["training"]["seeds"]:
        for variant in VARIANTS:
            print(f"Training {variant}, seed {seed}", flush=True)
            model, epoch, mae = train_model(
                variant, seed, protocol["training"], args.device, train, selection
            )
            metrics = evaluate(
                model, x_eval, ages, protocol["evaluation"]["target_calibration_recall"]
            )
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "selected_epoch": epoch,
                    "selection_mae_years": mae,
                    **metrics,
                }
            )
            print(f"  epoch={epoch} F2<18={metrics['thresholds']['18']['f2']:.4f}", flush=True)
    summary = {}
    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "mae_years": stats([row["mae_years"] for row in selected]),
            "thresholds": {
                str(t): {
                    key: stats([row["thresholds"][str(t)][key] for row in selected])
                    for key in ("f2", "recall", "precision", "fpr")
                }
                for t in COMMON_THRESHOLDS
            },
        }
    result = {
        "upstream_commit": UPSTREAM_COMMIT,
        "protocol_sha256": file_sha256(ROOT / "configs/protocol-v1.json"),
        "recipe": {
            "optimizer": "Adam",
            "lr": LR,
            "batch": BATCH,
            "epochs": EPOCHS,
            "sampler_epsilon": SAMPLER_EPSILON,
            "device": args.device,
            "pytorch": str(torch.__version__),
        },
        "training_rows": len(train.age),
        "selection_rows": len(selection.age),
        "scoring_rows": len(ages),
        "scoring_split": "val_calibration",
        "cutoff_picked_on_scoring_split": True,
        "reserved_test_used": False,
        "summary": summary,
        "by_seed": rows,
    }
    out = ROOT / "reports/paper-replication/utkface-diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
