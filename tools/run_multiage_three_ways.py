"""Scaled-down Table 6 and model F reproduction with a held-out external dataset."""

import json
from copy import deepcopy
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from agelens.age_mlp import AgeMLP, predict_age, setup_torch
from agelens.baselines import binary_counts, load_comparison_data, mae_years
from agelens.farl import file_sha256
from agelens.multi_age import (
    COMMON_THRESHOLDS,
    MultiAgeMLP,
    age_gap_bounds,
    binary_probabilities,
    binary_targets,
)
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_multiage_paper import BATCH, EPOCHS, LR, SharedTrunk, sampler_weights
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split

VARIANTS = {
    "age_only": ((), False),
    "age_plus_18": ((18,), False),
    "age_plus_four": (COMMON_THRESHOLDS, False),
    "paper_F": (COMMON_THRESHOLDS, True),
}
TARGET = 0.99


def make_model(name, seed, *, configuration=None):
    torch.manual_seed(seed)
    thresholds, independent = VARIANTS[name] if configuration is None else configuration
    dims = (512, 256 if independent else 512, 512)
    model = MultiAgeMLP(dims, 102, thresholds) if thresholds else AgeMLP(dims, 102)
    if not independent:
        model.trunk = SharedTrunk(model.trunk[0])
    return model.cuda()


def fit(
    name, seed, train, selection, training, *,
    configuration=None, unmask_lt18=False, consistency_weight=0.0, auxiliary_loss=None,
    width=None, balanced=True, gap=None, gamma=0, reweight=False, on_epoch=None,
):
    model = make_model(name, seed, configuration=configuration)
    if width is not None:
        torch.manual_seed(seed)
        model = MultiAgeMLP((512, width, 512), 102, COMMON_THRESHOLDS).cuda()
    x = torch.as_tensor(train[0], device="cuda")
    y = torch.as_tensor(train[1], dtype=torch.long, device="cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    random = torch.Generator().manual_seed(seed)
    weights = sampler_weights(train[1], training["age_sampling_bin_upper_edges"])
    thresholds, use_gap = VARIANTS[name] if configuration is None else configuration
    if thresholds:
        thresholds = model.thresholds
        bands = age_gap_bounds(thresholds, training["age_gap_factor"]) if (use_gap or gap == "rel") else None
        if isinstance(gap, int) and gap > 0:
            bands = [(t-gap, t+gap) for t in thresholds]
        if bands is None:
            target = y[:, None] < y.new_tensor(thresholds)
            eligible = torch.ones_like(target)
        else:
            target, eligible = binary_targets(y, thresholds, bands)
        if unmask_lt18:
            eligible[:, thresholds.index(18)] = True
        if reweight:
            positive = target.float().sum(0)
            ratio = ((len(y) - positive) / positive).sqrt()
            # Eq. 5 applies (1 - alpha_y) to the negative term; Eq. 6 defines alpha_y.
            alpha = torch.where(target, ratio, 1 - ratio.reciprocal())
    if consistency_weight:
        if len(thresholds) < 2 or consistency_weight < 0:
            raise ValueError("Consistency training requires multiple heads and a positive weight")
        order = [thresholds.index(t) for t in sorted(thresholds)]
    best_val_mae, best_epoch, best_state = float("inf"), None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        draws = (torch.multinomial(weights, len(y), replacement=True, generator=random)
                 if balanced else torch.randperm(len(y), generator=random))
        for rows in draws.to("cuda").split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            if thresholds:
                age_logits, minor_logits = model.joint_logits(x[rows])
                binary = F.binary_cross_entropy_with_logits(
                    minor_logits, target[rows].to(minor_logits.dtype), reduction="none"
                )
                loss = F.cross_entropy(age_logits, y[rows])
                if gamma:
                    binary = binary * (-torch.expm1(-binary)).pow(gamma)
                if reweight:
                    binary = binary * alpha[rows]
                loss += training["binary_head_weight"] * (binary * eligible[rows]).mean(0).sum()
                if consistency_weight:
                    probabilities = minor_logits[:, order].sigmoid()
                    inversions = (probabilities[:, :-1] - probabilities[:, 1:]).relu()
                    loss += consistency_weight * inversions.mean()
                if auxiliary_loss is not None:
                    loss += auxiliary_loss(model, x, y[rows], minor_logits)
            else:
                loss = F.cross_entropy(model(x[rows]), y[rows])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite model loss")
            loss.backward()
            optimizer.step()
        mae = mae_years(selection[1], predict_age(model, selection[0]))
        if on_epoch is not None:
            on_epoch(epoch, mae)
        if mae < best_val_mae:
            best_val_mae, best_epoch, best_state = mae, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_val_mae


def scores(model, features):
    predicted_age = predict_age(model, features)
    p = (
        dict(zip(model.thresholds, binary_probabilities(model, features).T, strict=True))
        if isinstance(model, MultiAgeMLP) else {}
    )
    return predicted_age, {t: p.get(t, -predicted_age) for t in COMMON_THRESHOLDS}


def evaluate(model, splits):
    predictions = {name: scores(model, features) for name, (features, _) in splits.items()}
    result = {"paper_style": {}, "fixed_before_test": {}}
    for protocol, source in (("paper_style", "clap_test"), ("fixed_before_test", "utk_calibration")):
        source_y, source_scores = splits[source][1], predictions[source][1]
        cuts = {t: operating_point(source_scores[t], source_y < t, TARGET) for t in COMMON_THRESHOLDS}
        result[protocol]["cutoffs"] = cuts
        for name in ("clap_test", "fgnet_test"):
            y = splits[name][1]
            predicted_age, sc = predictions[name]
            result[protocol][name] = {
                "mae_years": mae_years(y, predicted_age),
                "thresholds": {
                    t: binary_counts(y < t, sc[t] >= cuts[t]["cutoff"]) for t in COMMON_THRESHOLDS
                },
            }
    return result


def summarize(rows):
    result = {}
    for name in VARIANTS:
        group = [row for row in rows if row["variant"] == name]
        result[name] = {}
        for protocol in ("paper_style", "fixed_before_test"):
            result[name][protocol] = {}
            for dataset in ("clap_test", "fgnet_test"):
                values = [row[protocol][dataset] for row in group]
                result[name][protocol][dataset] = {
                    "mean_mae_years": mean(row["mae_years"] for row in values),
                    "thresholds": {
                        t: {
                            metric: {
                                "mean": mean(row["thresholds"][t][metric] for row in values),
                                "sd": stdev(row["thresholds"][t][metric] for row in values),
                            }
                            for metric in ("f2", "recall", "fpr", "precision")
                        }
                        for t in COMMON_THRESHOLDS
                    },
                }
    return result


def joined(*parts):
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def main():
    setup_torch("cuda", 4)
    protocol, train, selection = load_comparison_data(ROOT)
    fit_data = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    selection_data = joined((selection.features, selection.age), load_split("clap_val"))
    splits = {
        "utk_calibration": calibration_split(ROOT, protocol),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    if len(fit_data[1]) != 19402 or len(selection_data[1]) != 3000:
        raise ValueError("Unexpected training or selection population")
    heads = CACHE / "heads"
    heads.mkdir(exist_ok=True)
    rows = []
    for seed in protocol["training"]["seeds"]:
        for name in VARIANTS:
            print("Training", name, seed, flush=True)
            model, epoch, mae = fit(name, seed, fit_data, selection_data, protocol["training"])
            path = heads / f"{name}-{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
            result = evaluate(model, splits)
            rows.append({
                "variant": name,
                "seed": seed,
                "epoch": epoch,
                "selection_mae_years": mae,
                "checkpoint_sha256": file_sha256(path),
                **result,
            })
            print(
                "paper style F2 CLAP / FG-NET:",
                *(round(result["paper_style"][key]["thresholds"][18]["f2"], 4)
                  for key in ("clap_test", "fgnet_test")),
                flush=True,
            )
    out = ROOT / "reports/paper-replication/three-ways-two-bases.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "training_n": len(fit_data[1]),
        "selection_n": len(selection_data[1]),
        "evaluation_n": {key: len(value[1]) for key, value in splits.items()},
        "utk_reserved_test_used": False,
        "variants": VARIANTS,
        "optimizer": "Adam",
        "lr": LR,
        "batch_size": BATCH,
        "epochs": EPOCHS,
        "calibrated_recall_target": TARGET,
        "binary_head_weight": protocol["training"]["binary_head_weight"],
        "summary": summarize(rows),
        "runs": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
