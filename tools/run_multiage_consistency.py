"""Test an ordinal consistency penalty against the archived MultiAge F control."""

import json
from itertools import pairwise
from statistics import mean, stdev

import numpy as np
import torch

from agelens.age_mlp import setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import file_sha256
from agelens.multi_age import COMMON_THRESHOLDS, binary_probabilities
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split
from tools.run_multiage_three_ways import TARGET, fit, joined, make_model

LAMBDA = 0.25
EPSILON = 0.01
AGES = COMMON_THRESHOLDS


def contradiction_rows(values, tolerance=0.0):
    return np.diff(values, axis=1) < -tolerance


def audit(model, calibration, splits):
    x_cal, y_cal = calibration
    cal_scores = binary_probabilities(model, x_cal)
    cuts = np.array([
        operating_point(cal_scores[:, i], y_cal < t, TARGET)["cutoff"]
        for i, t in enumerate(AGES)
    ])
    out = {}
    for name, (features, age) in splits.items():
        p = binary_probabilities(model, features)
        decisions = p >= cuts
        # Independently calibrated cutoffs can still yield conflicting decisions.
        hard = contradiction_rows(decisions.astype(int))
        raw = contradiction_rows(p, EPSILON)
        point = operating_point(p[:, AGES.index(18)], age < 18, TARGET)
        out[name] = {
            "n": len(p),
            "raw_inversion_rows": int(raw.any(axis=1).sum()),
            "decision_conflict_rows": int(hard.any(axis=1).sum()),
            "raw_inversion_rate": float(raw.any(axis=1).mean()),
            "decision_conflict_rate": float(hard.any(axis=1).mean()),
            "decision_conflicts_by_pair": {
                f"{lo}-{hi}": int(hard[:, i].sum())
                for i, (lo, hi) in enumerate(pairwise(AGES))
            },
            "fixed_lt18": binary_counts(age < 18, decisions[:, AGES.index(18)]),
            "matched_recall_lt18_diagnostic": point["metrics"],
        }
    return out


def summarize(rows, names):
    output = {}
    for name in names:
        output[name] = {}
        fields = {
            "raw_inversion_rate": ("raw_inversion_rate",),
            "decision_conflict_rate": ("decision_conflict_rate",),
            "fixed_f2": ("fixed_lt18", "f2"),
            "fixed_recall": ("fixed_lt18", "recall"),
            "fixed_fpr": ("fixed_lt18", "fpr"),
            "matched_f2_diagnostic": ("matched_recall_lt18_diagnostic", "f2"),
            "matched_fpr_diagnostic": ("matched_recall_lt18_diagnostic", "fpr"),
        }
        for key, path in fields.items():
            series = {}
            for variant in ("reference", "with_rule"):
                values = series[variant] = []
                for row in rows:
                    val = row[variant][name]
                    for part in path:
                        val = val[part]
                    values.append(val)
            changes = [b - a for a, b in zip(series["reference"], series["with_rule"], strict=True)]
            output[name][key] = {
                **{v: mean(values) for v, values in series.items()},
                "by_seed": series,
                "delta_mean": mean(changes),
                "delta_sd": stdev(changes),
            }
    return output


def main():
    setup_torch("cuda", 4)
    protocol, train, selection = load_comparison_data(ROOT)
    fit_data = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    selection_data = joined((selection.features, selection.age), load_split("clap_val"))
    calibration = calibration_split(ROOT, protocol)
    splits = {
        "utk_extra_validation": load_extra("eval"),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    previous = read_json(ROOT / "reports/paper-replication/three-ways-two-bases.json")
    if len(fit_data[1]) != previous["training_n"] or len(selection_data[1]) != previous["selection_n"]:
        raise ValueError("Reference and intervention require the same data")
    references = {r["seed"]: r for r in previous["runs"] if r["variant"] == "paper_F"}
    heads = CACHE / "heads"
    runs = []
    for seed in protocol["training"]["seeds"]:
        old = references[seed]
        origin = heads / f"paper_F-{seed}.pt"
        if file_sha256(origin) != old["checkpoint_sha256"]:
            raise ValueError("Reference checkpoint changed")
        control = make_model("paper_F", seed)
        control.load_state_dict(torch.load(origin, weights_only=True, map_location="cpu"))
        baseline = audit(control, calibration, splits)
        for name in ("clap_test", "fgnet_test"):
            if baseline[name]["fixed_lt18"] != old["fixed_before_test"][name]["thresholds"]["18"]:
                raise ValueError("Reference metrics did not replay")
        runs.append({"seed": seed, "reference": baseline, "reference_sha256": file_sha256(origin)})
        print(seed, "initial validation:", baseline["utk_extra_validation"], flush=True)
    for row in runs:
        seed = row["seed"]
        model, epoch, mae = fit(
            "paper_F", seed, fit_data, selection_data, protocol["training"],
            consistency_weight=LAMBDA,
        )
        out = heads / f"paper_F_consistency-{seed}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out)
        revised = audit(model, calibration, splits)
        row.update(with_rule=revised, checkpoint_sha256=file_sha256(out), epoch=epoch, val_mae=mae)
        print(seed, "modified validation:", revised["utk_extra_validation"], flush=True)
    result = {
        "training_n": len(fit_data[1]),
        "calibration_n": len(calibration[1]),
        "evaluation_n": {name: len(age) for name, (_, age) in splits.items()},
        "thresholds": AGES,
        "consistency_weight": LAMBDA,
        "raw_inversion_minimum": EPSILON,
        "utk_reserved_test_used": False,
        "summary": summarize(runs, splits),
        "runs": runs,
    }
    out = ROOT / "reports/paper-replication/consistency.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
