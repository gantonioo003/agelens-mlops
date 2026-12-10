"""Compare three extensions of the already fitted MultiAge F reproduction."""

import json
from statistics import mean, stdev

import numpy as np
import torch

from agelens.age_mlp import predict_age, setup_torch
from agelens.baselines import binary_counts, load_comparison_data, mae_years
from agelens.farl import file_sha256
from agelens.multi_age import COMMON_THRESHOLDS, binary_probabilities
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split
from tools.run_multiage_three_ways import TARGET, fit, joined, make_model

THRESHOLDS = tuple(range(12, 26))
CONFIGURATIONS = {
    "paper_F": COMMON_THRESHOLDS,
    "plus_13_16": (*COMMON_THRESHOLDS, 13, 16),
    "include_15_20_at_18": COMMON_THRESHOLDS,
    "all_12_to_25": THRESHOLDS,
}
PROTOCOLS = {"paper_style": "clap_test", "fixed_before_test": "utk_calibration"}
DATASETS = ("clap_test", "fgnet_test")
AGE_BANDS = ((0, 14), (15, 17), (18, 21), (22, 25), (26, 101))


def score(model, features):
    ages = predict_age(model, features)
    heads = dict(zip(model.thresholds, binary_probabilities(model, features).T, strict=True))
    return ages, {t: heads.get(t, -ages) for t in THRESHOLDS}


def evaluate(model, splits):
    predictions = {name: score(model, x) for name, (x, _) in splits.items()}
    result = {}
    for mode, source in PROTOCOLS.items():
        cuts = {
            t: operating_point(predictions[source][1][t], splits[source][1] < t, TARGET)
            for t in THRESHOLDS
        }
        result[mode] = {"cutoffs": cuts}
        for dataset in DATASETS:
            age = splits[dataset][1]
            estimate, scores = predictions[dataset]
            predicted = {t: scores[t] >= cuts[t]["cutoff"] for t in THRESHOLDS}
            errors = predicted[18] != (age < 18)
            result[mode][dataset] = {
                "mae_years": mae_years(age, estimate),
                "thresholds": {t: binary_counts(age < t, predicted[t]) for t in THRESHOLDS},
                "lt18_by_age_band": {
                    f"{lo}-{hi}": {
                        "n": int(np.count_nonzero((age >= lo) & (age <= hi))),
                        "errors": int(np.count_nonzero(errors & (age >= lo) & (age <= hi))),
                    }
                    for lo, hi in AGE_BANDS
                },
            }
    return result


def compare(values, reference):
    changes = [x - y for x, y in zip(values, reference, strict=True)]
    return {
        "mean": mean(values), "sd": stdev(values),
        "delta_vs_F": mean(changes), "delta_sd": stdev(changes), "by_seed": values,
    }


def summaries(runs):
    output = {}
    reference = [run["paper_F"] for run in runs]
    for name in CONFIGURATIONS:
        output[name] = {}
        for mode in PROTOCOLS:
            output[name][mode] = {}
            for dataset in DATASETS:
                values = [run[name][mode][dataset] for run in runs]
                control = [run[mode][dataset] for run in reference]
                stats = {
                    str(t): {
                        key: compare(
                            [v["thresholds"][t][key] for v in values],
                            [v["thresholds"][t][key] for v in control],
                        )
                        for key in ("f2", "recall", "fpr", "fn", "fp")
                    }
                    for t in THRESHOLDS
                }
                for label, ages in (
                    ("mean_f2_13_16", (13, 16)), ("mean_f2_12_to_25", THRESHOLDS)
                ):
                    stats[label] = compare(
                        [mean(v["thresholds"][t]["f2"] for t in ages) for v in values],
                        [mean(v["thresholds"][t]["f2"] for t in ages) for v in control],
                    )
                stats["lt18_by_age_band"] = {
                    key: {
                        "n": item["n"],
                        "errors": compare(
                            [v["lt18_by_age_band"][key]["errors"] for v in values],
                            [v["lt18_by_age_band"][key]["errors"] for v in control],
                        ),
                    }
                    for key, item in values[0]["lt18_by_age_band"].items()
                }
                output[name][mode][dataset] = stats
    return output


def verify_baseline(old, new):
    for mode in PROTOCOLS:
        for ds in DATASETS:
            for t in COMMON_THRESHOLDS:
                if new[mode][ds]["thresholds"][t] != old[mode][ds]["thresholds"][str(t)]:
                    raise ValueError("Archived F metrics did not replay")


def main():
    setup_torch("cuda", 4)
    protocol, train, selection = load_comparison_data(ROOT)
    fit_data = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    select_data = joined((selection.features, selection.age), load_split("clap_val"))
    splits = {"utk_calibration": calibration_split(ROOT, protocol)}
    splits.update({name: load_split(name) for name in DATASETS})
    archived = read_json(ROOT / "reports/paper-replication/three-ways-two-bases.json")
    if len(fit_data[1]) != archived["training_n"] or len(select_data[1]) != archived["selection_n"]:
        raise ValueError("Control and extensions require matching data")
    controls = {r["seed"]: r for r in archived["runs"] if r["variant"] == "paper_F"}
    heads = CACHE / "heads"
    binary_budget = len(COMMON_THRESHOLDS) * archived["binary_head_weight"]
    runs = []
    for seed in protocol["training"]["seeds"]:
        row = {"seed": seed}
        for name, thresholds in CONFIGURATIONS.items():
            checkpoint = heads / f"{name}-{seed}.pt"
            if name == "paper_F":
                previous = controls[seed]
                if file_sha256(checkpoint) != previous["checkpoint_sha256"]:
                    raise ValueError("Archived baseline checkpoint changed")
                model = make_model(name, seed)
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                model.eval()
                epoch, mae = previous["epoch"], previous["selection_mae_years"]
            else:
                print("Training", name, seed, flush=True)
                model, epoch, mae = fit(
                    name, seed, fit_data, select_data,
                    {**protocol["training"], "binary_head_weight": binary_budget / len(thresholds)},
                    configuration=(thresholds, True),
                    unmask_lt18=name == "include_15_20_at_18",
                )
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
            results = evaluate(model, splits)
            if name == "paper_F":
                verify_baseline(previous, results)
            row[name] = {
                "epoch": epoch, "selection_mae_years": mae,
                "checkpoint_sha256": file_sha256(checkpoint), **results,
            }
            print(
                name, seed, "CLAP / FG-NET (F2 <18):",
                *(round(results["paper_style"][ds]["thresholds"][18]["f2"], 4) for ds in DATASETS),
                flush=True,
            )
        runs.append(row)
    out = ROOT / "reports/paper-replication/three-extensions.json"
    out.write_text(json.dumps({
        "training_n": len(fit_data[1]),
        "training_n_15_to_20": int(np.count_nonzero((fit_data[1] >= 15) & (fit_data[1] <= 20))),
        "binary_loss_total_weight": binary_budget,
        "selection_n": len(select_data[1]),
        "evaluation_n": {k: len(v[1]) for k, v in splits.items()},
        "utk_reserved_test_used": False,
        "heads": CONFIGURATIONS,
        "summary": summaries(runs),
        "runs": runs,
    }, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
