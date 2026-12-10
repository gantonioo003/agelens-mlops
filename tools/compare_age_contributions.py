"""Compare the two AgeLens contributions against a single expanded-training R4."""

import json
from statistics import mean, stdev

import numpy as np
import torch

from agelens.age_mlp import predict_age, setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import file_sha256
from agelens.multi_age import COMMON_THRESHOLDS, binary_probabilities
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_lt18_gap import EPOCHS, evaluate, fit, read_json
from tools.expanded_age_data import CACHE, load_extra

VARIANTS = {
    "R4": (COMMON_THRESHOLDS, False),
    "R4_no_gap_at_18": (COMMON_THRESHOLDS, True),
    "R6": (tuple(sorted((*COMMON_THRESHOLDS, 13, 16))), False),
}
THRESHOLDS = (13, 16, 18)


def model_scores(model, features):
    probabilities = binary_probabilities(model, features)
    age_score = -predict_age(model, features)
    return {
        t: probabilities[:, model.thresholds.index(t)] if t in model.thresholds else age_score
        for t in THRESHOLDS
    }


def results(model, splits, target):
    x_cal, y_cal = splits["val_calibration"]
    cal_scores = model_scores(model, x_cal)
    points = {t: operating_point(cal_scores[t], y_cal < t, target) for t in THRESHOLDS}
    result = {"calibration": points}
    for name in ("val_select", "extra_eval"):
        features, ages = splits[name]
        scores = model_scores(model, features)
        measures = {}
        for t in THRESHOLDS:
            y = ages < t
            metrics = binary_counts(y, scores[t] >= points[t]["cutoff"])
            matched = operating_point(scores[t], y, target)["metrics"]
            measures[str(t)] = {"fixed_cutoff": metrics, "matched_recall_diagnostic": matched}
        result[name] = {
            "thresholds": measures,
            "lt18_by_age": evaluate(model, features, ages, points[18]["cutoff"])["by_age"],
        }
    return result


def statistics(values, baseline):
    delta = [v - b for v, b in zip(values, baseline, strict=True)]
    return {
        "mean": mean(values),
        "sd": stdev(values),
        "paired_delta": mean(delta),
        "paired_delta_sd": stdev(delta),
        "paired_deltas": delta,
    }


def compare(runs):
    summary = {}
    for split in ("val_select", "extra_eval"):
        summary[split] = {}
        for variant in VARIANTS:
            rows = [run[variant][split]["thresholds"] for run in runs]
            controls = [run["R4"][split]["thresholds"] for run in runs]
            result = {}
            for cutoff in ("fixed_cutoff", "matched_recall_diagnostic"):
                result[cutoff] = {
                    str(t): {
                        key: statistics(
                            [row[str(t)][cutoff][key] for row in rows],
                            [row[str(t)][cutoff][key] for row in controls],
                        )
                        for key in ("f2", "recall", "fpr", "fp", "fn")
                    }
                    for t in THRESHOLDS
                }
                result[cutoff]["mean_f2_13_16"] = statistics(
                    [mean(row[str(t)][cutoff]["f2"] for t in (13, 16)) for row in rows],
                    [mean(row[str(t)][cutoff]["f2"] for t in (13, 16)) for row in controls],
                )
            summary[split][variant] = result
    return summary


def main():
    setup_torch("cuda", 4)
    protocol, original_train, selection = load_comparison_data(ROOT)
    extra_train_x, extra_train_y = load_extra("train")
    splits = {
        "val_calibration": calibration_split(ROOT, protocol),
        "val_select": (selection.features, selection.age),
        "extra_eval": load_extra("eval"),
    }
    d_x = np.concatenate((original_train.features, extra_train_x))
    d_y = np.concatenate((original_train.age, extra_train_y))
    print(f"Expanded training: {len(d_y)}; evaluation: {len(splits['extra_eval'][1])} new", flush=True)
    proof = read_json(ROOT / "reports/task08/verification.json")
    target = protocol["evaluation"]["target_calibration_recall"]
    runs = []
    heads = CACHE / "heads"
    heads.mkdir(exist_ok=True)
    for pair in proof["paired_runs"]:
        seed = pair["seed"]
        archived = read_json(
            ROOT / "artifacts/private/task08" / proof["campaign"] / f"seed-{seed}.json"
        )
        if archived["run_id"] != pair["r4"] or archived["params"]["seed"] != seed:
            raise ValueError("Mismatched archived parameters")
        run = {"seed": seed}
        for name, (thresholds, unmask) in VARIANTS.items():
            print(f"Training {name} seed={seed}", flush=True)
            model, initial, draws = fit(
                d_x, d_y, protocol["training"], archived["params"], seed, unmask, "cuda",
                thresholds=thresholds,
            )
            if name != "R4" and (initial, draws) != (run["initial"], run["draws"]):
                raise ValueError("Training runs are not paired")
            run.update(initial=initial, draws=draws)
            run[name] = results(model, splits, target)
            checkpoint = heads / f"{name}-{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
            run[name]["checkpoint_sha256"] = file_sha256(checkpoint)
            print(name, seed, run[name]["extra_eval"]["thresholds"]["18"]["fixed_cutoff"], flush=True)
        runs.append(run)
    out = ROOT / "reports/age-gap/expanded-contributions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "source": "full eligible audited UTKFace development pool",
                "protocol_sha256": file_sha256(ROOT / "configs/protocol-v1.json"),
                "extra_cache_manifest_sha256": file_sha256(CACHE / "manifest.json"),
                "training_rows": len(d_y),
                "extra_training_rows": len(extra_train_y),
                "partitions": {
                    name: {"n": len(ages), "ages_19": int(np.count_nonzero(ages == 19))}
                    for name, (_, ages) in splits.items()
                },
                "epochs_fixed": EPOCHS,
                "torch_version": str(torch.__version__),
                "reserved_test_used": False,
                "summary": compare(runs),
                "runs": runs,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
