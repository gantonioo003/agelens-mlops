"""Train with a soft F1 target of 90%, then select a high-recall eligible cutoff."""

import json
from statistics import mean, stdev

import torch

from agelens.age_mlp import setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import file_sha256
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split
from tools.run_multiage_bands import LT18, BandMLP, fit_bands, scores
from tools.run_multiage_objectives import Objective, choose_f1_threshold
from tools.run_multiage_three_ways import joined

TARGET = 0.90
VARIANTS = ("reference", "target_99", "target_90")


def evaluate(model, calibration, evaluation):
    p = scores(model, calibration[0])[:, LT18]
    truth = calibration[1] < 18
    cut = choose_f1_threshold(p, truth, minimum=TARGET)
    return {
        "calibration": binary_counts(truth, p >= cut),
        "cutoff": cut,
        "evaluation": {
            n: binary_counts(y < 18, scores(model, x)[:, LT18] >= cut)
            for n, (x, y) in evaluation.items()
        },
    }


def main():
    setup_torch("cuda", 4)
    protocol, train, val = load_comparison_data(ROOT)
    training = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    selection = joined((val.features, val.age), load_split("clap_val"))
    calibration = calibration_split(ROOT, protocol)
    evaluation = {
        "utk_extra_validation": load_extra("eval"),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    old = read_json(ROOT / "reports/paper-replication/five-bands-objectives.json")
    base = read_json(ROOT / "reports/paper-replication/five-bands.json")
    ref = {row["seed"]: row["checkpoint_sha256"] for row in base["runs"]}
    if len(training[1]) != old["training_n"] or len(calibration[1]) != old["calibration_n"]:
        raise ValueError("Training or calibration rows changed")
    heads = CACHE / "heads"
    runs = []
    for archived in old["runs"]:
        seed = archived["seed"]
        row = {"seed": seed}
        for name, path, expected in (
            ("reference", heads / f"five_bands-{seed}.pt", ref[seed]),
            ("target_99", heads / f"five_bands_soft_f1-{seed}.pt", archived["soft_f1"]["checkpoint_sha256"]),
        ):
            if file_sha256(path) != expected:
                raise ValueError("Archived checkpoint changed")
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = BandMLP().cuda()
            model.load_state_dict(state)
            row[name] = evaluate(model, calibration, evaluation)
        print(f"Training F1 target 0.90, seed {seed}", flush=True)
        model, epoch, _ = fit_bands(
            seed, training, selection, protocol,
            task_objective=Objective("soft_f1", None, seed, f1_target=TARGET).cuda(),
        )
        state90 = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
        same = all(torch.equal(tensor, state[key]) for key, tensor in state90.items())
        path = heads / f"five_bands_f1_90-{seed}.pt"
        torch.save(state90, path)
        row.update(
            target_90=evaluate(model, calibration, evaluation), epoch=epoch,
            same_weights_as_99=same, checkpoint_sha256=file_sha256(path),
        )
        runs.append(row)
    summary = {}
    for n in ("calibration", *evaluation):
        summary[n] = {}
        for variant in VARIANTS:
            ms = [
                r[variant]["calibration"] if n == "calibration" else r[variant]["evaluation"][n]
                for r in runs
            ]
            summary[n][variant] = {
                key: {
                    "mean": mean(m[key] for m in ms),
                    "sd": stdev(m[key] for m in ms),
                    "by_seed": [m[key] for m in ms],
                }
                for key in ("f1", "recall", "precision", "fp", "fn")
            }
    path = ROOT / "reports/paper-replication/five-bands-f1-90.json"
    path.write_text(json.dumps({
        "target": TARGET,
        "cutoff_policy": "highest_recall_among_calibration_f1_at_least_0.9",
        "training_n": len(training[1]),
        "calibration_n": len(calibration[1]),
        "evaluation_n": {n: len(v[1]) for n, v in evaluation.items()},
        "utk_reserved_test_used": False,
        "summary": summary,
        "runs": runs,
    }, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
