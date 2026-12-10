"""Compare a single five-band head with four independently trained age heads."""

import json
from copy import deepcopy
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import AgeMLP, predict_age, setup_torch
from agelens.baselines import binary_counts, load_comparison_data, mae_years
from agelens.farl import file_sha256
from agelens.multi_age import COMMON_THRESHOLDS, binary_probabilities
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_lt18_gap import read_json
from tools.compare_multiage_paper import BATCH, EPOCHS, LR, SharedTrunk, sampler_weights
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split
from tools.run_multiage_three_ways import TARGET, joined, make_model

AGES = COMMON_THRESHOLDS
LT18 = AGES.index(18)


class BandMLP(AgeMLP):
    def __init__(self):
        super().__init__((512, 512, 512), 102)
        self.trunk = SharedTrunk(self.trunk[0])
        self.band_head = nn.Linear(512, len(AGES) + 1)

    def joint_logits(self, x):
        hidden = self.trunk(x)
        return self.age_head(hidden), self.band_head(hidden)


def fit_bands(seed, train, selection, protocol, *, source_objective=None, task_objective=None, on_epoch=None):
    reference = make_model("age_plus_four", seed)
    torch.manual_seed(seed)
    model = BandMLP().cuda()
    initial = model.state_dict()
    if not all(
        torch.equal(value, initial[k]) for k, value in reference.state_dict().items() if k in initial
    ):
        raise ValueError("Shared layers must start from the same weights")
    del reference
    x = torch.as_tensor(train[0], device="cuda")
    y = torch.as_tensor(train[1], device="cuda", dtype=torch.long)
    bands = torch.bucketize(y, y.new_tensor(AGES), right=True)
    train_config = protocol["training"]
    band_weight = len(AGES) * train_config["binary_head_weight"]
    weights = sampler_weights(train[1], train_config["age_sampling_bin_upper_edges"])
    rng = torch.Generator().manual_seed(seed)
    parameters = list(model.parameters())
    if source_objective is not None:
        parameters.extend(source_objective.parameters())
    if task_objective is not None:
        parameters.extend(task_objective.parameters())
    optimizer = torch.optim.Adam(parameters, lr=LR)
    best = (float("inf"), 0, None)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.multinomial(weights, len(y), replacement=True, generator=rng)
        for rows in order.to("cuda").split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            hidden = model.trunk(x[rows])
            age_logits = model.age_head(hidden)
            band_logits = model.band_head(hidden)
            loss = F.cross_entropy(age_logits, y[rows])
            loss += band_weight * F.cross_entropy(band_logits, bands[rows])
            if source_objective is not None:
                loss += source_objective(model.trunk, x)
            if task_objective is not None:
                loss += task_objective(hidden, band_logits, y[rows], bands[rows], rows)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite band loss")
            loss.backward()
            optimizer.step()
        mae = mae_years(selection[1], predict_age(model, selection[0]))
        if on_epoch is not None:
            on_epoch(epoch, mae)
        if mae < best[0]:
            best = (mae, epoch, deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model.eval(), best[1], best[0]


@torch.inference_mode()
def scores(model, features):
    if not isinstance(model, BandMLP):
        return binary_probabilities(model, features)
    model.eval()
    x = torch.as_tensor(features, device="cuda")
    return torch.cat([
        model.joint_logits(batch)[1].softmax(dim=1).cumsum(dim=1)[:, :-1]
        for batch in x.split(1024)
    ]).cpu().numpy()


def evaluate(model, calibration, splits):
    c = operating_point(scores(model, calibration[0])[:, LT18], calibration[1] < 18, TARGET)
    result = {}
    for name, (features, ages) in splits.items():
        p = scores(model, features)
        truth = ages < 18
        predicted = p[:, LT18] >= c["cutoff"]
        error = truth != predicted
        row = {
            "fixed": binary_counts(truth, predicted),
            "mae": mae_years(ages, predict_age(model, features)),
            "score_inversion_rows": int((np.diff(p, axis=1) < -1e-6).any(axis=1).sum()),
            "errors_18_to_21": int((error & (ages >= 18) & (ages <= 21)).sum()),
            "near_adult_n": int(((ages >= 18) & (ages <= 21)).sum()),
        }
        if name != "fgnet_test":
            row["matched_diagnostic"] = operating_point(p[:, LT18], truth, TARGET)["metrics"]
        result[name] = row
    return {"calibration": c, "evaluation": result}


def summarize(runs, splits):
    output = {}
    for name in splits:
        output[name] = {}
        for mode in ("fixed", "matched_diagnostic"):
            if mode not in runs[0]["independent_questions"]["evaluation"][name]:
                continue
            stats = {}
            for metric in ("f2", "recall", "fpr", "fp", "fn"):
                control, test = (
                    [row[v]["evaluation"][name][mode][metric] for row in runs]
                    for v in ("independent_questions", "five_bands")
                )
                delta = [b - a for a, b in zip(control, test, strict=True)]
                stats[metric] = {
                    "independent_questions": mean(control), "five_bands": mean(test),
                    "delta": mean(delta), "delta_sd": stdev(delta), "paired_deltas": delta,
                }
            output[name][mode] = stats
    return output


def main():
    setup_torch("cuda", 4)
    protocol, train, selection = load_comparison_data(ROOT)
    train = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    selection = joined((selection.features, selection.age), load_split("clap_val"))
    calibration = calibration_split(ROOT, protocol)
    splits = {
        "utk_extra_validation": load_extra("eval"),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    prev = read_json(ROOT / "reports/paper-replication/three-ways-two-bases.json")
    if len(train[1]) != prev["training_n"] or len(selection[1]) != prev["selection_n"]:
        raise ValueError("Reference and five-band split sizes differ")
    references = {r["seed"]: r for r in prev["runs"] if r["variant"] == "age_plus_four"}
    heads = CACHE / "heads"
    rows = []
    for seed in protocol["training"]["seeds"]:
        path = heads / f"age_plus_four-{seed}.pt"
        ref = references[seed]
        if file_sha256(path) != ref["checkpoint_sha256"]:
            raise ValueError("Reference checkpoint changed")
        control = make_model("age_plus_four", seed)
        control.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        orig = evaluate(control, calibration, splits)
        for name in ("clap_test", "fgnet_test"):
            if orig["evaluation"][name]["fixed"] != ref["fixed_before_test"][name]["thresholds"]["18"]:
                raise ValueError("Reference does not reproduce archived results")
        print(f"Training five age bands, seed {seed}", flush=True)
        model, epoch, mae = fit_bands(seed, train, selection, protocol)
        new = evaluate(model, calibration, splits)
        if any(row["score_inversion_rows"] for row in new["evaluation"].values()):
            raise ValueError("Summing band probabilities cannot produce score inversions")
        out = heads / f"five_bands-{seed}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out)
        rows.append({
            "seed": seed, "independent_questions": orig, "five_bands": new,
            "checkpoint_sha256": file_sha256(out), "epoch": epoch, "selection_mae": mae,
        })
    path = ROOT / "reports/paper-replication/five-bands.json"
    path.write_text(json.dumps({
        "boundaries": AGES,
        "training_n": len(train[1]),
        "calibration_n": len(calibration[1]),
        "evaluation_n": {n: len(v[1]) for n, v in splits.items()},
        "utk_reserved_test_used": False,
        "summary": summarize(rows, splits),
        "runs": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
