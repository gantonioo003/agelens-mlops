"""Test whether removing dataset-origin cues helps the five-band model transfer."""

import json
from statistics import mean

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import setup_torch
from agelens.baselines import load_comparison_data
from agelens.farl import file_sha256
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split
from tools.run_multiage_bands import AGES, BandMLP, evaluate, fit_bands, summarize
from tools.run_multiage_three_ways import joined

GRADIENT_WEIGHT = 0.20
AUX_PAIRS = 24


def age_pools(ages, domains):
    pools = {
        int(age): tuple(np.flatnonzero((ages == age) & (domains == domain)) for domain in (0, 1))
        for age in np.unique(ages)
    }
    return {age: pair for age, pair in pools.items() if all(len(group) for group in pair)}


def source_labels(a, b):
    return np.concatenate((np.zeros(len(a[1]), dtype=np.int64), np.ones(len(b[1]), dtype=np.int64)))


class SourceObjective(nn.Module):
    def __init__(self, ages, domains, seed):
        super().__init__()
        self.pools = age_pools(ages, domains)
        self.ages = np.array(list(self.pools))
        weight = np.array([min(map(len, pools)) for pools in self.pools.values()])
        self.probabilities = weight / weight.sum()
        self.rng = np.random.default_rng(seed)
        self.classifier = nn.Sequential(nn.Linear(512 + len(AGES) + 1, 64), nn.ReLU(), nn.Linear(64, 2))
        self.labels = torch.arange(2, device="cuda").repeat_interleave(AUX_PAIRS)
        self.boundaries = torch.as_tensor(AGES, device="cuda")

    def forward(self, trunk, features):
        ages = self.rng.choice(self.ages, size=AUX_PAIRS, p=self.probabilities)
        indices = [
            self.rng.choice(self.pools[age][domain]) for domain in (0, 1) for age in ages
        ]
        z = trunk(features[torch.tensor(indices, device="cuda")])
        # Identity on the forward pass; reverse only the gradient into the age model.
        detached = z.detach()
        reversed_z = detached - GRADIENT_WEIGHT * (z - detached)
        a = torch.as_tensor(np.tile(ages, 2), device="cuda")
        bands = torch.bucketize(a, self.boundaries, right=True)
        condition = F.one_hot(bands, num_classes=len(AGES) + 1).to(z.dtype)
        return F.cross_entropy(self.classifier(torch.cat((reversed_z, condition), dim=1)), self.labels)


def balanced_probe_data(a, b):
    x, ages = joined(a, b)
    labels = source_labels(a, b)
    rng = np.random.default_rng(42)
    idx = np.concatenate([
        rng.choice(group, size=min(map(len, pools)), replace=False)
        for pools in age_pools(ages, labels).values()
        for group in pools
    ])
    selected = labels[idx]
    if not np.array_equal(
        np.sort(ages[idx][selected == 0]), np.sort(ages[idx][selected == 1])
    ):
        raise ValueError("Probe data must match exact ages across sources")
    return x[idx], selected


@torch.inference_mode()
def representation(model, x):
    model.eval()
    return torch.cat([
        model.trunk(batch).cpu() for batch in torch.as_tensor(x, device="cuda").split(1024)
    ]).numpy()


def origin_probe(model, train, validation):
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    classifier.fit(representation(model, train[0]), train[1])
    return float(classifier.score(representation(model, validation[0]), validation[1]))


def main():
    setup_torch("cuda", 4)
    protocol, train, selection = load_comparison_data(ROOT)
    utk = joined((train.features, train.age), load_extra("train"))
    clap = load_split("clap_train")
    training = joined(utk, clap)
    domains = source_labels(utk, clap)
    val = (selection.features, selection.age)
    clap_val = load_split("clap_val")
    selection = joined(val, clap_val)
    calibration = calibration_split(ROOT, protocol)
    splits = {
        "utk_extra_validation": load_extra("eval"),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    baseline = read_json(ROOT / "reports/paper-replication/five-bands.json")
    if len(training[1]) != baseline["training_n"] or len(calibration[1]) != baseline["calibration_n"]:
        raise ValueError("Reference and intervention must use the same data")
    references = {r["seed"]: r for r in baseline["runs"]}
    probe_train = balanced_probe_data(val, clap_val)
    probe_eval = balanced_probe_data(splits["utk_extra_validation"], splits["clap_test"])
    rows = []
    for seed in protocol["training"]["seeds"]:
        path = CACHE / "heads" / f"five_bands-{seed}.pt"
        previous = references[seed]
        if file_sha256(path) != previous["checkpoint_sha256"]:
            raise ValueError("Reference checkpoint has changed")
        control = BandMLP().cuda()
        control.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        orig = evaluate(control, calibration, splits)
        if orig != previous["five_bands"]:
            raise ValueError("Archived five-band scores did not reproduce")
        original_probe = origin_probe(control, probe_train, probe_eval)
        print(f"Training source-invariant five bands, seed {seed}; reference probe {original_probe:.3f}", flush=True)
        torch.manual_seed(seed + 10_000)
        source = SourceObjective(training[1], domains, seed).cuda()
        model, epoch, mae = fit_bands(seed, training, selection, protocol, source_objective=source)
        revised = evaluate(model, calibration, splits)
        new_probe = origin_probe(model, probe_train, probe_eval)
        cp = CACHE / "heads" / f"five_bands_source-{seed}.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, cp)
        rows.append({
            "seed": seed,
            "independent_questions": orig,
            "five_bands": revised,
            "origin_probe": {"control": original_probe, "source_invariant": new_probe},
            "epoch": epoch,
            "selection_mae": mae,
            "checkpoint_sha256": file_sha256(cp),
        })
        print(f"Seed {seed}: revised origin probe {new_probe:.3f}", flush=True)
    summary = summarize(rows, splits)
    # Give the borrowed two-way comparison fields names specific to this experiment.
    for split in summary.values():
        for mode in split.values():
            for item in mode.values():
                item["control"] = item.pop("independent_questions")
                item["source_invariant"] = item.pop("five_bands")
    for row in rows:
        row["control"] = row.pop("independent_questions")
        row["source_invariant"] = row.pop("five_bands")
    out = ROOT / "reports/paper-replication/five-bands-source.json"
    out.write_text(json.dumps({
        "training_n": len(training[1]),
        "training_sources": {"utkface": len(utk[1]), "clap2016": len(clap[1])},
        "source_probe_n": {"fit": len(probe_train[1]), "evaluation": len(probe_eval[1])},
        "source_gradient_weight": GRADIENT_WEIGHT,
        "paired_source_examples_per_training_batch": AUX_PAIRS,
        "probe_mean": {key: mean(r["origin_probe"][key] for r in rows)
                       for key in ("control", "source_invariant")},
        "evaluation_n": {n: len(v[1]) for n, v in splits.items()},
        "utk_reserved_test_used": False,
        "summary": summary,
        "runs": rows,
    }, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
