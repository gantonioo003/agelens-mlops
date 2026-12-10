"""Compare recall-tail, ordinal, apparent-age and F1 objectives for five bands."""

import csv
import io
import json
import math
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import file_sha256
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE, load_split, split_rows
from tools.run_multiage_bands import AGES, LT18, BandMLP, evaluate, fit_bands, scores
from tools.run_multiage_three_ways import joined

TARGET_F1 = 0.99
WEIGHT = 0.25
NAMES = ("recall_tail", "ordinal", "apparent_age", "soft_f1")


def read_apparent(utk_n, clap_ages):
    archive = ROOT / "data/raw/appa-real-release.zip"
    expected = read_json(ROOT / "reports/data-sources/clap2016.json")["archive_sha256"]
    if file_sha256(archive) != expected:
        raise ValueError("APPA-REAL release archive changed")
    with ZipFile(archive) as z:
        [name] = [x for x in z.namelist() if x.endswith("/gt_avg_train.csv")]
        labels = {
            r["file_name"]: (int(r["real_age"]), float(r["apparent_age_avg"]))
            for r in csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
        }
    _, rows = split_rows("clap_train")
    data = [
        labels[r["relative_path"].rsplit("/", 1)[-1].removesuffix("_face.jpg")]
        for r in rows
    ]
    real, apparent = np.array(data).T
    if not np.array_equal(real, clap_ages) or not np.isfinite(apparent).all():
        raise ValueError("Apparent-age rows do not match the training features")
    return np.concatenate((np.full(utk_n, -1, dtype=np.int64), np.searchsorted(AGES, apparent, side="right")))


class Objective(nn.Module):
    def __init__(self, name, apparent, seed, *, f1_target=TARGET_F1):
        super().__init__()
        self.name = name
        self.f1_target = f1_target
        if name == "apparent_age":
            torch.manual_seed(seed + 10_000)
            self.head = nn.Linear(512, len(AGES) + 1)
            self.register_buffer("apparent", torch.as_tensor(apparent, dtype=torch.long))

    def forward(self, hidden, logits, age, band, rows):
        if self.name == "apparent_age":
            target = self.apparent[rows]
            item = F.cross_entropy(self.head(hidden), target, ignore_index=-1, reduction="none")
            return WEIGHT * item.sum() / (target >= 0).sum().clamp_min(1)
        p = logits.softmax(dim=1)
        if self.name == "ordinal":
            groups = torch.arange(p.shape[1], device=p.device)
            crossed = (groups[None, :] - band[:, None]).abs()
            return WEIGHT * (crossed * p).sum(dim=1).mean() / len(AGES)
        younger = age < 18
        mask = younger.to(p.dtype)
        if self.name == "soft_f1":
            score = p[:, :LT18 + 1].sum(dim=1)
            soft_f1 = (2 * (mask * score).sum()) / (mask.sum() + score.sum()).clamp_min(1e-6)
            return WEIGHT * (self.f1_target - soft_f1).relu()
        if self.name != "recall_tail":
            raise ValueError("Unknown objective")
        # Rank the least confidently detected minors above the adults most likely to trigger.
        s = logits[:, :LT18 + 1].logsumexp(dim=1) - logits[:, LT18 + 1:].logsumexp(dim=1)
        rank = torch.arange(len(s), device=s.device)
        pos = s.masked_fill(~younger, float("inf")).sort().values
        neg = s.masked_fill(younger, -float("inf")).sort(descending=True).values
        tail = rank < torch.ceil(0.01 * mask.sum())
        hard = rank < torch.ceil(0.50 * (1 - mask).sum())
        gaps = neg.masked_fill(~hard, 0)[:, None] - pos.masked_fill(~tail, 0)[None, :]
        pairs = hard[:, None] & tail[None, :]
        return WEIGHT * (F.softplus(gaps) * pairs).sum() / pairs.sum().clamp_min(1)


def choose_f1_threshold(p, actual, *, minimum=None):
    if not np.isfinite(p).all() or not actual.any() or actual.all():
        raise ValueError("F1 calibration requires finite scores and both classes")
    order = np.argsort(-p, kind="stable")
    s, y = p[order], actual[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    hits = np.cumsum(y)[ends]
    values = 2 * hits / (ends + 1 + y.sum())
    if minimum is not None:
        feasible = np.flatnonzero(values >= minimum)
        if not len(feasible):
            raise ValueError(f"No calibration cutoff meets F1 >= {minimum}")
        idx = max(feasible, key=lambda i: (hits[i], values[i], s[ends[i]]))
        return float(s[ends[idx]])
    # Endpoints are ordered from smallest to largest review set. Prefer higher recall on ties.
    idx = ends[np.flatnonzero(values == values.max())[-1]]
    return float(s[idx])


def score_f1(model, calibration, splits):
    p = scores(model, calibration[0])[:, LT18]
    truth = calibration[1] < 18
    cut = choose_f1_threshold(p, truth)
    return {
        "cutoff": cut,
        "calibration": binary_counts(truth, p >= cut),
        "evaluation": {
            name: binary_counts(y < 18, scores(model, x)[:, LT18] >= cut)
            for name, (x, y) in splits.items()
        },
    }


def metrics(model, calibration, splits):
    return {
        "recall_target": evaluate(model, calibration, splits),
        "f1_cutoff": score_f1(model, calibration, splits),
    }


def compare(rows, splits):
    modes = (
        ("fixed_recall_cutoff", lambda r, n: r["recall_target"]["evaluation"][n]["fixed"]),
        ("matched_recall_diagnostic", lambda r, n: r["recall_target"]["evaluation"][n]["matched_diagnostic"]),
        ("max_f1_calibration_cutoff", lambda r, n: r["f1_cutoff"]["evaluation"][n]),
    )
    out = {}
    for n in splits:
        out[n] = {}
        for mode, extract in modes:
            if n == "fgnet_test" and mode == "matched_recall_diagnostic":
                continue
            out[n][mode] = {}
            for variant in ("reference", *NAMES):
                result = {}
                for key in ("f1", "f2", "recall", "fp", "fn", "fpr"):
                    vals = [extract(r[variant], n)[key] for r in rows]
                    reference = [extract(r["reference"], n)[key] for r in rows]
                    delta = [v - base for v, base in zip(vals, reference, strict=True)]
                    result[key] = {
                        "mean": mean(vals), "paired_delta": mean(delta), "delta_sd": stdev(delta),
                        "by_seed": vals,
                    }
                out[n][mode][variant] = result
    return out


def main():
    setup_torch("cuda", 4)
    protocol, train, val = load_comparison_data(ROOT)
    utk = joined((train.features, train.age), load_extra("train"))
    clap = load_split("clap_train")
    training = joined(utk, clap)
    apparent = read_apparent(len(utk[1]), clap[1])
    val = joined((val.features, val.age), load_split("clap_val"))
    calibration = calibration_split(ROOT, protocol)
    splits = {
        "utk_extra_validation": load_extra("eval"),
        "clap_test": load_split("clap_test"),
        "fgnet_test": load_split("fgnet_test"),
    }
    history = read_json(ROOT / "reports/paper-replication/five-bands.json")
    if len(training[1]) != history["training_n"] or len(calibration[1]) != history["calibration_n"]:
        raise ValueError("Training and calibration must match the reference")
    runs = []
    for ref in history["runs"]:
        seed = ref["seed"]
        checkpoint = CACHE / "heads" / f"five_bands-{seed}.pt"
        if file_sha256(checkpoint) != ref["checkpoint_sha256"]:
            raise ValueError("Reference checkpoint changed")
        model = BandMLP().cuda()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        row = {"seed": seed, "reference": metrics(model, calibration, splits)}
        if row["reference"]["recall_target"] != ref["five_bands"]:
            raise ValueError("Reference scores differ from the five-band experiment")
        for name in NAMES:
            print(f"Training {name}, seed {seed}", flush=True)
            obj = Objective(name, apparent, seed).cuda()
            model, epoch, mae = fit_bands(seed, training, val, protocol, task_objective=obj)
            path = CACHE / "heads" / f"five_bands_{name}-{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
            row[name] = {
                **metrics(model, calibration, splits), "epoch": epoch,
                "mae_selection": mae, "checkpoint_sha256": file_sha256(path),
            }
            assert math.isfinite(mae)
        runs.append(row)
    path = ROOT / "reports/paper-replication/five-bands-objectives.json"
    path.write_text(json.dumps({
        "training_n": len(training[1]),
        "apparent_training_n": int((apparent >= 0).sum()),
        "calibration_n": len(calibration[1]),
        "evaluation_n": {k: len(v[1]) for k, v in splits.items()},
        "f1_target": TARGET_F1,
        "auxiliary_weight": WEIGHT,
        "utk_reserved_test_used": False,
        "summary": compare(runs, splits),
        "runs": runs,
    }, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
