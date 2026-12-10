"""Compare seven AgeLens ideas without opening the reserved UTKFace test."""

import json
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn import functional as F

from agelens.age_mlp import setup_torch
from agelens.baselines import binary_counts, load_comparison_data
from agelens.farl import file_sha256
from agelens.multi_age import COMMON_THRESHOLDS
from scripts.prepare_assets import ROOT
from services.inference.prepare import calibration_split, operating_point
from tools.compare_lt18_gap import read_json
from tools.expanded_age_data import load_extra
from tools.prepare_multiage_features import CACHE as PAPER_CACHE
from tools.prepare_multiage_features import load_split
from tools.prepare_seven_ideas import CACHE, EVAL_NAMES, JPEG_QUALITY, load
from tools.run_multiage_three_ways import TARGET, fit, joined, make_model

LT18 = COMMON_THRESHOLDS.index(18)
WEIGHT = 0.25
PAIR_BATCH = 16
EVALUATION = ("utk_extra_eval", *EVAL_NAMES)


@torch.inference_mode()
def scores(model, x):
    model.eval()
    out = []
    ages = torch.arange(102, device="cuda")
    for batch in torch.as_tensor(x, device="cuda").split(1024):
        age_logits, binary = model.joint_logits(batch)
        p = age_logits.softmax(dim=1)
        out.append(torch.stack((binary[:, LT18].sigmoid(), -(p @ ages.float()), p[:, :18].sum(1)), 1))
    return dict(zip(("direct", "average_age", "votes"), torch.cat(out).cpu().numpy().T, strict=True))


def cuts(model, split):
    return {
        name: operating_point(p, split[1] < 18, TARGET)["cutoff"]
        for name, p in scores(model, split[0]).items()
    }


def measure(p, y, cut):
    return binary_counts(y < 18, p >= cut)


def age_band(p, y, cut):
    zones = ((15, 17), (18, 21), (22, 25), (26, 101))
    errors = (p >= cut) != (y < 18)
    return {
        f"{lo}-{hi}": {
            "n": int(((y >= lo) & (y <= hi)).sum()),
            "errors": int((errors & (y >= lo) & (y <= hi)).sum()),
        }
        for lo, hi in zones
    }


def paired_loss(_model, _all, ages, logits):
    younger = (ages >= 15) & (ages <= 17)
    older = (ages >= 18) & (ages <= 20)
    pairs = younger[:, None] & older[None, :]
    s = logits[:, LT18]
    pair_errors = F.softplus(s[None, :] - s[:, None])
    return WEIGHT * (pair_errors * pairs).sum() / pairs.sum().clamp_min(1)


def make_jpeg_loss(cache, seed):
    compressed = torch.as_tensor(cache["features"], device="cuda")
    original = torch.as_tensor(cache["indices"], device="cuda")
    random = torch.Generator().manual_seed(seed)

    def jpeg_loss(model, all_features, _ages, _logits):
        idx = torch.randint(len(compressed), (PAIR_BATCH,), generator=random).cuda()
        with torch.no_grad():
            p = model.joint_logits(all_features[original[idx]])[1][:, LT18].sigmoid()
        q = model.joint_logits(compressed[idx])[1][:, LT18].sigmoid()
        return WEIGHT * F.mse_loss(q, p)

    return jpeg_loss


def no_extra_train(model, calibration, splits, altered):
    cut = cuts(model, calibration)
    out = {}
    for name, (features, ages) in splits.items():
        p = scores(model, features)
        direct = measure(p["direct"], ages, cut["direct"])
        review = (p["direct"] >= cut["direct"]) != (-p["average_age"] < 18)
        automatic = ~review
        younger = ages < 18
        output_minor = p["direct"] >= cut["direct"]
        review_counts = {
            "review": int(review.sum()),
            "review_adults": int((review & ~younger).sum()),
            "review_minors": int((review & younger).sum()),
            "automatic_fp": int((automatic & ~younger & output_minor).sum()),
            "automatic_fn": int((automatic & younger & ~output_minor).sum()),
        }
        out[name] = {
            "direct": direct,
            "average_age": measure(p["average_age"], ages, cut["average_age"]),
            "votes": measure(p["votes"], ages, cut["votes"]),
            "review": review_counts,
            "direct_by_age": age_band(p["direct"], ages, cut["direct"]),
        }
        if name == "utk_extra_eval":
            out[name]["matched_recall_diagnostic"] = {
                key: operating_point(value, younger, TARGET)["metrics"] for key, value in p.items()
            }
        if name in EVAL_NAMES:
            for mode in ("jpeg", "no_background"):
                changed_x = altered[f"{mode}_{name}"]["features"]
                q = scores(model, changed_x)["direct"]
                out[name][mode] = {
                    "metrics": measure(q, ages, cut["direct"]),
                    "changed_decisions": int(((q >= cut["direct"]) != output_minor).sum()),
                    "mean_score_shift": float(np.abs(q - p["direct"]).mean()),
                }
    return out


def evaluate_trained(model, calibration, splits, altered, include_jpeg=False):
    cut = cuts(model, calibration)["direct"]
    out = {}
    for name, (features, ages) in splits.items():
        p = scores(model, features)["direct"]
        out[name] = {"direct": measure(p, ages, cut), "by_age": age_band(p, ages, cut)}
        if name == "utk_extra_eval":
            out[name]["matched_recall_diagnostic"] = operating_point(p, ages < 18, TARGET)["metrics"]
        if include_jpeg and name in EVAL_NAMES:
            q = scores(model, altered[f"jpeg_{name}"]["features"])["direct"]
            out[name]["jpeg"] = {
                "metrics": measure(q, ages, cut),
                "changed_decisions": int(((q >= cut) != (p >= cut)).sum()),
                "mean_score_shift": float(np.abs(q - p).mean()),
            }
    return out


def load_resnet(parts, expected_age):
    x, y = joined(*[(r["features"], r["age"]) for r in (load(f"resnet_{p}") for p in parts)])
    if not np.array_equal(y, expected_age):
        raise ValueError("ResNet and FaRL data order differs")
    return x, y


def mean_label_stats(values):
    return {
        field: {"mean": mean(row[field] for row in values), "sd": stdev(row[field] for row in values)}
        for field in ("f2", "recall", "fpr", "tp", "fp", "fn", "tn")
    }


def main():
    setup_torch("cuda", 4)
    protocol, train, val = load_comparison_data(ROOT)
    fit_data = joined((train.features, train.age), load_extra("train"), load_split("clap_train"))
    select_data = joined((val.features, val.age), load_split("clap_val"))
    calibration = calibration_split(ROOT, protocol)
    splits = {"utk_extra_eval": load_extra("eval"), **{name: load_split(name) for name in EVAL_NAMES}}
    altered = {f"{mode}_{name}": load(f"{mode}_{name}") for mode in ("jpeg", "no_background")
               for name in EVAL_NAMES}
    for key, arr in altered.items():
        name = next(name for name in EVAL_NAMES if key.endswith(name))
        if not np.array_equal(arr["age"], splits[name][1]):
            raise ValueError("Modified and original images do not align")
    jpeg = load("jpeg_train")
    if not np.array_equal(fit_data[1][jpeg["indices"]], jpeg["age"]):
        raise ValueError("Training JPEG pairs do not align")
    resnet_train = load_resnet(("utk_train", "utk_extra_train", "clap_train"), fit_data[1])
    resnet_select = load_resnet(("utk_selection", "clap_val"), select_data[1])
    resnet_cal = load_resnet(("utk_calibration",), calibration[1])
    resnet_splits = {n: load_resnet((n,), data[1]) for n, data in splits.items()}
    history = read_json(ROOT / "reports/paper-replication/three-ways-two-bases.json")
    original = {r["seed"]: r for r in history["runs"] if r["variant"] == "paper_F"}
    prior = read_json(ROOT / "reports/paper-replication/three-extensions.json")
    prior_runs = {run["seed"]: run for run in prior["runs"]}
    reports = []
    for seed in protocol["training"]["seeds"]:
        path = PAPER_CACHE / "heads" / f"paper_F-{seed}.pt"
        if file_sha256(path) != original[seed]["checkpoint_sha256"]:
            raise ValueError("Archived F checkpoint changed")
        model = make_model("paper_F", seed)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        base = no_extra_train(model, calibration, splits, altered)
        for n in EVAL_NAMES:
            expected = original[seed]["fixed_before_test"][n]["thresholds"]["18"]
            if base[n]["direct"] != expected:
                raise ValueError("Archived F baseline did not replay")
        row = {
            "seed": seed,
            "reference_and_no_fit": base,
            "add_13_16": {
                n: {
                    "metrics": prior_runs[seed]["plus_13_16"]["fixed_before_test"][n]["thresholds"],
                    "control": prior_runs[seed]["paper_F"]["fixed_before_test"][n]["thresholds"],
                }
                for n in EVAL_NAMES
            },
        }
        for name, training, selection, cal, data, loss in (
            ("resnet18", resnet_train, resnet_select, resnet_cal, resnet_splits, None),
            ("paired_ages", fit_data, select_data, calibration, splits, paired_loss),
            ("jpeg_consistency", fit_data, select_data, calibration, splits, make_jpeg_loss(jpeg, seed)),
        ):
            print(f"Training {name}, seed {seed}", flush=True)
            model, epoch, mae = fit(
                "paper_F", seed, training, selection, protocol["training"], auxiliary_loss=loss,
            )
            target = CACHE / f"{name}-{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, target)
            row[name] = {
                "epoch": epoch, "selection_mae": mae, "checkpoint_sha256": file_sha256(target),
                "splits": evaluate_trained(model, cal, data, altered, name == "jpeg_consistency"),
            }
        reports.append(row)
    summary = {
        n: {
            **{k: mean_label_stats([r["reference_and_no_fit"][n][k] for r in reports])
               for k in ("direct", "average_age", "votes")},
            **{k: mean_label_stats([r[k]["splits"][n]["direct"] for r in reports])
               for k in ("resnet18", "paired_ages", "jpeg_consistency")},
        }
        for n in EVALUATION
    }
    out = ROOT / "reports/paper-replication/seven-ideas.json"
    out.write_text(json.dumps({
        "training_n": len(fit_data[1]),
        "calibration_n": len(calibration[1]),
        "test_reserved_utk_read": False,
        "jpeg_quality": JPEG_QUALITY,
        "jpeg_train_pairs": len(jpeg["indices"]),
        "evaluation_n": {n: len(s[1]) for n, s in splits.items()},
        "background_mask_mean_area": {
            n: float(altered[f"no_background_{n}"]["mask_fraction"].mean()) for n in EVAL_NAMES
        },
        "summary": summary,
        "runs": reports,
    }, indent=2) + "\n", encoding="utf-8")
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
