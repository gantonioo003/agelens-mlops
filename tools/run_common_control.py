"""Compare three interventions and their combinations against the same model D."""

import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import mlflow
import torch
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import predict_age, setup_torch
from agelens.baselines import binary_counts, load_comparison_data, mae_years
from services.inference.prepare import operating_point
from tools import run_multiage_bands as bands
from tools import run_multiage_three_ways as ways
from tools.compare_multiage_paper import BATCH, EPOCHS, LR, sampler_weights
from tools.run_multiage_objectives import WEIGHT, Objective, read_apparent
from tools.track_final_contributions import REPORTS, ROOT

EXTRAS = (13, 16)
LIMITS = (13, 16, 18)
METRICS = ("f2", "recall", "fp", "fn", "precision", "fpr")


def train_arm(seed, config, train, val, apparent, *, use_bands, use_apparent, use_extra):
    torch.manual_seed(seed)
    if use_bands:
        model = bands.BandMLP().cuda()
        torch.manual_seed(seed + 5000)
        additional = nn.Linear(512, 2).cuda() if use_extra else None
    else:
        heads = (*bands.AGES, *EXTRAS) if use_extra else bands.AGES
        model = ways.make_model("age_plus_four", seed, configuration=(heads, False))
        additional = None
    aux = Objective("apparent_age", apparent, seed).cuda() if use_apparent else None
    params = list(model.parameters())
    for head in (additional, aux):
        if head is not None:
            params.extend(head.parameters())
    opt = torch.optim.Adam(params, lr=LR)
    x = torch.as_tensor(train[0], device="cuda")
    y = torch.as_tensor(train[1], dtype=torch.long, device="cuda")
    rng = torch.Generator().manual_seed(seed)
    weights = sampler_weights(train[1], config["age_sampling_bin_upper_edges"])
    band_y = torch.bucketize(y, y.new_tensor(bands.AGES), right=True)
    binary_limits = EXTRAS if use_bands else model.thresholds
    binary_y = (y[:, None] < y.new_tensor(binary_limits)).float()
    budget = len(bands.AGES) * config["binary_head_weight"]
    weight = budget / (len(bands.AGES) + len(EXTRAS) * use_extra)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        draws = torch.multinomial(weights, len(y), replacement=True, generator=rng)
        for rows in draws.to("cuda").split(BATCH):
            opt.zero_grad(set_to_none=True)
            hidden = model.trunk(x[rows])
            loss = F.cross_entropy(model.age_head(hidden), y[rows])
            if use_bands:
                band_logits = model.band_head(hidden)
                loss += weight * len(bands.AGES) * F.cross_entropy(band_logits, band_y[rows])
                if additional is not None:
                    logits = additional(hidden)
                    loss += weight * F.binary_cross_entropy_with_logits(
                        logits, binary_y[rows], reduction="none",
                    ).mean(0).sum()
            else:
                logits = model.binary_logits(hidden)
                loss += weight * F.binary_cross_entropy_with_logits(
                    logits, binary_y[rows], reduction="none",
                ).mean(0).sum()
            if aux is not None:
                loss += aux(hidden, None, None, None, rows)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
        mae = mae_years(val[1], predict_age(model, val[0]))
        mlflow.log_metric("val_mae", float(mae), step=epoch)
        if mae < best:
            best, best_epoch = mae, epoch
            checkpoint = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "extra": {k: v.detach().cpu() for k, v in additional.state_dict().items()}
                if additional is not None else None,
            }
    assert best_epoch
    model.load_state_dict(checkpoint["model"])
    if additional is not None:
        additional.load_state_dict(checkpoint["extra"])
    return model.eval(), additional, checkpoint, best_epoch, best


@torch.inference_mode()
def scores(model, extra, x):
    pred = {threshold: -predict_age(model, x) for threshold in LIMITS}
    labels = bands.AGES if isinstance(model, bands.BandMLP) else model.thresholds
    for age, score in zip(labels, bands.scores(model, x).T, strict=True):
        if age in LIMITS:
            pred[age] = score
    if extra is not None:
        tensor = torch.as_tensor(x, device="cuda")
        extras = torch.cat([extra(model.trunk(chunk)).sigmoid() for chunk in tensor.split(1024)]).cpu().numpy()
        pred.update(zip(EXTRAS, extras.T, strict=True))
    return pred


def evaluation(model, extra, cal, test):
    cal_pred = scores(model, extra, cal[0])
    cuts = {
        t: operating_point(cal_pred[t], cal[1] < t, ways.TARGET)["cutoff"] for t in LIMITS
    }
    out = {}
    for name, (x, age) in test.items():
        predicted = scores(model, extra, x)
        out[name] = {str(t): binary_counts(age < t, predicted[t] >= cuts[t]) for t in LIMITS}
    return cuts, out


def summarize(records, datasets):
    summary = {}
    for arm, rows in records.items():
        summary[arm] = {}
        for ds in datasets:
            data = summary[arm][ds] = {}
            for t in ("13", "16", "18"):
                data[t] = {}
                for metric in METRICS:
                    values = [row["eval"][ds][t][metric] for row in rows]
                    delta = [v - base["eval"][ds][t][metric] for v, base in zip(values, records["D"], strict=True)]
                    data[t][metric] = {"mean": mean(values), "sd": stdev(values), "delta_vs_D": mean(delta)}
    return summary


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    mlflow.set_experiment("AgeLens-controle-D-combinacoes")
    setup_torch("cuda", 4)
    protocol, base, selection = load_comparison_data(ROOT)
    utk = ways.joined((base.features, base.age), bands.load_extra("train"))
    clap = bands.load_split("clap_train")
    train = ways.joined(utk, clap)
    val = ways.joined((selection.features, selection.age), bands.load_split("clap_val"))
    apparent = read_apparent(len(utk[1]), clap[1])
    cal = bands.calibration_split(ROOT, protocol)
    test = {
        "UTKFace extra": bands.load_extra("eval"),
        "CLAP2016": bands.load_split("clap_test"),
        "FG-NET": bands.load_split("fgnet_test"),
    }
    assert (len(train[1]), len(val[1]), len(cal[1])) == (19402, 3000, 1499)
    records = {}
    config = protocol["training"]
    for use_bands, use_extra, use_apparent in product((False, True), repeat=3):
        name = "+".join(x for x, enabled in (
            ("faixas", use_bands), ("13/16", use_extra), ("aparente", use_apparent),
        ) if enabled) or "D"
        records[name] = []
        for seed in config["seeds"]:
            print(f"Training {name} seed {seed}", flush=True)
            with mlflow.start_run(run_name=f"{name}-{seed}") as run:
                mlflow.log_params({
                    "bands": use_bands, "extra_heads": use_extra, "apparent_age": use_apparent,
                    "auxiliary_weight": WEIGHT if use_apparent else 0, "seed": seed,
                    "epochs": EPOCHS, "lr": LR, "batch_size": BATCH, "recall_target": ways.TARGET,
                    "calibration": "UTKFace", "reserved_test_used": False,
                })
                m, e, ckpt, epoch, mae = train_arm(
                    seed, config, train, val, apparent, use_bands=use_bands,
                    use_extra=use_extra, use_apparent=use_apparent,
                )
                cuts, vals = evaluation(m, e, cal, test)
                row = {"seed": seed, "run_id": run.info.run_id, "epoch": epoch,
                       "selection_mae": mae, "cuts": cuts, "eval": vals}
                mlflow.log_metrics({
                    f"{ds}.{t}.{k}": v for ds, by_limit in vals.items() for t, counts in by_limit.items()
                    for k, v in counts.items()
                })
                mlflow.log_dict(row, "evaluation.json")
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "head.pt"
                    torch.save(ckpt, path)
                    mlflow.log_artifact(str(path), "model")
                records[name].append(row)
    result = {
        "train_n": len(train[1]), "selection_n": len(val[1]), "calibration_n": len(cal[1]),
        "reserved_test_used": False, "cutoff_target": ways.TARGET, "runs": records,
        "summary": summarize(records, test),
    }
    path = REPORTS / "common-control.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
