"""Cross four independent switches with a pre-specified under-18 readout."""
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import mlflow
import torch
from torch import nn
from torch.nn import functional as F

from tools import run_common_control as cc


def fit(flags, seed, train, val, config, apparent, cal, test):
    four, bands, auxiliary, extras = flags
    thresholds = (*cc.bands.AGES * four, *cc.EXTRAS * extras)
    model = cc.ways.make_model("age_only", seed, configuration=(thresholds, False))
    if bands:
        torch.manual_seed(seed + 5000)
        model.band_head = nn.Linear(512, 5).cuda()
    aux = cc.Objective("apparent_age", apparent, seed).cuda() if auxiliary else None
    optimizer = torch.optim.Adam(
        [*model.parameters(), *(aux.parameters() if aux is not None else ())], lr=cc.LR,
    )
    x = torch.as_tensor(train[0], device="cuda")
    y = torch.as_tensor(train[1], device="cuda", dtype=torch.long)
    bands_y = torch.bucketize(y, y.new_tensor(cc.bands.AGES), right=True)
    bins_y = (y[:, None] < y.new_tensor(thresholds)).float()
    total = 4 * config["binary_head_weight"]
    units = 4 * bands + len(thresholds)
    weights = cc.sampler_weights(train[1], config["age_sampling_bin_upper_edges"])
    rng = torch.Generator().manual_seed(seed)
    best = float("inf")
    for epoch in range(1, cc.EPOCHS + 1):
        model.train()
        draws = torch.multinomial(weights, len(y), replacement=True, generator=rng)
        for rows in draws.to("cuda").split(cc.BATCH):
            optimizer.zero_grad(set_to_none=True)
            hidden = model.trunk(x[rows])
            loss = F.cross_entropy(model.age_head(hidden), y[rows])
            if thresholds:
                loss += total / units * F.binary_cross_entropy_with_logits(
                    model.binary_logits(hidden), bins_y[rows], reduction="none",
                ).mean(0).sum()
            if bands:
                loss += 4 * total / units * F.cross_entropy(model.band_head(hidden), bands_y[rows])
            if aux is not None:
                loss += aux(hidden, None, None, None, rows)
            loss.backward()
            optimizer.step()
        mae = cc.mae_years(val[1], cc.predict_age(model, val[0]))
        mlflow.log_metric("selection_mae", float(mae), step=epoch)
        if mae < best:
            best, best_epoch = mae, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()

    @torch.inference_mode()
    def score(features):
        if not bands and not four:
            return -cc.predict_age(model, features)
        vals = []
        for chunk in torch.as_tensor(features, device="cuda").split(1024):
            h = model.trunk(chunk)
            vals.append(model.band_head(h).softmax(1)[:, :3].sum(1) if bands else
                        model.binary_logits(h)[:, thresholds.index(18)].sigmoid())
        return torch.cat(vals).cpu().numpy()

    cutoff = cc.operating_point(score(cal[0]), cal[1] < 18, .99)["cutoff"]
    results = {ds: cc.binary_counts(ages < 18, score(features) >= cutoff)
               for ds, (features, ages) in test.items()}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pt"
        torch.save(state, path)
        mlflow.log_artifact(str(path), "model")
    return {"seed": seed, "epoch": best_epoch, "selection_mae": best,
            "cutoff": cutoff, "eval": results}


def main():
    cc.setup_torch("cuda", 4)
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    mlflow.set_experiment("AgeLens-fatorial-completo")
    load = lambda name: json.loads((cc.REPORTS / name).read_text(encoding="utf-8"))
    prev = load("common-control.json")["runs"]
    age = load("age-only-fixed.json")
    protocol, base, sel = cc.load_comparison_data(cc.ROOT)
    utk = cc.ways.joined((base.features, base.age), cc.bands.load_extra("train"))
    clap = cc.bands.load_split("clap_train")
    train = cc.ways.joined(utk, clap)
    val = cc.ways.joined((sel.features, sel.age), cc.bands.load_split("clap_val"))
    apparent = cc.read_apparent(len(utk[1]), clap[1])
    cal = cc.bands.calibration_split(cc.ROOT, protocol)
    test = {"UTKFace extra": cc.bands.load_extra("eval"), "CLAP2016": cc.bands.load_split("clap_test"),
            "FG-NET": cc.bands.load_split("fgnet_test")}
    assert [len(z[1]) for z in [train, val, cal, *test.values()]] == [19402, 3000, 1499, 1747, 1978, 1002]
    config = protocol["training"]
    records = {}
    path = cc.REPORTS / "full-factorial.json"
    for flags in product((False, True), repeat=4):
        q, b, a, e = flags
        name = "+".join(["idade", *(s for s, v in zip(("4p", "faixas", "aparente", "13/16"), flags) if v)])
        key = "+".join(s for s, v in (("faixas", b), ("13/16", e), ("aparente", a)) if v) or "D"
        if not any(flags):
            records[name] = age
        elif q != b:
            records[name] = [{"seed": r["seed"], "run_id": r["run_id"], "cutoff": r["cuts"]["18"],
                              "eval": {ds: vals["18"] for ds, vals in r["eval"].items()}} for r in prev[key]]
        else:
            records[name] = []
            for seed in config["seeds"]:
                print(name, seed, flush=True)
                with mlflow.start_run(run_name=f"{name}-{seed}") as run:
                    mlflow.log_params(dict(zip(("four", "bands", "apparent", "heads13_16"), flags)) |
                                      {"seed": seed, "calibration": "UTKFace", "epochs": cc.EPOCHS,
                                       "lr": cc.LR, "batch_size": cc.BATCH, "target": .99,
                                       "readout": "sum_bands" if b else "negative_age"})
                    r = fit(flags, seed, train, val, config, apparent, cal, test)
                    r["run_id"] = run.info.run_id
                    mlflow.log_dict(r, "evaluation.json")
                    mlflow.log_metrics({f"{ds}.{k}": v for ds, stats in r["eval"].items() for k, v in stats.items()})
                    records[name].append(r)
    summary = {}
    for name, runs in records.items():
        assert sorted(r["seed"] for r in runs) == [17, 42, 2026]
        for r in runs:
            for ds, stats in r["eval"].items():
                assert sum(stats[k] for k in ("tp", "tn", "fp", "fn")) == len(test[ds][1])
        summary[name] = {ds: {m: mean(r["eval"][ds][m] for r in runs) for m in ("recall", "f2", "fp")}
                         for ds in test}
        averages = [mean(r["eval"][ds]["f2"] for ds in test) for r in runs]
        summary[name].update(f2_mean=mean(averages), f2_seed_sd=stdev(averages),
                             min_mean_recall=min(summary[name][ds]["recall"] for ds in test))
    assert len(records) == 16
    path.write_text(json.dumps({"target_age": 18, "calibration": "UTKFace", "target_recall": .99,
                               "test_reserved_used": False, "runs": records, "summary": summary},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, v in sorted(summary.items(), key=lambda item: -item[1]["f2_mean"]):
        print(name, *(round(v[ds]["f2"], 5) for ds in test), round(v["f2_mean"], 5),
              round(v["min_mean_recall"], 5))


if __name__ == "__main__":
    main()
