"""Paired comparison of D and D+13/16; never calibrate on FG-NET."""
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import mlflow
import torch

from tools import run_common_control as cc


def main():
    cc.setup_torch("cuda", 4)
    client = mlflow.MlflowClient(tracking_uri="http://127.0.0.1:15000")
    records = json.loads((cc.REPORTS / "common-control.json").read_text(encoding="utf-8"))
    protocol, _, _ = cc.load_comparison_data(cc.ROOT)
    calibration = {"UTKFace": cc.bands.calibration_split(cc.ROOT, protocol),
                   "CLAP2016": cc.ways.load_split("clap_val")}
    tests = {"UTKFace extra": cc.bands.load_extra("eval"),
             "CLAP2016": cc.ways.load_split("clap_test"),
             "FG-NET": cc.ways.load_split("fgnet_test")}
    origins = {"UTKFace extra": "UTKFace", "CLAP2016": "CLAP2016", "FG-NET": "CLAP2016"}
    rows = []
    for arm in ("D", "13/16"):
        for row in records["runs"][arm]:
            with TemporaryDirectory() as temp:
                path = Path(client.download_artifacts(row["run_id"], "model/head.pt", temp))
                state = torch.load(path, weights_only=True, map_location="cpu")["model"]
            limits = cc.bands.AGES + cc.EXTRAS if arm == "13/16" else cc.bands.AGES
            model = cc.ways.make_model("age_plus_four", row["seed"], configuration=(limits, False))
            model.load_state_dict(state)
            model.eval()
            cuts = {}
            for origin, (x, ages) in calibration.items():
                s = cc.scores(model, None, x)
                cuts[origin] = {t: float(cc.operating_point(s[t], ages < t, .99)["cutoff"]) for t in cc.EXTRAS}
            for ds, (x, ages) in tests.items():
                s = cc.scores(model, None, x)
                metrics = {}
                for t in cc.EXTRAS:
                    check = cc.binary_counts(ages < t, s[t] >= cuts["UTKFace"][t])
                    assert all(check[k] == row["eval"][ds][str(t)][k] for k in ("tp", "fn", "tn", "fp"))
                    metrics[t] = cc.binary_counts(ages < t, s[t] >= cuts[origins[ds]][t])
                rows.append({
                    "model": arm, "seed": row["seed"], "run_id": row["run_id"], "test": ds,
                    "calibration": origins[ds], "cutoffs": cuts[origins[ds]], "metrics": metrics,
                    "mean_f2": mean(m["f2"] for m in metrics.values()),
                })
    assert len(rows) == 18
    (cc.REPORTS / "limits-13-16-calibrated.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for ds in tests:
        print(ds, {arm: mean(r["mean_f2"] for r in rows if r["model"] == arm and r["test"] == ds)
                   for arm in ("D", "13/16")})


if __name__ == "__main__":
    main()
