"""Compare the five-band/apparent-age/13+16 model with two published baselines."""
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import mlflow
import torch

from tools.evaluate_clap_factorial import cc, scores


def main():
    cc.setup_torch("cpu", 4)
    client = mlflow.MlflowClient(tracking_uri="http://127.0.0.1:15000")
    def load(name):
        return json.loads((cc.REPORTS / name).read_text(encoding="utf-8"))

    arm = "idade+faixas+aparente+13/16"
    old = load("full-factorial.json")["runs"][arm]
    ref = {(r["variant"], r["seed"]): r for r in load("cutoff-sources.json")["runs"]}
    prior = load("clap-factorial-2026.json")["runs"][arm]
    protocol, _, _ = cc.load_comparison_data(cc.ROOT)
    sets = {"utk_cal": cc.bands.calibration_split(cc.ROOT, protocol),
            "clap_val": cc.ways.load_split("clap_val"), "utk_extra": cc.bands.load_extra("eval"),
            "clap_test": cc.ways.load_split("clap_test")}
    assert [(len(y), int((y < 18).sum())) for _, y in sets.values()] == [
        (1499, 270), (1500, 299), (1747, 328), (1978, 380)]
    output = []
    for row in old:
        seed = row["seed"]
        with TemporaryDirectory() as temp:
            path = Path(client.download_artifacts(row["run_id"], "model/head.pt", temp))
            sha = cc.ways.file_sha256(path)
            state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["extra"] is not None
        model = cc.bands.BandMLP()
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        preds = {k: scores(model, x, False, True) for k, (x, _) in sets.items()}
        cut = {k: float(cc.operating_point(preds[k], sets[k][1] < 18, .99)["cutoff"])
               for k in ("utk_cal", "clap_val")}
        cut["midpoint"] = mean(cut.values())
        for ds, src in [("utk_extra", "utk_cal"), ("clap_test", "clap_val"),
                        ("utk_extra", "midpoint"), ("clap_test", "midpoint")]:
            actual = sets[ds][1] < 18
            stats = cc.binary_counts(actual, preds[ds] >= cut[src])
            label = "CLAP2016" if ds == "clap_test" else "UTKFace extra"
            fixed = cc.binary_counts(actual, preds[ds] >= cut["utk_cal"])
            assert all(fixed[k] == row["eval"][label][k] for k in ("tp", "tn", "fp", "fn"))
            if (seed, ds, src) == (2026, "clap_test", "clap_val"):
                assert prior["sha256"] == sha and prior["test"] == stats
            result = {v: ref[v, seed]["metrics"][src][ds] for v in ("age_only", "age_plus_four")}
            result["combined"] = stats
            output.append({"seed": seed, "dataset": ds, "cut_source": src, "combined_cut": cut[src],
                           "run_id": row["run_id"], "sha256": sha, "models": result})
    assert len({(r["seed"], r["dataset"], r["cut_source"]) for r in output}) == len(output) == 12
    (cc.REPORTS / "combined-cutoffs.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for r in output:
        print(r["seed"], r["dataset"], r["cut_source"],
              [(round(m["f2"], 5), round(100*m["recall"], 3)) for m in r["models"].values()])


if __name__ == "__main__":
    main()
