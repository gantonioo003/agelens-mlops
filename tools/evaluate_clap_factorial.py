"""Evaluate the saved seed-2026 factorial checkpoints on CLAP at CLAP-val cuts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import torch

from tools import run_common_control as cc


@torch.inference_mode()
def scores(model, x, four, bands):
    if not four and not bands:
        return -cc.predict_age(model, x)
    output = []
    for chunk in torch.as_tensor(x, dtype=torch.float32).split(1024):
        h = model.trunk(chunk)
        if bands:
            output.append(model.band_head(h).softmax(1)[:, :3].sum(1))
        else:
            output.append(model.binary_logits(h)[:, model.thresholds.index(18)].sigmoid())
    return torch.cat(output).numpy()


def main():
    cc.setup_torch("cpu", 4)
    client = mlflow.MlflowClient(tracking_uri="http://127.0.0.1:15000")
    load = lambda name: json.loads((cc.REPORTS / name).read_text(encoding="utf-8"))
    old = load("full-factorial.json")["runs"]
    refs = {r["variant"]: r for r in load("cutoff-sources.json")["runs"] if r["seed"] == 2026}
    xv, yv = cc.ways.load_split("clap_val")
    xt, yt = cc.ways.load_split("clap_test")
    assert (len(yv), sum(yv < 18), len(yt), sum(yt < 18)) == (1500, 299, 1978, 380)
    results = {}
    for name in sorted(old, key=lambda n: (n not in ("idade", "idade+4p"), n)):
        row, = [r for r in old[name] if r["seed"] == 2026]
        parts = name.split("+")
        four, bands, extra = (token in parts for token in ("4p", "faixas", "13/16"))
        labels = (*cc.bands.AGES * four, *cc.EXTRAS * extra)
        with TemporaryDirectory() as tmp:
            if name == "idade":
                path = cc.ways.CACHE / "heads" / "age_only-2026.pt"
                assert cc.ways.file_sha256(path) == row["checkpoint_sha256"]
            else:
                file = "head.pt" if four != bands else "model.pt"
                path = Path(client.download_artifacts(row["run_id"], "model/" + file, tmp))
            digest = cc.ways.file_sha256(path)
            state = torch.load(path, weights_only=True, map_location="cpu")
        if "model" in state:
            state = state["model"]
        if bands and not four:
            model = cc.bands.BandMLP()
        else:
            w = cc.ways
            model = w.MultiAgeMLP((512, 512, 512), 102, labels) if labels else w.AgeMLP((512, 512, 512), 102)
            model.trunk = w.SharedTrunk(model.trunk[0])
            if bands:
                model.band_head = torch.nn.Linear(512, 5)
        model.load_state_dict(state, strict=True)
        model.eval()
        val_scores = scores(model, xv, four, bands)
        cut = cc.operating_point(val_scores, yv < 18, .99)
        assert cut["metrics"]["recall"] >= .99
        test_scores = scores(model, xt, four, bands)
        metrics = cc.binary_counts(yt < 18, test_scores >= cut["cutoff"])
        def counts(v):
            return tuple(v[k] for k in ("tn", "tp", "fp", "fn"))
        # Check both the checkpoint/readout mapping and the two annotated baselines.
        assert counts(cc.binary_counts(yt < 18, test_scores >= row["cutoff"])) == counts(row["eval"]["CLAP2016"]), name
        if name in ("idade", "idade+4p"):
            ref = refs["age_only" if name == "idade" else "age_plus_four"]
            assert counts(metrics) == counts(ref["metrics"]["clap_val"]["clap_test"])
        results[name] = {"cutoff": cut["cutoff"], "validation": cut["metrics"], "test": metrics,
                         "sha256": digest, "run_id": row.get("run_id")}
        print(name, metrics["f2"], metrics["recall"], metrics["fp"], metrics["fn"], flush=True)
    assert len(results) == 16
    path = cc.REPORTS / "clap-factorial-2026.json"
    path.write_text(json.dumps({"seed": 2026, "target_age": 18, "target_recall": .99,
                               "calibration": "clap_val", "evaluation": "clap_test",
                               "n_calibration": 1500, "n_evaluation": 1978, "runs": results},
                              indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
