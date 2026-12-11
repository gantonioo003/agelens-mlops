"""Evaluate the saved age-only reference and report the common-control campaign."""

import json
from statistics import mean, stdev

import torch

from tools import run_multiage_three_ways as w


def main():
    w.setup_torch("cpu", 4)
    out = w.ROOT / "reports/paper-replication"
    data = json.loads((out / "common-control.json").read_text(encoding="utf-8"))
    prior = json.loads((out / "three-ways-two-bases.json").read_text(encoding="utf-8"))
    protocol, _, _ = w.load_comparison_data(w.ROOT)
    cal, ages = w.calibration_split(w.ROOT, protocol)
    datasets = {"UTKFace extra": w.load_extra("eval"), "CLAP2016": w.load_split("clap_test"),
                "FG-NET": w.load_split("fgnet_test")}
    rows = []
    for saved in prior["runs"]:
        if saved["variant"] != "age_only":
            continue
        seed = saved["seed"]
        path = w.CACHE / "heads" / f"age_only-{seed}.pt"
        assert w.file_sha256(path) == saved["checkpoint_sha256"]
        model = w.AgeMLP((512, 512, 512), 102)
        model.trunk = w.SharedTrunk(model.trunk[0])
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        cut = w.operating_point(-w.predict_age(model, cal), ages < 18, .99)["cutoff"]
        row = {ds: w.binary_counts(y < 18, -w.predict_age(model, x) >= cut)
               for ds, (x, y) in datasets.items()}
        for ds, key in [("CLAP2016", "clap_test"), ("FG-NET", "fgnet_test")]:
            expected = saved["fixed_before_test"][key]["thresholds"]["18"]["f2"]
            assert abs(row[ds]["f2"] - expected) < 1e-8
        rows.append({"seed": seed, "checkpoint_sha256": saved["checkpoint_sha256"],
                     "cutoff": cut, "eval": row})
    assert sorted(r["seed"] for r in rows) == [17, 42, 2026]
    (out / "age-only-fixed.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for arm in ["Só idade", *data["runs"]]:
        vals = []
        for ds in datasets:
            entries = ([r["eval"][ds] for r in rows] if arm == "Só idade" else
                       [r["eval"][ds]["18"] for r in data["runs"][arm]])
            scores = [r["f2"] for r in entries]
            vals.append(mean(scores))
            print(arm, ds, round(mean(scores), 5), round(stdev(scores), 5),
                  round(mean(r["recall"] for r in entries), 5))
        print("macro", round(mean(vals), 5))


if __name__ == "__main__":
    main()
