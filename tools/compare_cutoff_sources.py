"""Compare within-model arithmetic midpoint and single-source operating points."""
import json
from statistics import mean, stdev

import torch

from tools import run_multiage_three_ways as w


def main():
    w.setup_torch("cpu", 4)
    out = w.ROOT / "reports/paper-replication"
    old = json.loads((out / "three-ways-two-bases.json").read_text(encoding="utf-8"))
    protocol, _, _ = w.load_comparison_data(w.ROOT)
    splits = {"utk_cal": w.calibration_split(w.ROOT, protocol),
              "clap_val": w.load_split("clap_val"), "utk_extra": w.load_extra("eval"),
              "clap_test": w.load_split("clap_test"), "fgnet_test": w.load_split("fgnet_test")}
    counts = {k: [len(y), int((y < 18).sum())] for k, (_, y) in splits.items()}
    assert [n for n, _ in counts.values()] == [1499, 1500, 1747, 1978, 1002]
    runs = []
    for rec in old["runs"]:
        v, seed = rec["variant"], rec["seed"]
        if v not in ("age_only", "age_plus_four"):
            continue
        path = w.CACHE / "heads" / f"{v}-{seed}.pt"
        assert w.file_sha256(path) == rec["checkpoint_sha256"]
        model = (w.AgeMLP((512, 512, 512), 102) if v == "age_only" else
                 w.MultiAgeMLP((512, 512, 512), 102, w.COMMON_THRESHOLDS))
        model.trunk = w.SharedTrunk(model.trunk[0])
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        scores = {k: w.scores(model, x)[1][18] for k, (x, _) in splits.items()}
        cuts = {k: float(w.operating_point(scores[k], splits[k][1] < 18, .99)["cutoff"])
                for k in ("utk_cal", "clap_val", "clap_test")}
        cuts["midpoint"] = mean((cuts["utk_cal"], cuts["clap_val"]))
        cuts["midpoint_old"] = mean((cuts["utk_cal"], cuts["clap_test"]))
        result = {name: {ds: w.binary_counts(splits[ds][1] < 18, scores[ds] >= cut)
                         for ds in ("utk_extra", "clap_test", "fgnet_test")} for name, cut in cuts.items()}
        for name, policy in [("utk_cal", "fixed_before_test"), ("clap_test", "paper_style")]:
            expected = rec[policy]["clap_test"]["thresholds"]["18"]
            assert all(expected[k] == result[name]["clap_test"][k] for k in ("tp", "fp", "tn", "fn"))
        runs.append({"variant": v, "seed": seed, "sha256": rec["checkpoint_sha256"],
                     "cutoffs": cuts, "metrics": result})
    assert len({(r["variant"], r["seed"]) for r in runs}) == len(runs) == 6
    summary = {}
    for cut in runs[0]["cutoffs"]:
        summary[cut] = {}
        for ds in ("utk_extra", "clap_test", "fgnet_test"):
            summary[cut][ds] = {}
            for v in ("age_only", "age_plus_four"):
                records = [r for r in runs if r["variant"] == v]
                stats = [r["metrics"][cut][ds] for r in records]
                summary[cut][ds][v] = {
                    "cutoff": mean(r["cutoffs"][cut] for r in records),
                    "f2_sd": stdev(row["f2"] for row in stats),
                    **{k: mean(row[k] for row in stats) for k in stats[0]}}
    (out / "cutoff-sources.json").write_text(json.dumps(
        {"counts_total_minor": counts, "runs": runs, "summary": summary}, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"counts": counts, "summary": summary}))


if __name__ == "__main__":
    main()
