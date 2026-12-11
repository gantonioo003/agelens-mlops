import json
from pathlib import Path


def test_deployed_combined_policies_match_paired_experiment():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/deployment-combined.json").read_bytes())
    rows = json.loads((root / "reports/paper-replication/combined-cutoffs.json").read_bytes())
    pair = [r for r in rows if r["dataset"] == "utk_extra" and r["seed"] == cfg["seed"]]
    assert len(pair) == 2
    assert {r["cut_source"]: r["combined_cut"] for r in pair} == cfg["cutoffs"]
    assert all(r["run_id"] == cfg["run_id"] and r["sha256"] == cfg["checkpoint_sha256"] for r in pair)
