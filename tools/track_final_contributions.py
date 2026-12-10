"""Register previously evaluated paired comparisons without claiming new training."""
import hashlib
import json
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/paper-replication"
HEADS = ROOT / "runtime/multiage-two-bases/heads"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    exp = mlflow.set_experiment("AgeLens-contribuicoes-finais")
    client = mlflow.MlflowClient()
    sources = {name: REPORTS / f"{name}.json" for name in
               ("five-bands", "five-bands-objectives", "three-extensions", "three-ways-two-bases")}
    rows = {key: json.loads(path.read_bytes())["runs"] for key, path in sources.items()}
    d_hash = {r["seed"]: r["checkpoint_sha256"] for r in rows["three-ways-two-bases"]
              if r["variant"] == "age_plus_four"}
    band_hash = {r["seed"]: r["checkpoint_sha256"] for r in rows["five-bands"]}
    evidence = []
    for source, pair in [
        ("five-bands", [("independent_questions", "age_plus_four"), ("five_bands", "five_bands")]),
        ("five-bands-objectives", [("reference", "five_bands"), ("apparent_age", "five_bands_apparent_age")]),
        ("three-extensions", [("paper_F", "paper_F"), ("plus_13_16", "plus_13_16")]),
    ]:
        for r in rows[source]:
            seed = r["seed"]
            for arm, head in pair:
                path = HEADS / f"{head}-{seed}.pt"
                result = r[arm]
                expected = (d_hash[seed] if head == "age_plus_four" else
                            band_hash[seed] if head == "five_bands" else result["checkpoint_sha256"])
                assert sha(path) == expected
                metrics = {}
                if source == "three-extensions":
                    for ds in ("clap_test", "fgnet_test"):
                        table = result["fixed_before_test"][ds]["thresholds"]
                        for t in ("13", "16", "18"):
                            for k in ("f2", "recall", "fp", "fn"):
                                metrics[f"{ds}.lt{t}.{k}"] = table[t][k]
                        metrics[f"{ds}.mean_f2_13_16"] = (table["13"]["f2"] + table["16"]["f2"]) / 2
                else:
                    val = result.get("recall_target", result)["evaluation"]
                    for ds, table in val.items():
                        for k, value in table["fixed"].items():
                            metrics[f"{ds}.lt18.{k}"] = value
                        metrics[f"{ds}.score_inversion_rows"] = table["score_inversion_rows"]
                name = f"{source}-{arm}-{seed}"
                source_hash = sha(sources[source])
                found = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{name}' AND tags.source_sha256 = '{source_hash}' AND attributes.status = 'FINISHED'")
                if found:
                    rid = found[0].info.run_id
                else:
                    with mlflow.start_run(run_name=name, tags={"record_type": "retrospective_evaluation",
                            "source_sha256": source_hash, "trained_in_this_run": "false"}) as run:
                        rid = run.info.run_id
                        mlflow.log_params({"comparison": source, "arm": arm, "control": pair[0][0], "seed": seed,
                            "checkpoint_sha256": expected, "source_file": sources[source].name,
                            "cutoff_policy": "fixed_UTKFace_calibration", "target_recall": 0.99})
                        mlflow.log_metrics(metrics)
                        mlflow.log_dict(result, "evaluation.json")
                        mlflow.log_artifact(str(path), "model")
                assert client.get_run(rid).data.metrics == metrics
                assert client.list_artifacts(rid, "model")[0].file_size == path.stat().st_size
                evidence.append({"comparison": source, "arm": arm, "seed": seed, "run_id": rid,
                                     "source_sha256": source_hash, "checkpoint_sha256": expected})
    assert len({row["run_id"] for row in evidence}) == 18
    (REPORTS / "mlflow-contribuicoes.json").write_text(json.dumps(
        {"record_type": "retrospective_evaluation", "experiment_id": exp.experiment_id, "runs": evidence},
        indent=2) + "\n", encoding="utf-8")
    print("Verified 18 paired evaluation records.")


if __name__ == "__main__":
    main()
