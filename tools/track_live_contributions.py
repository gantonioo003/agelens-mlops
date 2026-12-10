"""Repeat the final paired comparisons with a new MLflow run open before each fit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import torch

from tools import run_multiage_bands as bands
from tools import run_multiage_extensions as extensions
from tools import run_multiage_objectives as objectives
from tools import run_multiage_three_ways as ways
from tools.compare_multiage_paper import BATCH, EPOCHS, LR
from tools.track_final_contributions import REPORTS, ROOT, sha


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    mlflow.set_experiment("AgeLens-contribuicoes-treino")
    client = mlflow.MlflowClient()
    bands.setup_torch("cuda", 4)
    protocol, base, selection = bands.load_comparison_data(ROOT)
    utk = ways.joined((base.features, base.age), bands.load_extra("train"))
    clap = bands.load_split("clap_train")
    train = ways.joined(utk, clap)
    apparent = objectives.read_apparent(len(utk[1]), clap[1])
    val = ways.joined((selection.features, selection.age), bands.load_split("clap_val"))
    cal = bands.calibration_split(ROOT, protocol)
    splits = {"utk_extra_validation": bands.load_extra("eval"),
              **{k: bands.load_split(k) for k in extensions.DATASETS}}
    assert (len(train[1]), len(val[1]), len(cal[1])) == (19402, 3000, 1499)
    retrospective = json.loads((REPORTS / "mlflow-contribuicoes.json").read_bytes())["runs"]
    config = protocol["training"]
    arms = {"age_plus_four": ("independent_questions",), "five_bands": ("five_bands", "reference"),
            "apparent_age": ("apparent_age",), "paper_F": ("paper_F",), "plus_13_16": ("plus_13_16",)}
    records = []
    for seed in config["seeds"]:
        for name, aliases in arms.items():
            refs = [r for r in retrospective if r["seed"] == seed and r["arm"] in aliases]
            assert len(refs) == len(aliases)
            thresholds = extensions.CONFIGURATIONS.get(name, bands.AGES)
            weight = config["binary_head_weight"] * len(bands.AGES) / len(thresholds)
            with mlflow.start_run(run_name=f"{name}-{seed}", tags={"record_type": "live_training",
                                  "trained_in_this_run": "true"}) as run:
                rid = run.info.run_id
                print(f"Training {name} seed {seed}: {rid}", flush=True)
                mlflow.log_params({"variant": name, "seed": seed, "epochs": EPOCHS, "optimizer": "Adam",
                    "lr": LR, "batch_size": BATCH, "thresholds": list(thresholds), "target_recall": ways.TARGET,
                    "train_n": len(train[1]), "selection_n": len(val[1]), "calibration_n": len(cal[1]),
                    "auxiliary_weight": objectives.WEIGHT if name == "apparent_age" else 0,
                    "cutoff_policy": "fixed_UTKFace_calibration", "reserved_test_used": False})
                mlflow.log_dict({"references": refs, "training_protocol": config}, "protocol.json")

                def on_epoch(epoch, mae):
                    mlflow.log_metric("val_mae", float(mae), step=epoch)

                if name in ("five_bands", "apparent_age"):
                    aux = objectives.Objective("apparent_age", apparent, seed).cuda() if name == "apparent_age" else None
                    model, epoch, mae = bands.fit_bands(seed, train, val, protocol,
                                                       task_objective=aux, on_epoch=on_epoch)
                else:
                    override = (thresholds, True) if name == "plus_13_16" else None
                    model, epoch, mae = ways.fit(name, seed, train, val,
                        {**config, "binary_head_weight": weight}, configuration=override, on_epoch=on_epoch)
                if name in extensions.CONFIGURATIONS:
                    evaluation = extensions.evaluate(model, {"utk_calibration": cal,
                        **{k: splits[k] for k in extensions.DATASETS}})
                    metrics = {}
                    for ds in extensions.DATASETS:
                        t = evaluation["fixed_before_test"][ds]["thresholds"]
                        metrics.update({f"{ds}.lt{i}.{k}": t[i][k] for i in (13, 16, 18)
                                        for k in ("f2", "recall", "fp", "fn")})
                        metrics[f"{ds}.mean_f2_13_16"] = (t[13]["f2"] + t[16]["f2"]) / 2
                else:
                    evaluation = bands.evaluate(model, cal, splits)
                    metrics = {f"{ds}.lt18.{k}": v for ds, row in evaluation["evaluation"].items()
                               for k, v in row["fixed"].items()}
                    for ds, row in evaluation["evaluation"].items():
                        metrics[f"{ds}.score_inversion_rows"] = row["score_inversion_rows"]
                mlflow.log_metrics({**metrics, "best_epoch": epoch, "best_val_mae": mae})
                mlflow.log_dict(evaluation, "evaluation.json")
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "head.pt"
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
                    digest = sha(path)
                    mlflow.log_artifact(str(path), "model")
                delta = 0.0
                for ref in refs:
                    old = client.get_run(ref["run_id"]).data.metrics
                    assert set(old) == set(metrics)
                    delta = max(delta, max(abs(metrics[k] - v) for k, v in old.items()))
                mlflow.log_metric("max_abs_difference_from_retrospective", delta)
            history = client.get_metric_history(rid, "val_mae")
            assert {v.step for v in history} == set(range(1, EPOCHS + 1))
            assert client.get_run(rid).info.status == "FINISHED"
            with TemporaryDirectory() as tmp:
                assert sha(Path(client.download_artifacts(rid, "model/head.pt", tmp))) == digest
            records.append({"seed": seed, "variant": name, "run_id": rid, "epochs": len(history),
                                "checkpoint_sha256": digest, "best_epoch": epoch, "best_val_mae": mae,
                                "retrospective_ids": [r["run_id"] for r in refs], "max_metric_delta": delta})
    assert len(records) == 15 and sum(len(r["retrospective_ids"]) for r in records) == 18
    (REPORTS / "mlflow-contribuicoes-ao-vivo.json").write_text(json.dumps(
        {"record_type": "live_training", "reserved_test_used": False, "runs": records}, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
