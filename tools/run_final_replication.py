"""Reduced Tables 6/7. Six CACD2000 conditions cannot be run on these data."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import torch

from tools import run_multiage_three_ways as base


def configurations():
    for variant in ("age_only", "age_plus_four", "age_plus_18"):
        for balanced in (True, False):
            yield f"t6_{variant}_{'balanced' if balanced else 'natural'}", variant, {"balanced": balanced}
    for label, width, gap, gamma, alpha in [
        ("ws_alpha_eq5", None, 0, 0, True), ("ws_focal", None, 0, 2, False),
        ("ws_gap1", None, 1, 0, False), ("ws_gap2", None, 2, 0, False),
        ("ws_gap3", None, 3, 0, False), ("ws_shared_rel", None, "rel", 0, False),
        ("ind512", 512, 0, 0, False), ("ind256", 256, 0, 0, False),
        ("ind256_gap3", 256, 3, 0, False), ("ind256_gap3_focal", 256, 3, 2, False),
        ("ind256_rel", 256, "rel", 0, False), ("ind128", 128, 0, 0, False),
    ]:
        yield "t7_" + label, "age_plus_four", {
            "configuration": (base.COMMON_THRESHOLDS, False),
            "width": width, "gap": gap, "gamma": gamma, "reweight": alpha,
        }


def main(only=None):
    base.setup_torch("cuda", 4)
    protocol, train, val = base.load_comparison_data(base.ROOT)
    train = base.joined((train.features, train.age), base.load_extra("train"), base.load_split("clap_train"))
    val = base.joined((val.features, val.age), base.load_split("clap_val"))
    splits = {"utk_calibration": base.calibration_split(base.ROOT, protocol),
              **{k: base.load_split(k) for k in ("clap_test", "fgnet_test")}}
    assert (len(train[1]), len(val[1])) == (19402, 3000)
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    exp = mlflow.set_experiment("AgeLens-MultiAge-reproducao-reduzida")
    client = mlflow.MlflowClient()
    out = base.ROOT / "reports/paper-replication/final-matrix"
    out.mkdir(exist_ok=True)
    for label, variant, options in configurations():
        if only and label != only:
            continue
        for seed in protocol["training"]["seeds"]:
            name = f"{label}-{seed}"
            dest = out / (name + ".json")
            if dest.exists():
                old = json.loads(dest.read_text())
                if client.get_run(old["run_id"]).info.status == "FINISHED":
                    continue
            matches = client.search_runs([exp.experiment_id],
                f"tags.mlflow.runName = '{name}' AND attributes.status = 'FINISHED'")
            if matches:
                with TemporaryDirectory() as tmp:
                    path = client.download_artifacts(matches[0].info.run_id, "evaluation.json", tmp)
                    saved = json.loads(Path(path).read_text(encoding="utf-8"))
                assert saved["metrics"] == matches[0].data.metrics and saved["params"]["config"] == label
                dest.write_text(json.dumps(saved, indent=2)+"\n", encoding="utf-8")
                continue
            print("Training", name, flush=True)
            with mlflow.start_run(experiment_id=exp.experiment_id, run_name=name) as run:
                params = {"variant": variant, "seed": seed, "config": label, "frozen_encoder": "FaRL-ep16",
                              "train_n": len(train[1]), "selection_n": len(val[1]), "balanced": options.get("balanced", True),
                              "width": options.get("width") or 512, "gap": options.get("gap", 0),
                              "gamma": options.get("gamma", 0), "alpha": options.get("reweight", False),
                              "epochs": base.EPOCHS, "lr": base.LR, "batch": base.BATCH, "recall_target": base.TARGET}
                mlflow.log_params(params)
                model, epoch, mae = base.fit(variant, seed, train, val, protocol["training"], **options)
                result = base.evaluate(model, splits)
                metrics = {"selected_epoch": epoch, "selection_mae": mae}
                for mode, report in result.items():
                    for ds in ("clap_test", "fgnet_test"):
                        for threshold, measures in report[ds]["thresholds"].items():
                            for key in ("f2", "recall", "fp", "fn"):
                                metrics[f"{mode}.{ds}.lt{threshold}.{key}"] = measures[key]
                mlflow.log_metrics(metrics)
                with TemporaryDirectory() as tmp:
                    ckpt = Path(tmp) / "head.pt"
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt)
                    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                    mlflow.log_artifact(str(ckpt), "model")
                record = {"run_id": run.info.run_id, "params": params, "checkpoint_sha256": digest,
                              "utk_reserved_test_used": False, "metrics": metrics, "evaluation": result}
                mlflow.log_dict(record, "evaluation.json")
            if client.get_run(record["run_id"]).data.metrics != metrics:
                raise ValueError("MLflow metrics differ from the evaluation")
            dest.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print("Completed requested configurations", flush=True)


if __name__ == "__main__":
    main()
