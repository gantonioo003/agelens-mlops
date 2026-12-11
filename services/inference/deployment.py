"""Export or restore only the approved R0 checkpoint, without copying research data."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from agelens.farl import file_sha256
from agelens.tracking import tracking_client
from scripts.prepare_assets import ROOT, download

MODEL_ARTIFACT = "model/age_mlp.pt"
BUNDLE = Path("models/serving/age_mlp.pt")
CONTAINER_URI = "http://mlflow:5000"
DEPLOYMENT_EXPERIMENT = "agelens-deployment-v1"


def checked_checkpoint(path, reference):
    if not path.is_file():
        raise FileNotFoundError(
            "Approved R0 checkpoint unavailable. Follow the private export/restore instructions."
        )
    if file_sha256(path) != reference["checkpoint_sha256"]:
        raise ValueError("The served model checkpoint does not match its frozen hash")
    return path


def original_run(client, reference):
    from mlflow.exceptions import MlflowException

    try:
        run = client.get_run(reference["run_id"])
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    expected = ({"bands": "True", "extra_heads": "True", "apparent_age": "True",
                 "seed": str(reference["seed"])} if reference.get("variant") == "combined"
                else {"variant": "R0"})
    if run.info.status != "FINISHED" or any(run.data.params.get(k) != v for k, v in expected.items()):
        raise ValueError("The approved training run is not available")
    return run.info.run_id


def restore_run(client, root, reference):
    source = reference["run_id"]
    digest = reference["checkpoint_sha256"]
    experiment = client.get_experiment_by_name(DEPLOYMENT_EXPERIMENT)
    if experiment is not None:
        matches = client.search_runs(
            [experiment.experiment_id],
            f"tags.source_run_id = '{source}' AND tags.checkpoint_sha256 = '{digest}' "
            "AND attributes.status = 'FINISHED'",
            max_results=1,
        )
        if matches:
            return matches[0].info.run_id
    name = "head.pt" if reference.get("variant") == "combined" else BUNDLE.name
    checkpoint = checked_checkpoint(root / BUNDLE.with_name(name), reference)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(DEPLOYMENT_EXPERIMENT, tags={"agelens.kind": "deployment"})
    )
    run = client.create_run(
        experiment_id,
        run_name=f"approved-{reference.get('variant', 'R0')}-checkpoint-import",
        tags={"source_run_id": source, "checkpoint_sha256": digest, "trained": "false"},
    )
    run_id = run.info.run_id
    try:
        client.log_artifact(run_id, str(checkpoint), artifact_path="model")
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id


def serving_checkpoint(root, reference, destination):
    uri = os.getenv("AGELENS_CONTAINER_TRACKING_URI")
    if uri is None:
        client = tracking_client(root)
        artifact_run = original_run(client, reference)
        if artifact_run is None:
            raise ValueError("The approved R0 run is not available")
    else:
        if uri != CONTAINER_URI:
            raise ValueError("Container tracking must use the internal Compose MLflow service")
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=uri)
        artifact_run = original_run(client, reference) or restore_run(client, root, reference)
    artifact = "model/head.pt" if reference.get("variant") == "combined" else MODEL_ARTIFACT
    path = Path(client.download_artifacts(artifact_run, artifact, destination))
    return checked_checkpoint(path, reference)


def export_checkpoint(root=ROOT):
    selection = json.loads((root / "configs/deployment-selection-v1.json").read_text("utf-8"))
    reference = selection["deployment"]
    client = tracking_client(root)
    run_id = original_run(client, reference)
    if run_id is None:
        raise ValueError("Export from the original MLflow server with the approved run")
    target = root / BUNDLE
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        artifact = Path(client.download_artifacts(run_id, MODEL_ARTIFACT, temp))
        checked_checkpoint(artifact, reference)
        staged = target.with_suffix(".part")
        shutil.copyfile(artifact, staged)
        staged.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-checkpoint", action="store_true")
    parser.add_argument("--download-backbone", action="store_true")
    parser.add_argument("--accept-research-terms", action="store_true")
    args = parser.parse_args()
    if not (args.download_backbone or args.export_checkpoint):
        parser.error("Select an asset to prepare.")
    if args.download_backbone:
        if not args.accept_research_terms:
            parser.error("Read docs/data-sources.md and accept the research terms first.")
        asset = json.loads((ROOT / "configs/assets.json").read_text("utf-8"))["backbone"]
        print(download(asset)[0].relative_to(ROOT))
    if args.export_checkpoint:
        print(export_checkpoint().relative_to(ROOT))


if __name__ == "__main__":
    main()
