"""Verify an isolated Compose installation, API outage and restart with synthetic data."""

import json
import os
import subprocess
from uuid import uuid4

import httpx
from PIL import Image

from scripts.prepare_assets import ROOT
from services.inference.deployment import CONTAINER_URI, DEPLOYMENT_EXPERIMENT
from tools.verify_dashboard import assert_fits
from tools.verify_ingestion import compose, send, simulate, sql
from tools.verify_orchestration import await_value, lookup

PORTS = {"MQTT": 28883, "MLFLOW": 25000, "API": 28080, "AIRFLOW": 28090, "DASHBOARD": 28505}
URL = f"http://127.0.0.1:{PORTS['DASHBOARD']}"
API = f"http://127.0.0.1:{PORTS['API']}"


def up(*args):
    subprocess.run(
        ["docker", "compose", "up", "-d", "--wait", "--wait-timeout", "180", *args],
        cwd=ROOT,
        check=True,
        timeout=420,
    )


def verify_config():
    config = json.loads(compose("config", "--format", "json"))
    services = config["services"]
    assert services["api"]["environment"]["AGELENS_CONTAINER_TRACKING_URI"] == CONTAINER_URI
    for name in ("airflow", "dashboard"):
        assert services[name]["environment"]["AGELENS_INFERENCE_URL"] == "http://api:8080"
    assert services["airflow"]["environment"]["AGELENS_ENABLE_TRAIN_PREP"] == "0"
    for service in services.values():
        for mount in service.get("volumes", []):
            assert "/data/" not in mount["source"].replace("\\", "/")
            assert mount["target"] != "/agelens/cache"
        for port in service.get("ports", []):
            assert port.get("host_ip") == "127.0.0.1"


def imported_run():
    from mlflow import MlflowClient

    mlflow = MlflowClient(tracking_uri=f"http://127.0.0.1:{PORTS['MLFLOW']}")
    experiment = mlflow.get_experiment_by_name(DEPLOYMENT_EXPERIMENT)
    runs = mlflow.search_runs([experiment.experiment_id], max_results=2)
    (run,) = runs
    assert run.info.status == "FINISHED" and run.data.tags["trained"] == "false"
    return run


def main():
    from playwright.sync_api import expect, sync_playwright

    project = f"agelens-test14-{uuid4().hex[:8]}"
    os.environ["COMPOSE_PROJECT_NAME"] = project
    os.environ.pop("COMPOSE_PROFILES", None)
    os.environ.pop("COMPOSE_FILE", None)
    for name, port in PORTS.items():
        os.environ[f"AGELENS_{name}_PORT"] = str(port)
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    inbox = ROOT / "runtime/ingest/inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    fixture = inbox / f"{project}.png"
    assert not compose("ps", "-aq")
    assert not subprocess.check_output(
        ["docker", "volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}"],
        text=True,
        timeout=20,
    ).strip()
    verify_config()
    evidence = None
    try:
        with Image.new("RGB", (112, 96), color="#41637a") as png:
            png.save(fixture)
        print("Starting isolated Compose project with new volumes", flush=True)
        up("--build")
        first_api = compose("ps", "-q", "api")
        first_db = compose("ps", "-q", "database")
        restored = imported_run()
        with httpx.Client(base_url=API, timeout=5, trust_env=False) as api, sync_playwright() as p:
            browser = p.chromium.launch(channel=os.getenv("AGELENS_BROWSER_CHANNEL", "msedge"))
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.goto(URL)
            expect(page.locator("#api-status")).to_have_text("API disponível")
            expect(page.locator("#received-count")).to_have_text("0")
            expect(page.get_by_text("Nenhum evento recebido.")).to_be_visible()
            metadata = api.get("/v1/model").raise_for_status().json()
            assert restored.data.tags["source_run_id"] == metadata["mlflow_run_id"]
            assert restored.data.tags["checkpoint_sha256"] == metadata["checkpoint_sha256"]
            compose("stop", "api")
            expect(page.locator("#api-status")).to_have_text("API indisponível", timeout=20000)
            payload = simulate(fixture.name)
            event_id = payload["event_id"]
            row = page.locator(f"#event-{event_id}")
            expect(row).to_be_visible(timeout=30000)
            expect(row).not_to_have_attribute("data-status", "completed")
            expect(page.locator(f"#age-{event_id}")).to_have_text("—")
            print("Event persisted during API outage; restoring API", flush=True)
            up("--no-build", "api")
            expect(page.locator("#api-status")).to_have_text("API disponível")
            expect(row).to_have_attribute("data-status", "completed", timeout=180000)
            expect(page.locator("#received-count")).to_have_text("1")
            expect(page.locator("#completed-count")).to_have_text("1")
            saved = lookup(event_id)
            http_result = api.get(f"/v1/results/{event_id}").raise_for_status().json()
            assert http_result["age_estimate_years"] == saved["age"]
            assert http_result["thresholds"] == saved["decisions"]
            expect(row.locator(".version")).to_have_text(metadata["version"])
            expect(page.locator(f"#age-{event_id}")).to_have_text(
                f"{saved['age']:.1f}".replace(".", ",") + " anos"
            )
            expect(row.locator(".age-flags span")).to_have_count(6)
            assert_fits(page)
            print("Scheduled result reached the open dashboard; recreating containers", flush=True)
            compose("down", "--timeout", "20")
            up("--no-build")
            assert compose("ps", "-q", "api") != first_api
            assert compose("ps", "-q", "database") != first_db
            assert imported_run().info.run_id == restored.info.run_id
            assert api.get(f"/v1/results/{event_id}").raise_for_status().json() == http_result
            assert lookup(event_id) == saved
            page.reload()
            expect(row).to_have_attribute("data-status", "completed")
            send(json.dumps(payload))
            await_value(
                lambda: (
                    f'"state": "duplicate", "detail": "{event_id}"'
                    in compose("logs", "--tail", "40", "ingestion")
                ),
                35,
            )
            assert sql("SELECT count(*) FROM ingest_events;") == "1"
            assert sql("SELECT count(*) FROM inference_results;") == "1"
            assert lookup(event_id) == saved
            expect(page.locator("#received-count")).to_have_text("1")
            evidence = {
                "fresh_project_and_volumes": True,
                "containers": [
                    "broker",
                    "database",
                    "mlflow",
                    "ingestion",
                    "api",
                    "airflow",
                    "dashboard",
                    "simulator_on_demand",
                ],
                "container_to_container_mlflow_and_api": True,
                "verified_checkpoint_import_reused": True,
                "mlflow_original_run_id": metadata["mlflow_run_id"],
                "synthetic_event_id": event_id,
                "model_version": metadata["version"],
                "api_outage_shown_and_event_recovered": True,
                "dashboard_refreshed_before_page_reload": True,
                "postgresql_api_mlflow_persisted_after_recreation": True,
                "duplicate_mqtt_event_did_not_create_another_result": True,
                "manual_dag_trigger": False,
                "trained": False,
                "reserved_test_used": False,
            }
            browser.close()
    except Exception:
        print(compose("ps", "-a"), flush=True)
        print(compose("logs", "--tail", "35", "api"), flush=True)
        raise
    finally:
        fixture.unlink(missing_ok=True)
        # This random project owns only the volumes created by this standalone test.
        compose("down", "--timeout", "20", "--volumes")
    report = ROOT / "reports/task14/verification.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
