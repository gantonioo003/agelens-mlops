"""Verify live browser updates with a newly published synthetic MQTT event."""

import json
import os
from uuid import uuid4

import httpx
from PIL import Image

from scripts.prepare_assets import ROOT
from tools.verify_ingestion import simulate
from tools.verify_orchestration import lookup

URL = "http://127.0.0.1:18505"
API = "http://127.0.0.1:18080"


def assert_fits(page):
    assert page.locator("main").evaluate(
        "(el) => el.getBoundingClientRect().right <= innerWidth && "
        "document.documentElement.scrollWidth <= innerWidth"
    )


def main(report_dir="task13", *, write_report=True):
    from playwright.sync_api import expect, sync_playwright

    if report_dir not in {"task13", "task16"}:
        raise ValueError("Unsupported dashboard verification directory")
    private = ROOT / "artifacts/private" / (
        "dashboard" if report_dir == "task13" else "task16/dashboard"
    )
    private.mkdir(parents=True, exist_ok=True)
    inbox = ROOT / "runtime/ingest/inbox"
    image = inbox / f"dashboard-{uuid4().hex}.png"
    errors = []
    navigations = []
    channel = os.environ.get("AGELENS_BROWSER_CHANNEL", "msedge")
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=channel)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(URL)
            page.on(
                "framenavigated",
                lambda frame: navigations.append(frame.url) if frame == page.main_frame else None,
            )
            expect(page.locator("#api-status")).to_have_text("API disponível")
            received = int(page.locator("#received-count").inner_text())
            completed = int(page.locator("#completed-count").inner_text())
            with Image.new("RGB", (112, 96), color="#477082") as fixture:
                fixture.save(image)
            event_id = simulate(image.name)["event_id"]
            row = page.locator(f"#event-{event_id}")
            expect(row).to_be_visible(timeout=30000)
            expect(row).to_have_attribute("data-status", "completed", timeout=180000)
            expect(page.locator(f"#age-{event_id}")).to_contain_text("anos")
            expect(page.locator("#featured-event-id")).to_have_text(event_id)
            assert int(page.locator("#received-count").inner_text()) >= received + 1
            assert int(page.locator("#completed-count").inner_text()) >= completed + 1
            durable = lookup(event_id)
            with httpx.Client(base_url=API, timeout=5, trust_env=False) as client:
                result = client.get(f"/v1/results/{event_id}").raise_for_status().json()
            assert durable["age"] == result["age_estimate_years"]
            version = result["model"]["version"]
            assert version == durable["model_version"]
            row.get_by_text("Ver detalhes", exact=True).click()
            expect(row.locator(".version")).to_be_visible()
            expect(row.locator(".version")).to_have_text(version)
            expect(page.locator(f"#age-{event_id}")).to_have_text(
                f"{result['age_estimate_years']:.1f}".replace(".", ",") + " anos"
            )
            assert durable["decisions"] == result["thresholds"]
            expected_flags = [
                f"{'<' if entry['estimated_under_age'] else '≥'}{threshold}"
                for threshold, entry in sorted(
                    result["thresholds"].items(), key=lambda kv: int(kv[0])
                )
            ]
            expect(row.locator(".age-flags span")).to_have_text(expected_flags)
            assert_fits(page)
            page.screenshot(path=private / "operations-desktop.png")
            page.get_by_label("Código do evento").fill(event_id[:8])
            expect(page.get_by_role("table", name="Últimos eventos recebidos").locator("tbody tr")).to_have_count(1)
            page.get_by_text("Na fila", exact=True).click()
            expect(page.get_by_text("Nenhum evento corresponde aos filtros.")).to_be_visible()
            page.get_by_text("Todos", exact=True).click()
            page.get_by_label("Código do evento").clear()
            page.locator(".view-tab").filter(has_text="Experimentos").click()
            expect(page.get_by_role("heading", name="Idade aparente reduziu falsos alarmes")).to_be_visible()
            expect(page.get_by_role("table", name="Comparação das contribuições com cortes fixos")).to_be_visible()
            expect(page.get_by_role("table", name="Reprodução com cortes fixados na CLAP2016")).to_be_visible()
            page.get_by_label("UTKFace", exact=True).check()
            expect(page.get_by_role("table", name="Reprodução com cortes fixados no UTKFace")).to_be_visible()
            page.get_by_label("CLAP2016", exact=True).check()
            page.get_by_text("Ver validação inicial e comparação por modelo", exact=True).click()
            expect(page.get_by_role("heading", name="Contribuição: R4 × R6")).to_be_visible()
            assert page.locator(".bar-chart .bar-row").count() == 4
            assert (
                page.get_by_role("table", name="F2 e recall por limiar etário")
                .locator("tbody tr")
                .count()
                == 6
            )
            assert_fits(page)
            page.screenshot(path=private / "experiments-desktop.png", full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            assert_fits(page)
            page.screenshot(path=private / "experiments-mobile.png", full_page=True)
            page.locator(".view-tab").filter(has_text="Operação").click()
            expect(row).to_be_visible()
            assert_fits(page)
            page.screenshot(path=private / "operations-mobile.png", full_page=True)
            assert not errors, errors
            assert not navigations, navigations
            browser.close()
        evidence = {
            "synthetic_event_id": event_id,
            "automatic_dashboard_refresh": True,
            "manual_dag_trigger": False,
            "database_api_and_dashboard_match": True,
            "model_version": durable["model_version"],
            "received_delta_at_least_one": True,
            "completed_delta_at_least_one": True,
            "desktop_and_mobile_no_page_overflow": True,
            "validation_threshold_rows": 6,
            "reserved_test_used": False,
        }
        if write_report:
            report = ROOT / "reports" / report_dir / "verification.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(evidence, indent=2), flush=True)
    finally:
        image.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
