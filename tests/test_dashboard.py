"""The dashboard must distinguish empty, unavailable and already persisted data."""

from datetime import UTC, datetime

import pytest

from services.dashboard.data import THRESHOLDS, experiments


def test_scientific_summary_reads_versioned_validation_reports():
    summary = experiments()
    assert [row["name"] for row in summary["baselines"]] == [
        "Mediana",
        "KNN",
        "Random Forest",
        "MLP R0",
    ]
    assert [row["threshold"] for row in summary["thresholds"]] == list(THRESHOLDS)
    assert len(summary["primary"]["delta_by_seed"]) == 3
    assert sum(summary["primary"]["delta_by_seed"].values()) / 3 == pytest.approx(
        summary["primary"]["delta_mean"]
    )


def test_missing_report_is_not_replaced_by_synthetic_metrics(tmp_path):
    with pytest.raises(FileNotFoundError):
        experiments(tmp_path)


def callback(read_operations, read_health):
    pytest.importorskip("dash")
    pytest.importorskip("psycopg")
    from services.dashboard.app import create_app

    app = create_app(read_operations=read_operations, read_health=read_health)
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "operations-panel.children",
            "outputs": {"id": "operations-panel", "property": "children"},
            "inputs": [{"id": "poll", "property": "n_intervals", "value": 0}],
            "changedPropIds": ["poll.n_intervals"],
        },
    )
    assert response.status_code == 200
    return str(response.get_json())


def test_empty_database_and_api_outage():
    result = callback(
        lambda: {
            "received": 0,
            "completed": 0,
            "failed": 0,
            "pending": 0,
            "processing": 0,
            "p95_ms": None,
            "last_processed_at": None,
            "events": [],
            "refreshed_at": datetime(2026, 1, 1, tzinfo=UTC),
        },
        lambda: None,
    )
    assert "Nenhum evento recebido" in result
    assert "API indisponível" in result
    assert "received-count" in result


def test_db_outage_does_not_display_zero_as_a_measurement():
    psycopg = pytest.importorskip("psycopg")

    def unavailable():
        raise psycopg.OperationalError("private connection details")

    result = callback(unavailable, lambda: "agelens-r0-v1")
    assert "PostgreSQL indisponível" in result
    assert "API disponível" in result
    assert "received-count" not in result
    assert "private connection details" not in result
