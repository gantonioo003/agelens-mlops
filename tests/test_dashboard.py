"""The dashboard must distinguish empty, unavailable and already persisted data."""

from datetime import UTC, datetime

import pytest

from services.dashboard.data import THRESHOLDS, experiments, final_research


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
    with pytest.raises(FileNotFoundError):
        final_research(tmp_path)


def test_final_research_uses_fixed_utkface_cutoffs():
    utk, clap, fgnet = final_research()
    assert utk["extra_heads"] is None
    assert clap["false_positives"]["reference"] - clap["false_positives"]["apparent_age"] == pytest.approx(67.3333)
    assert clap["reproduction"]["multi"]["f2"] == pytest.approx(0.6687, abs=0.0001)
    assert clap["extra_heads"]["plus_13_16"] < clap["extra_heads"]["paper_F"]
    assert fgnet["extra_heads"]["plus_13_16"] > fgnet["extra_heads"]["paper_F"]


def test_cutoff_comparison_keeps_test_sets_and_seeds_separate():
    utk, clap, fg = final_research()
    assert fg["own_cut"] is None
    assert utk["cutoffs"][utk["own_cut"]]["combined"]["recall"] == pytest.approx(327 / 328)
    assert utk["cutoffs"]["midpoint"]["combined"]["f2"] == pytest.approx(.8140, abs=.0001)
    assert clap["cutoffs"][clap["own_cut"]]["age_plus_four"]["f2"] > clap["cutoffs"][clap["own_cut"]]["age_only"]["f2"]
    assert clap["cutoffs"]["utk_cal"]["age_plus_four"]["f2"] < clap["cutoffs"]["utk_cal"]["age_only"]["f2"]


def callback(read_operations, read_health):
    pytest.importorskip("dash")
    pytest.importorskip("psycopg")
    from services.dashboard.app import create_app

    app = create_app(read_operations=read_operations, read_health=read_health)
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "..operations-overview.children...events-panel.children..",
            "outputs": [
                {"id": "operations-overview", "property": "children"},
                {"id": "events-panel", "property": "children"},
            ],
            "inputs": [
                {"id": "poll", "property": "n_intervals", "value": 0},
                {"id": "event-query", "property": "value", "value": None},
                {"id": "event-state", "property": "value", "value": "all"},
            ],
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


def test_latest_prediction_ignores_pending_events():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    done = {
        "event_id": "completed-id", "received_at": now, "processed_at": now, "status": "completed",
        "age_estimate_years": 19.1,
        "decisions": {"18": {"estimated_under_age": False, "score": -19.1, "cutoff": -18.0}},
    }
    result = callback(
        lambda: {
            "received": 2, "completed": 1, "failed": 0, "pending": 1, "processing": 0,
            "p95_ms": None, "last_processed_at": now, "refreshed_at": now,
            "events": [{"event_id": "pending-id", "received_at": now, "status": "pending"}, done],
        },
        lambda: "agelens-r0-v1",
    )
    assert "19,1 anos" in result
    assert "Não sinalizado como menor" in result
    assert "featured-event-id" in result
