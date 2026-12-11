"""Read-only projections for the operations and experiment views."""

import csv
import json
import os
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from urllib.request import ProxyHandler, build_opener

THRESHOLDS = (12, 13, 15, 16, 18, 21)
FAMILIES = {"dummy": "Mediana", "knn": "KNN", "random_forest": "Random Forest", "mlp": "MLP R0"}
RESEARCH_BASES = {
    "utk_extra_validation": "UTKFace extra",
    "clap_test": "CLAP2016",
    "fgnet_test": "FG-NET",
}
REPO = Path(__file__).resolve().parents[2]
STATS = """
    SELECT count(*) AS received,
           count(*) FILTER (WHERE status = 'completed') AS completed,
           count(*) FILTER (WHERE status = 'failed') AS failed,
           count(*) FILTER (WHERE status = 'pending') AS pending,
           count(*) FILTER (WHERE status = 'processing') AS processing,
           max(received_at) AS last_received_at
    FROM ingest_events
"""
RESULT_STATS = """
    SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms,
           max(processed_at) AS last_processed_at
    FROM inference_results
"""


def operations():
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(
        connect_timeout=2,
        row_factory=dict_row,
        options="-c statement_timeout=2000 -c default_transaction_read_only=on",
    ) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        events = db.execute(
            "SELECT to_regclass('ingest_events') AS inbox, "
            "to_regclass('inference_results') AS results"
        ).fetchone()
        if not events["inbox"]:
            return None
        stats = db.execute(STATS).fetchone()
        results = {"p95_ms": None, "last_processed_at": None}
        columns = ""
        join = ""
        if events["results"]:
            results = db.execute(RESULT_STATS).fetchone()
            columns = """, r.model_version, r.age_estimate_years, r.duration_ms,
                            r.decisions, r.processed_at"""
            join = "LEFT JOIN inference_results r USING (event_id)"
        latest = db.execute(
            f"""SELECT e.event_id, e.status, e.received_at, e.reference_age {columns}
                FROM ingest_events e {join}
                ORDER BY e.received_at DESC, e.event_id DESC LIMIT 25"""
        ).fetchall()
    return {**stats, **results, "events": latest, "refreshed_at": datetime.now(UTC)}


def api_health():
    base = os.environ.get("AGELENS_INFERENCE_URL", "http://127.0.0.1:18080")
    try:
        opener = build_opener(ProxyHandler({}))
        with closing(opener) as client, client.open(f"{base.rstrip('/')}/health", timeout=2) as res:
            body = json.load(res)
    except (OSError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("status") != "ready":
        return None
    version = body.get("model_version")
    return version if isinstance(version, str) and version else None


def final_research(root=None):
    root = Path(root or os.environ.get("AGELENS_REPORTS_DIR", REPO / "reports"))

    def read(name):
        return json.loads((root / "paper-replication" / f"{name}.json").read_text(encoding="utf-8"))

    source_metrics = read("cutoff-sources")["summary"]
    combined = read("combined-cutoffs")
    matrix = read("matriz-final")["configurations"]
    bands = read("five-bands")["summary"]
    apparent = read("five-bands-objectives")["summary"]
    arms = read("common-control")["summary"]
    age_only = read("age-only-fixed")
    extensions = read("three-extensions")["runs"]

    def reproduction_metrics(variant, dataset, policy):
        return {
            key: matrix[variant][f"{policy}.{dataset}.lt18.{key}"]["mean"]
            for key in ("f2", "recall")
        }

    def extension_f2(variant, dataset):
        return mean(
            row[variant]["fixed_before_test"][dataset]["thresholds"][age]["f2"]
            for row in extensions
            for age in ("13", "16")
        )

    rows = []
    for dataset, label in RESEARCH_BASES.items():
        split = "utk_extra" if dataset == "utk_extra_validation" else dataset
        cutoffs = {}
        for origin in ("utk_cal", "clap_val", "midpoint"):
            measures = source_metrics[origin][split].copy()
            matches = [x for x in combined if x["cut_source"] == origin and x["dataset"] == split]
            if matches:
                if sorted(x["seed"] for x in matches) != [17, 42, 2026]:
                    raise ValueError("Sementes incompletas no comparativo de cortes")
                measures["combined"] = {k: mean(x["models"]["combined"][k] for x in matches)
                                        for k in ("f2", "recall")}
            cutoffs[origin] = measures
        fixed = apparent[dataset]["fixed_recall_cutoff"]
        rows.append({
            "name": label,
            "cutoffs": cutoffs,
            "own_cut": {"utk_extra": "utk_cal", "clap_test": "clap_val"}.get(split),
            "fixed_arms": {"Só idade": mean(r["eval"][label]["f2"] for r in age_only),
                           **{name: values[label]["18"]["f2"]["mean"] for name, values in arms.items()}},
            "bands_f2": bands[dataset]["fixed"]["f2"],
            "false_positives": {
                name: fixed[name]["fp"]["mean"] for name in ("reference", "apparent_age")
            },
            "recall": {
                name: fixed[name]["recall"]["mean"] for name in ("reference", "apparent_age")
            },
            "extra_heads": None if dataset == "utk_extra_validation" else {
                name: extension_f2(name, dataset) for name in ("paper_F", "plus_13_16")
            },
            **{
                key: None if dataset == "utk_extra_validation" else {
                    "age": reproduction_metrics("t6_age_only_balanced", dataset, policy),
                    "multi": reproduction_metrics("t6_age_plus_four_balanced", dataset, policy),
                }
                for key, policy in (
                    ("reproduction", "fixed_before_test"),
                    ("reproduction_clap", "paper_style"),
                )
            },
        })
    return rows


def experiments(root=None):
    root = Path(root or os.environ.get("AGELENS_REPORTS_DIR", REPO / "reports"))
    baseline = json.loads((root / "task07/summary.json").read_text(encoding="utf-8"))
    contribution = json.loads((root / "task09/outcome.json").read_text(encoding="utf-8"))
    metrics = contribution["metrics"]
    with (root / "task09/paired_summary.csv").open(encoding="utf-8", newline="") as report:
        paired = {row["metric"]: row for row in csv.DictReader(report)}
    primary = metrics["val_select_primary_mean_f2_13_16"]
    return {
        "baselines": [
            {
                "name": FAMILIES[row["family"]],
                "mae": row["val_select_mae_years_mean"],
                "mae_std": row["val_select_mae_years_std"],
                "mae_10_21": row["val_select_age10_21_mae_years_mean"],
            }
            for row in baseline["models"]
        ],
        "thresholds": [
            {
                "threshold": threshold,
                "f2": metrics[f"val_select_provisional_recall_lt{threshold}_f2"],
                "r4_recall": float(
                    paired[f"val_select_provisional_recall_lt{threshold}_recall"]["r4_mean"]
                ),
                "r6_recall": float(
                    paired[f"val_select_provisional_recall_lt{threshold}_recall"]["r6_mean"]
                ),
            }
            for threshold in THRESHOLDS
        ],
        "primary": primary,
        "mae": metrics["val_select_mae_years"],
        "mae_10_21": metrics["val_select_age10_21_mae_years"],
    }
