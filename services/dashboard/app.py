"""Local Dash monitor for the AgeLens research pipeline."""

import logging
import os
from datetime import UTC
from pathlib import Path

from dash import Dash, Input, Output, dcc, html
from psycopg import Error

from services.dashboard.data import THRESHOLDS, api_health, experiments, operations

LOG = logging.getLogger(__name__)
POLL_MS = 5000
STATES = {
    "pending": "Na fila",
    "processing": "Processando",
    "completed": "Concluído",
    "failed": "Falhou",
}


def number(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    return f"{number(value * 100, 2)}%"


def datetime_text(value):
    return value.astimezone(UTC).strftime("%d/%m %H:%M:%S UTC") if value else "—"


def badge(label, state, **kwargs):
    return html.Span(label, className=f"badge {state}", **kwargs)


def metric(label, value, *, item_id=None, hint=None):
    return html.Div(
        [
            html.Span(label, className="muted"),
            html.Strong(value, **({"id": item_id} if item_id else {})),
            html.Small(hint, className="muted") if hint else None,
        ],
        className="metric",
    )


def age_flags(decisions):
    if not decisions:
        return "—"
    return html.Div(
        [
            html.Span(
                f"<{age}" if decisions[str(age)]["estimated_under_age"] else f"≥{age}",
                title=(
                    f"Limiar {age}: score {number(decisions[str(age)]['score'], 3)}; "
                    f"corte {number(decisions[str(age)]['cutoff'], 3)}"
                ),
            )
            for age in THRESHOLDS
            if str(age) in decisions
        ],
        className="age-flags",
    )


def table(headers, rows, label):
    return html.Div(
        html.Table(
            [
                html.Thead(html.Tr([html.Th(h, scope="col") for h in headers])),
                html.Tbody(rows),
            ],
            **{"aria-label": label},
        ),
        className="table-wrap",
        tabIndex=0,
        **{"aria-label": label},
    )


def event_row(event):
    age = event.get("age_estimate_years")
    latency = event.get("duration_ms")
    event_id = str(event["event_id"])
    return html.Tr(
        [
            html.Td(html.Code(event_id[:8], title=event_id)),
            html.Td(badge(STATES.get(event["status"], event["status"]), event["status"])),
            html.Td(datetime_text(event["received_at"])),
            html.Td(event.get("model_version") or "—", className="version"),
            html.Td(f"{number(age)} anos" if age is not None else "—", id=f"age-{event_id}"),
            html.Td(age_flags(event.get("decisions"))),
            html.Td(f"{number(latency)} ms" if latency is not None else "—"),
        ],
        id=f"event-{event_id}",
        **{"data-status": event["status"]},
    )


def operational_view(snapshot, version, *, database_error=False):
    header = html.Div(
        [
            html.Div(
                [html.H2("Operação"), html.P("Eventos recebidos e resultados da inferência.")]
            ),
            html.Div(
                [
                    badge(
                        "API disponível" if version else "API indisponível",
                        "completed" if version else "failed",
                        id="api-status",
                    ),
                    badge(
                        "PostgreSQL indisponível" if database_error else "PostgreSQL conectado",
                        "failed" if database_error else "completed",
                        id="db-status",
                    ),
                ],
                className="badges",
            ),
        ],
        className="section-head",
    )
    api = html.Div(
        [
            html.Span("Modelo ativo", className="muted"),
            html.Code(version or "—", id="active-version"),
        ],
        className="active-model",
    )
    if snapshot is None:
        message = (
            "Não foi possível consultar o banco. Contagens e previsões estão indisponíveis."
            if database_error
            else "Aguardando a inicialização da ingestão."
        )
        return [header, api, html.P(message, className="empty", role="status")]
    totals = html.Div(
        [
            metric("Recebidos", snapshot["received"], item_id="received-count"),
            metric("Concluídos", snapshot["completed"], item_id="completed-count"),
            metric("Falhas", snapshot["failed"], item_id="failed-count"),
            metric(
                "Latência p95",
                f"{number(snapshot['p95_ms'])} ms" if snapshot["p95_ms"] is not None else "—",
                hint="Tempo da inferência",
            ),
        ],
        className="metrics",
    )
    flow = html.Div(
        [
            html.Div(
                [badge(STATES[state], state), html.Strong(snapshot[state])],
                className="flow-node",
            )
            for state in STATES
        ],
        className="flow",
    )
    events = snapshot["events"]
    return [
        header,
        html.Div(
            [
                api,
                html.Span(
                    f"Atualizado: {datetime_text(snapshot['refreshed_at'])}", id="refresh-time"
                ),
            ],
            className="status-line",
        ),
        totals,
        html.Section([html.H3("Estados do processamento"), flow], className="band"),
        html.Section(
            [
                html.Div(
                    [
                        html.H3("Eventos recentes"),
                        html.Span(
                            f"Última inferência: {datetime_text(snapshot['last_processed_at'])}",
                            className="muted",
                        ),
                    ],
                    className="section-head",
                ),
                table(
                    (
                        "Evento",
                        "Estado",
                        "Recebido",
                        "Modelo",
                        "Idade estimada",
                        "Limiares",
                        "Latência",
                    ),
                    [event_row(event) for event in events],
                    "Últimos eventos recebidos",
                )
                if events
                else html.P("Nenhum evento recebido.", className="empty", role="status"),
                html.P(
                    "Estimativas experimentais, não verificações de idade. "
                    "Nenhuma imagem ou idade real é exibida.",
                    className="caption",
                ),
            ],
            className="band",
        ),
    ]


def baseline_chart(rows):
    maximum = max((row["mae"] for row in rows), default=0) or 1
    return html.Div(
        [
            html.Div(
                [
                    html.Span(row["name"]),
                    html.Div(
                        html.Div(className="bar", style={"width": f"{row['mae'] / maximum:.2%}"}),
                        className="bar-track",
                        **{"aria-hidden": "true"},
                    ),
                    html.Strong(f"{number(row['mae'], 2)} anos"),
                ],
                className="bar-row",
            )
            for row in rows
        ],
        className="bar-chart",
        **{"aria-label": "MAE em anos por modelo"},
    )


def cells(values):
    return html.Tr([html.Td(value) for value in values])


def experiment_view(result):
    rows = result["baselines"]
    primary = result["primary"]
    delta = primary["delta_mean"] * 100
    comparison = (
        "R6 ficou abaixo de R4"
        if delta < 0
        else "R6 ficou acima de R4"
        if delta > 0
        else "R6 e R4 empataram na média"
    )
    return [
        html.Div(
            [
                html.Div(
                    [
                        html.H2("Experimentos"),
                        html.P("Validação de seleção (val_select). Teste reservado não incluído."),
                    ]
                ),
                badge(f"{len(primary['delta_by_seed'])} sementes pareadas", "neutral"),
            ],
            className="section-head",
        ),
        html.Section(
            [
                html.H3("Erro de idade por modelo"),
                baseline_chart(rows),
                table(
                    ("Modelo", "MAE geral (anos)", "Desvio padrão", "MAE 10–21 (anos)"),
                    [
                        cells(
                            [
                                row["name"],
                                number(row["mae"], 2),
                                number(row["mae_std"], 2),
                                number(row["mae_10_21"], 2),
                            ]
                        )
                        for row in rows
                    ],
                    "Comparação dos baselines",
                ),
            ],
            className="band",
        ),
        html.Section(
            [
                html.H3("Contribuição: R4 × R6"),
                html.P(
                    f"{comparison} no F2 médio dos limiares <13 e <16. "
                    "R6 acrescenta cabeças para esses dois limiares."
                ),
                html.Div(
                    [
                        metric(
                            "F2 médio · R4",
                            percent(primary["r4_mean"]),
                            hint=f"DP {number(primary['r4_std'] * 100, 2)} p.p.",
                        ),
                        metric(
                            "F2 médio · R6",
                            percent(primary["r6_mean"]),
                            hint=f"DP {number(primary['r6_std'] * 100, 2)} p.p.",
                        ),
                        metric(
                            "Diferença · R6 − R4",
                            f"{number(delta, 2)} p.p.",
                            hint=f"DP pareado {number(primary['delta_std'] * 100, 2)} p.p.",
                        ),
                    ],
                    className="metrics",
                ),
                table(
                    ("Semente", "Δ F2 (p.p.)"),
                    [
                        cells([seed, number(value * 100, 2)])
                        for seed, value in primary["delta_by_seed"].items()
                    ],
                    "Diferença pareada por semente",
                ),
            ],
            className="band",
        ),
        html.Section(
            [
                html.H3("F2 e recall por limiar"),
                table(
                    ("Limiar", "F2 R4", "F2 R6", "Δ F2 ± DP (p.p.)", "Recall R4", "Recall R6"),
                    [
                        cells(
                            [
                                f"<{row['threshold']}",
                                percent(row["f2"]["r4_mean"]),
                                percent(row["f2"]["r6_mean"]),
                                (
                                    f"{number(row['f2']['delta_mean'] * 100, 2)} ± "
                                    f"{number(row['f2']['delta_std'] * 100, 2)}"
                                ),
                                percent(row["r4_recall"]),
                                percent(row["r6_recall"]),
                            ]
                        )
                        for row in result["thresholds"]
                    ],
                    "F2 e recall por limiar etário",
                ),
                html.P(
                    "Os cortes provisórios usam alvo de recall 99% no ajuste. "
                    "A tabela mostra o recall observado na validação, não uma garantia.",
                    className="caption",
                ),
                html.H3("MAE do MLP por faixa"),
                table(
                    ("Faixa", "R4 (anos) ± DP", "R6 (anos) ± DP"),
                    [
                        cells(
                            [
                                label,
                                f"{number(m['r4_mean'], 2)} ± {number(m['r4_std'], 2)}",
                                f"{number(m['r6_mean'], 2)} ± {number(m['r6_std'], 2)}",
                            ]
                        )
                        for label, m in [
                            ("Geral", result["mae"]),
                            ("10–21 anos", result["mae_10_21"]),
                        ]
                    ],
                    "MAE do MLP por faixa etária",
                ),
            ],
            className="band",
        ),
    ]


def create_app(*, read_operations=operations, read_health=api_health, read_experiments=experiments):
    app = Dash(__name__, assets_folder=str(Path(__file__).with_name("assets")), title="AgeLens")
    app.index_string = app.index_string.replace("<html>", '<html lang="pt-BR">')
    app.layout = html.Div(
        [
            html.Header(
                html.Div(
                    [html.H1("AgeLens"), html.Span("Pesquisa acadêmica", className="muted")],
                    className="shell masthead",
                ),
                className="masthead-band",
            ),
            html.Main(
                [
                    dcc.Tabs(
                        id="view",
                        value="operations",
                        className="view-tabs",
                        children=[
                            dcc.Tab(
                                label="Operação",
                                value="operations",
                                className="view-tab",
                                selected_className="is-selected",
                            ),
                            dcc.Tab(
                                label="Experimentos",
                                value="experiments",
                                className="view-tab",
                                selected_className="is-selected",
                            ),
                        ],
                    ),
                    dcc.Interval(id="poll", interval=POLL_MS),
                    html.Div(id="operations-panel", children=html.P("Consultando eventos…")),
                    html.Div(id="experiments-panel", hidden=True),
                ],
                className="shell content",
            ),
        ]
    )

    @app.server.get("/health")
    def health():
        return {"status": "ready"}

    @app.callback(
        Output("operations-panel", "hidden"),
        Output("experiments-panel", "hidden"),
        Output("poll", "disabled"),
        Input("view", "value"),
    )
    def switch(view):
        science = view == "experiments"
        return science, not science, science

    @app.callback(Output("operations-panel", "children"), Input("poll", "n_intervals"))
    def update_operations(_):
        version = read_health()
        try:
            return operational_view(read_operations(), version)
        except Error as exc:
            LOG.warning("Dashboard PostgreSQL unavailable: %s", type(exc).__name__)
            return operational_view(None, version, database_error=True)

    @app.callback(Output("experiments-panel", "children"), Input("view", "value"))
    def update_experiments(view):
        if view != "experiments":
            return []
        try:
            return experiment_view(read_experiments())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOG.warning("Dashboard experiment reports unavailable: %s", type(exc).__name__)
            return html.P(
                "Relatórios de validação indisponíveis.", className="empty", role="status"
            )

    return app


app = create_app()
server = app.server

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("AGELENS_DASHBOARD_PORT", "18505")))
