"""Local Dash monitor for the AgeLens research pipeline."""

import logging
import os
from datetime import UTC
from pathlib import Path

from dash import Dash, Input, Output, dcc, html
from psycopg import Error

from services.dashboard.data import THRESHOLDS, api_health, experiments, final_research, operations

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
            html.Td(f"{number(age)} anos" if age is not None else "—", id=f"age-{event_id}"),
            html.Td(datetime_text(event["received_at"])),
            html.Td(
                html.Details(
                    [
                        html.Summary("Ver detalhes"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Code(event_id, id=f"uuid-{event_id}"),
                                        dcc.Clipboard(target_id=f"uuid-{event_id}", title="Copiar código do evento"),
                                    ],
                                    className="event-code",
                                ),
                                html.Div(["Modelo: ", html.Code(event.get("model_version") or "—", className="version")]),
                                html.Div(f"Recebido: {datetime_text(event['received_at'])}", className="mobile-received"),
                                html.Div(f"Inferência: {number(latency)} ms" if latency is not None else "Inferência: —"),
                                age_flags(event.get("decisions")),
                            ],
                            className="event-details",
                        ),
                    ],
                )
            ),
        ],
        id=f"event-{event_id}",
        **{"data-status": event["status"]},
    )


def latest_prediction(events):
    latest = max(
        (e for e in events if e.get("processed_at") and e.get("age_estimate_years") is not None),
        key=lambda event: event["processed_at"],
        default=None,
    )
    if latest is None:
        return html.Section(
            [html.H3("Previsão em destaque"), html.P("Nenhuma previsão concluída nos eventos recentes.")],
            className="spotlight",
        )
    event_id = str(latest["event_id"])
    under = (latest.get("decisions") or {}).get("18", {}).get("estimated_under_age")
    return html.Section(
        [
            html.Div([
                html.H3("Previsão em destaque"),
                html.Strong(f"{number(latest['age_estimate_years'])} anos", className="prediction-value"),
                html.P("Estimativa de idade", className="muted"),
            ]),
            html.Div([
                html.Span("Sinal no limiar de 18", className="muted"),
                html.Strong(
                    ("Sinalizado como menor" if under else "Não sinalizado como menor")
                    if under is not None else "—",
                ),
                html.Small("O corte de menoridade é calibrado separadamente do palpite de idade.", className="muted"),
                html.Div([
                    html.Code(event_id, id="featured-event-id"),
                    dcc.Clipboard(target_id="featured-event-id", title="Copiar código do evento"),
                ], className="event-code"),
                html.Small(datetime_text(latest["processed_at"]), className="muted"),
            ], className="prediction-context"),
        ],
        className="spotlight",
    )


def operational_view(snapshot, version, *, database_error=False):
    header = html.Div(
        [
            html.Div(
                [html.H2("Operação"), html.P("Acompanhe as previsões do simulador.")]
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
            metric("Em andamento", snapshot["pending"] + snapshot["processing"],
                   hint=f"{snapshot['pending']} na fila · {snapshot['processing']} processando"),
            metric("Falhas", snapshot["failed"], item_id="failed-count"),
            metric(
                "Tempo de inferência",
                f"{number(snapshot['p95_ms'])} ms" if snapshot["p95_ms"] is not None else "—",
                hint="P95, sem o tempo de fila",
            ),
        ],
        className="metrics",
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
        latest_prediction(events),
    ]


def filtered_events(snapshot, query, state):
    if snapshot is None:
        return html.P("Lista de eventos indisponível.", className="empty", role="status")
    events = snapshot["events"]
    terms = (query or "").strip().lower()
    visible = [
        event for event in events
        if terms in str(event["event_id"]).lower() and (state == "all" or state == event["status"])
    ]
    if not visible:
        message = "Nenhum evento corresponde aos filtros." if events else "Nenhum evento recebido."
        return html.P(message, className="empty", role="status")
    return [
        html.P(f"{len(visible)} de {len(events)} eventos recentes", className="muted event-count"),
        table(
            ("Evento", "Estado", "Idade estimada", "Recebido", "Detalhes"),
            [event_row(event) for event in visible],
            "Últimos eventos recebidos",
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


def change(before, after, formatter):
    return f"{formatter(before)} → {formatter(after)}"


def score(value):
    return number(value, 3)


def reproduction_view(rows, policy):
    def pair(metrics):
        return f"{number(metrics['f2'], 4)} / {number(100 * metrics['recall'], 2)}%" if metrics else "—"

    entries = []
    for row in rows:
        origin = row["own_cut"] if policy == "own" else policy
        if origin is None:
            continue
        measures = row["cutoffs"][origin]
        entries.append(cells([row["name"], {"utk_cal": "UTKFace", "clap_val": "CLAP2016",
                                             "midpoint": "Médio"}[origin],
                              pair(measures.get("age_only")), pair(measures.get("age_plus_four")),
                              pair(measures.get("combined"))]))
    notes = {
        "own": "UTKFace extra: quatro perguntas e combinado encontraram 327 dos 328 menores em cada semente.",
        "utk_cal": "Na CLAP, só idade tem F₂ maior. Quatro perguntas chegam a 100% de recall, com mais adultos sinalizados.",
        "clap_val": "O corte vem da validação CLAP, não do teste. No FG-NET, D melhora o F₂, mas fica abaixo de 99% de recall.",
        "midpoint": "Combinado no UTKFace extra: F₂ de 0,8140, mas recall médio de 98,98%.",
    }
    return [table(("Teste", "Corte", "Só idade", "4 perguntas", "Três ideias"), entries,
                  "F₂ / recall por base de teste"), html.P(notes[policy], className="result-note")]



def research_view(rows):
    return [
        html.Div([
            html.H2("Resultados da pesquisa"),
            html.P("Compare as versões do modelo e veja o efeito da escolha do corte."),
        ], className="section-head"),
        html.Section([
            html.H3("Que diferença faz a origem do corte?"),
            html.P("Menores de 18 · F₂ e recall do mesmo teste · médias das sementes 17, 42 e 2026."),
            html.Fieldset(
                [
                    html.Legend("Onde foi escolhido o corte?"),
                    dcc.RadioItems(
                        id="cutoff-policy", value="own", inline=True, className="cutoff-choices",
                        options=[{"label": "Próprio", "value": "own"}, {"label": "UTKFace", "value": "utk_cal"},
                                 {"label": "CLAP2016", "value": "clap_val"}, {"label": "Médio", "value": "midpoint"}],
                    ),
                ],
                className="cutoff-control",
            ),
            html.Div(reproduction_view(rows, "own"), id="reproduction-results"),
            html.P(
                "Sem corte próprio no FG-NET. Traço: combinação não avaliada nesta análise. Teste reservado do UTKFace não usado.",
                className="caption",
            ),
        ], className="band"),
        html.Section([
            html.H3("O efeito da idade aparente sobre as cinco faixas"),
            html.P("Adultos sinalizados por engano, antes e depois do exercício extra de idade aparente."),
            html.Div([
                metric(
                    row["name"],
                    change(fp["reference"], fp["apparent_age"], lambda value: number(value, 1)),
                    hint=f"Recall: {change(recall['reference'], recall['apparent_age'], percent)}",
                )
                for row in rows
                for fp, recall in [(row["false_positives"], row["recall"])]
            ], className="metrics research-metrics"),
            html.P("Médias de três sementes, com cortes fixados no UTKFace. O controle já usa cinco faixas.", className="caption"),
        ], className="band"),
        html.Section([
            html.H3("Só idade, quatro perguntas e oito combinações de treino"),
            html.P("F₂ para menores de 18, com corte fixado no UTKFace. A última coluna dá o mesmo peso às três bases."),
            table(
                ("Configuração", *(r["name"] for r in rows), "Média"),
                [cells([label, *(number(r["fixed_arms"][key], 4) for r in rows),
                        number(sum(r["fixed_arms"][key] for r in rows) / len(rows), 4)])
                 for key, label in [
                     ("Só idade", "Só idade"), ("D", "Idade + quatro perguntas (D)"),
                     ("faixas", "Cinco faixas"), ("aparente", "Idade aparente"),
                     ("13/16", "Perguntas 13/16"), ("faixas+aparente", "Faixas + aparente"),
                     ("faixas+13/16", "Faixas + 13/16"), ("13/16+aparente", "13/16 + aparente"),
                     ("faixas+13/16+aparente", "As três ideias"),
                 ] if rows],
                "F₂ em três sementes por configuração",
            ),
            html.P("Entre as nove linhas acima, só idade teve o maior F₂ médio, mas recall abaixo de 99% na CLAP2016 e no FG-NET. "
                   "Entre as extensões de D, faixas + aparente teve a melhor média.", className="result-note"),
        ], className="band"),

    ]


def initial_experiment_view(result):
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
                        html.H3("Comparações de validação"),
                        html.P("Validação de seleção. Teste reservado não incluído."),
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


def create_app(
    *, read_operations=operations, read_health=api_health,
    read_experiments=experiments, read_research=final_research,
):
    app = Dash(
        __name__, assets_folder=str(Path(__file__).with_name("assets")),
        title="AgeLens", suppress_callback_exceptions=True,
    )
    app.index_string = app.index_string.replace("<html>", '<html lang="pt-BR">')
    app.layout = html.Div(
        [
            html.Header(
                html.Div(
                    [
                        html.Span("AL", className="brand-mark", **{"aria-hidden": "true"}),
                        html.H1("AgeLens"),
                        html.Span("Monitor local", className="masthead-label"),
                    ],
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
                    html.Div(
                        [
                            html.Div(id="operations-overview", children=html.P("Consultando eventos…")),
                            html.Section([
                                html.H3("Eventos recentes"),
                                html.Div([
                                    html.Div([
                                        html.Label("Código do evento", htmlFor="event-query"),
                                        dcc.Input(id="event-query", type="search", placeholder="Buscar pelo código", debounce=0.25),
                                    ]),
                                    html.Fieldset([
                                        html.Legend("Estado"),
                                        dcc.RadioItems(
                                            id="event-state", value="all", inline=True, className="cutoff-choices",
                                            options=[
                                                {"label": label, "value": value}
                                                for value, label in [("all", "Todos"), *STATES.items()]
                                            ],
                                        ),
                                    ], className="cutoff-control"),
                                ], className="event-toolbar"),
                                html.Div(id="events-panel"),
                                html.P(
                                    "Estimativas experimentais. Nenhuma imagem ou idade real é exibida.",
                                    className="caption",
                                ),
                            ], className="band"),
                        ],
                        id="operations-panel",
                    ),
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

    @app.callback(
        Output("operations-overview", "children"), Output("events-panel", "children"),
        Input("poll", "n_intervals"), Input("event-query", "value"), Input("event-state", "value"),
    )
    def update_operations(_, query, state):
        version = read_health()
        try:
            snapshot = read_operations()
            return operational_view(snapshot, version), filtered_events(snapshot, query, state)
        except Error as exc:
            LOG.warning("Dashboard PostgreSQL unavailable: %s", type(exc).__name__)
            return operational_view(None, version, database_error=True), filtered_events(None, query, state)

    @app.callback(Output("reproduction-results", "children"), Input("cutoff-policy", "value"))
    def update_reproduction(policy):
        try:
            return reproduction_view(read_research(), policy)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOG.warning("Dashboard reproduction results unavailable: %s", type(exc).__name__)
            return html.P("Resultados da reprodução indisponíveis.", className="empty", role="status")

    @app.callback(Output("experiments-panel", "children"), Input("view", "value"))
    def update_experiments(view):
        if view != "experiments":
            return []
        output = []
        try:
            output.extend(research_view(read_research()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOG.warning("Dashboard final research reports unavailable: %s", type(exc).__name__)
            output.append(html.P("Resultados finais indisponíveis.", className="empty", role="status"))
        try:
            output.append(html.Details([
                html.Summary("Ver validação inicial e comparação por modelo"),
                html.Div(initial_experiment_view(read_experiments()), className="archive-content"),
            ], className="archive"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOG.warning("Dashboard experiment reports unavailable: %s", type(exc).__name__)
            output.append(html.P(
                "Relatórios de validação indisponíveis.", className="empty", role="status"
            ))
        return output

    return app


app = create_app()
server = app.server

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("AGELENS_DASHBOARD_PORT", "18505")))
