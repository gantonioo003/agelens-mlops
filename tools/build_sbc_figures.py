"""Build vector figures for the SBC report from already published aggregates."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "task15/figures"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": "AgeLens"})
    plt.close(fig)


def read_csv(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def quiet_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.88", linewidth=0.5)


def eda():
    config = json.loads((ROOT / "configs/protocol-v1.json").read_text(encoding="utf-8"))
    n_train = config["data_audit"]["split_sizes"]["train"]
    support = read_csv("task04/split_minor_support.csv")
    thresholds = [f"<{row[0]}" for row in support[1:]]
    positives = [100 * int(row[1]) / n_train for row in support[1:]]
    demographics = read_csv("task04/train_demographic_counts.csv")[1:]
    codes = [row[0] for row in demographics]
    counts = [sum(map(int, row[1:])) for row in demographics]

    fig, axes = plt.subplots(1, 2, figsize=(5.9, 1.9), layout="constrained")
    axes[0].bar(thresholds, positives, color="0.27", width=0.67)
    axes[0].set(title="Positivos no treino", xlabel="Limiar (anos)", ylim=(0, 25))
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[1].bar(codes, counts, color="0.60", edgecolor="0.32", width=0.67)
    axes[1].set(title="Atributo demográfico anotado", xlabel="Código UTKFace", ylabel="Imagens")
    for ax in axes:
        quiet_axis(ax)
    save(fig, "eda-agregada")


def contribution():
    report = json.loads((REPORTS / "task09/outcome.json").read_text(encoding="utf-8"))
    thresholds = (12, 13, 15, 16, 18, 21)
    fig, ax = plt.subplots(figsize=(5.9, 2.15), layout="constrained")
    ax.axhline(0, color="0.35", linewidth=0.8)
    for index, threshold in enumerate(thresholds):
        metric = report["metrics"][f"val_select_provisional_recall_lt{threshold}_f2"]
        ax.errorbar(
            index,
            100 * metric["delta_mean"],
            yerr=100 * metric["delta_std"],
            fmt="o" if threshold in (13, 16) else "s",
            color="0.12",
            markerfacecolor="0.12" if threshold in (13, 16) else "white",
            capsize=3,
            markersize=5,
            linewidth=1.1,
        )
    ax.set(
        xticks=range(len(thresholds)),
        xticklabels=[f"<{threshold}" for threshold in thresholds],
        xlabel="Limiar de idade (anos)",
        ylabel="F2: R6 menos R4 (p.p.)",
    )
    quiet_axis(ax)
    save(fig, "contribuicao")


def architecture():
    fig, ax = plt.subplots(figsize=(5.9, 2.15))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    x = (0.15, 0.5, 0.85)
    y = (0.83, 0.50, 0.17)
    width, height = 0.24, 0.21
    nodes = {
        (0, 0): ("Simulador", "evento com UUID"),
        (1, 0): ("Mosquitto", "mensagem MQTT"),
        (2, 0): ("Consumidor", "validação e ingestão"),
        (0, 1): ("API FastAPI", "FaRL e MLP R0"),
        (1, 1): ("Airflow", "inferência agendada"),
        (2, 1): ("PostgreSQL", "fila e resultados"),
        (0, 2): ("MLflow", "checkpoint e origem"),
        (2, 2): ("Painel Dash", "atualização automática"),
    }
    for (column, row), (title, detail) in nodes.items():
        cx, cy = x[column], y[row]
        ax.add_patch(
            Rectangle(
                (cx - width / 2, cy - height / 2),
                width,
                height,
                facecolor="0.95",
                edgecolor="0.28",
                linewidth=0.8,
            )
        )
        ax.text(cx, cy + 0.036, title, va="center", ha="center", weight="bold", fontsize=10)
        ax.text(cx, cy - 0.036, detail, va="center", ha="center", fontsize=8)

    def edge(a, b, two_way=False):
        i, j = a
        k, m = b
        dx = width / 2 * ((k > i) - (k < i))
        dy = height / 2 * ((m < j) - (m > j))
        ax.add_patch(
            FancyArrowPatch(
                (x[i] + dx, y[j] + dy),
                (x[k] - dx, y[m] - dy),
                arrowstyle="<|-|>" if two_way else "-|>",
                color="0.25",
                mutation_scale=10,
                linewidth=0.9,
                shrinkA=2.5,
                shrinkB=2.5,
            )
        )

    edge((0, 0), (1, 0))
    edge((1, 0), (2, 0))
    edge((2, 0), (2, 1))
    edge((2, 1), (1, 1), two_way=True)
    edge((1, 1), (0, 1), two_way=True)
    edge((0, 2), (0, 1))
    edge((2, 1), (2, 2))
    save(fig, "arquitetura")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    eda()
    contribution()
    architecture()


if __name__ == "__main__":
    main()
