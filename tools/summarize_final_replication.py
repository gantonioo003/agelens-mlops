"""Verify the tracked matrix and report per-seed variation, excluding superseded runs."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import mlflow

from tools.run_final_replication import configurations


def main():
    root = Path(__file__).resolve().parents[1] / "reports/paper-replication"
    mlflow.set_tracking_uri("http://127.0.0.1:15000")
    client = mlflow.MlflowClient()
    seen = set()
    out = {}
    header = ["# Matriz suplementar: MultiAge em escala reduzida", "",
              "18 configurações × 3 sementes (17, 42 e 2026). O modelo D aparece nas duas tabelas do artigo, mas conta uma vez. Apenas o MLP foi treinado. Nenhuma execução usou o teste reservado UTKFace.", "",
              "Comparação principal: só idade e idade + quatro cabeças, com reamostragem balanceada. Os demais treinos são suplementares. UTKFace e CLAP2016 entraram no treino; FG-NET apenas na avaliação. Os dados, o pré-processamento e os conjuntos de teste não são idênticos aos do artigo.", "",
              "A tabela mostra média ± desvio-padrão entre sementes para menores de 18, com o corte escolhido na CLAP2016 e transferido ao FG-NET. O JSON contém também o corte independente, fixado na calibração UTKFace, e os limiares 12, 15 e 21.", "",
              "| Configuração | F₂ CLAP2016 | Recall CLAP2016 | F₂ FG-NET | Recall FG-NET |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, _, _ in configurations():
        metrics = []
        for seed in (17, 42, 2026):
            record = json.loads((root / "final-matrix" / f"{label}-{seed}.json").read_bytes())
            rid = record["run_id"]
            run = client.get_run(rid)
            assert rid not in seen and run.info.status == "FINISHED"
            seen.add(rid)
            assert record["params"]["config"] == label and record["params"]["seed"] == seed
            assert not record["utk_reserved_test_used"] and record["metrics"] == run.data.metrics
            with TemporaryDirectory() as tmp:
                checkpoint = Path(client.download_artifacts(rid, "model/head.pt", tmp))
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == record["checkpoint_sha256"]
                assert json.loads(Path(client.download_artifacts(rid, "evaluation.json", tmp)).read_bytes()) == record
            client.set_tag(rid, "matrix_disposition", "included")
            metrics.append(record["metrics"])
        values = {k: {"mean": mean(r[k] for r in metrics), "sd": stdev(r[k] for r in metrics)} for k in metrics[0]}
        out[label] = values
        cols = [values[f"paper_style.{ds}.lt18.{m}"] for ds in ("clap_test", "fgnet_test") for m in ("f2", "recall")]
        header.append("| " + label + " | " + " | ".join(f"{c['mean']:.4f} ± {c['sd']:.4f}" for c in cols) + " |")
    assert len(seen) == 54 and len(out) == 18
    excluded = []
    for label in ("t7_ws_rel", "t7_ws_alpha"):
        for f in (root / "final-matrix").glob(label + "-*.json"):
            rid = json.loads(f.read_bytes())["run_id"]
            client.set_tag(rid, "matrix_disposition", "superseded_not_in_analysis")
            excluded.append(rid)
    missing = [{"outputs": v, "sampling": s, "reason": "CACD2000 indisponível"} for v in ("idade", "idade + 18", "idade + quatro") for s in ("natural", "balanceado")]
    header.extend(["", "**Não executadas:** as três opções de saídas da Tabela 6, cada uma com e sem balanceamento, exigindo CACD2000 (seis condições). Sem substituição de dados.", "",
                   "Na Tabela 7, WS reaproveita pesos entre camadas; IND usa camadas independentes. Duas implementações preliminares (WS com faixa relativa e WS com reponderação) foram substituídas após conferência das equações e da arquitetura. Seus runs ficam fora dos resultados.", "",
                   "[Artigo, tabelas 6 e 7](https://arxiv.org/html/2506.10689v2#S5.SS4) · [Médias e desvios das duas políticas de corte](matriz-final.json) · [Resultados por semente e IDs do MLflow](final-matrix/)."])
    (root / "matriz-final.md").write_text("\n".join(header) + "\n", encoding="utf-8")
    (root / "matriz-final.json").write_text(json.dumps({"configurations": out, "seeds": [17,42,2026],
        "unavailable": missing, "superseded_run_ids": excluded}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Verified metrics, model hashes and evaluation artifacts of 54 runs.")


if __name__ == "__main__":
    main()
