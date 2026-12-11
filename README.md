# AgeLens

O AgeLens compara duas maneiras de identificar menores de 18 anos em fotos: estimar a idade ou treinar o modelo para também responder a perguntas de menoridade. A demonstração integra o modelo a um fluxo de dados que vai do simulador ao dashboard.

**Gabriel Antonio de Oliveira Rocha** ([@gantonioo003](https://github.com/gantonioo003)) · Aprendizado de Máquina · CESAR School

[Relatório SBC (PDF)](reports/Relatorio_AgeLens_SBC.pdf) · [Apresentação (PPTX)](reports/Apresentacao_AgeLens_7_a_10_min.pptx) · [Google Sites](https://sites.google.com/cesar.school/agelens/in%C3%ADcio)

## Resultados

Na reprodução do MultiAge, o FaRL ficou congelado: extraímos as representações uma vez e treinamos apenas o MLP. O treino usou UTKFace e APPA-REAL (CLAP2016); o FG-NET entrou apenas na avaliação. Testamos três contribuições, isoladas e combinadas: **cinco faixas etárias** no lugar das quatro perguntas, **idade aparente** como tarefa auxiliar e **perguntas adicionais para 13 e 16 anos**.

| Modelo | UTKFace extra: F₂ / recall | CLAP2016: F₂ / recall |
| --- | ---: | ---: |
| Só idade | 0,7367 / 99,59% | 0,7260 / 99,12% |
| Idade + perguntas de 12, 15, 18 e 21 | 0,7411 / 99,70% | 0,7511 / 99,30% |
| Três contribuições combinadas | **0,7669 / 99,70%** | **0,7856** / 98,86% |

Médias das sementes 17, 42 e 2026. Para cada modelo, o corte foi escolhido na validação da própria base visando 99% de recall e aplicado a outras fotos. **No UTKFace, o combinado reduziu os falsos alarmes sem perder menores; na CLAP, o F₂ subiu, mas o recall caiu abaixo da meta.** O FG-NET não teve corte próprio. O teste reservado original do UTKFace não foi usado.

[Resultados por semente](reports/paper-replication/combined-cutoffs.json) · [Comparação entre cortes e bases](reports/paper-replication/cutoff-sources.md) · [Experimentos e reprodução](docs/reproducao.md)

## Como rodar a demonstração

1. Use Docker Compose v2 com contêineres Linux x86-64. No [preparo inicial](docs/task-14-compose.md#preparo-inicial), crie seu `.env` e obtenha os pesos oficiais do FaRL. O [modelo combinado](models/serving/head.pt) já vem no clone: não precisa baixar as fotos, treinar nem acessar o MLflow original.
2. Na raiz do repositório, construa e inicie os serviços:
   ```sh
   docker compose up -d --build --wait --wait-timeout 180
   ```
3. Abra o [dashboard](http://127.0.0.1:18505/). Em **Operação**, selecione uma imagem autorizada ou sintética, escolha o corte e clique em **Analisar**. Em **Eventos recentes**, aguarde **Concluído** e abra **Ver detalhes**. Para parar sem apagar os dados, use `docker compose stop`.

**Fluxo da demo:** envio pelo painel ou simulador → MQTT → PostgreSQL → Airflow → API de inferência → dashboard. O MLflow rastreia os experimentos e fornece o checkpoint verificado à API. [Roteiro da apresentação e da demo](docs/task-16-entrega.md).

## Onde conferir

| Etapa | Material |
| --- | --- |
| Dados e validação | [EDA executada](notebooks/04_auditoria_eda.ipynb) · [Protocolo de avaliação](configs/protocol-v1.json) · [Baseline, KNN, Random Forest e MLP](docs/task-07-comparacao.md) |
| Pesquisa | [Código de modelagem](src/agelens/) · [Comparação das contribuições](reports/paper-replication/full-factorial.md) · [Rastreamento no MLflow](docs/task-06-mlflow.md) |
| Integração | [Simulador](services/ingest/simulator.py) · [DAG do Airflow](airflow_dags/agelens.py) · [API](services/inference/) · [Dashboard](services/dashboard/) · [Docker Compose](compose.yaml) |

**Uso exclusivo para pesquisa não comercial.** A estimativa não comprova a idade de uma pessoa e não deve ser usada para controle de acesso. [Dados, pesos e condições de uso](docs/data-sources.md).
