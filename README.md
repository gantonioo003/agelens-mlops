# AgeLens

Projeto acadêmico que investiga se estimar a idade de um rosto e responder a perguntas de menoridade melhora a identificação de menores, em comparação com estimar apenas a idade. Também demonstra como uma previsão percorre um sistema de ML, do simulador ao dashboard.

**Gabriel Antonio de Oliveira Rocha** ([@gantonioo003](https://github.com/gantonioo003)) · Aprendizado de Máquina · CESAR School

**Entrega:** [Site do AgeLens](https://sites.google.com/cesar.school/agelens/in%C3%ADcio) · [Relatório SBC (PDF)](reports/Relatorio_AgeLens_SBC.pdf) · [Apresentação (PPTX)](reports/Apresentacao_AgeLens.pptx) · [Roteiro da demo](docs/task-16-entrega.md)

## Como rodar a demonstração

**Requisitos:** Docker Compose v2 com contêineres Linux x86-64. A API roda em CPU. Siga o [preparo inicial](docs/task-14-compose.md#preparo-inicial) para configurar o arquivo privado `.env` e obter os pesos oficiais do FaRL.

A API usa o modelo **R0**. Em um clone novo, sem o run original no MLflow, peça ao responsável uma cópia autorizada do checkpoint `age_mlp.pt`. Na raiz do repositório, instale o checkpoint com Python 3.11+; o instalador confere o SHA-256 antes de gravar o arquivo:

~~~powershell
python tools/install_demo_checkpoint.py "caminho/age_mlp.pt"
~~~

Depois do preparo, basta um comando para construir e subir a pilha:

~~~powershell
docker compose up -d --build --wait --wait-timeout 180
~~~

[Dashboard](http://127.0.0.1:18505) · [API](http://127.0.0.1:18080/docs) · [Airflow](http://127.0.0.1:18090) · [MLflow](http://127.0.0.1:15000)

Para testar o fluxo, coloque uma imagem sintética chamada `exemplo.png` em `runtime/ingest/inbox/` e execute:

~~~powershell
docker compose run --rm simulator python -m services.ingest.simulator --image exemplo.png
~~~

Anote o UUID exibido e acompanhe o evento na aba **Operação** do dashboard até ficar **Concluído**. O simulador publica via MQTT, o consumidor armazena o evento no PostgreSQL e o Airflow aciona a API de inferência. O [comprovante da demo](reports/task16/verification.json) registra a conferência do mesmo evento no banco, na API e no painel.

Os serviços ficam em localhost. Para parar sem apagar dados, use `docker compose stop`. Consulte o [guia do Docker Compose](docs/task-14-compose.md) para diagnóstico e persistência.

## Resultados

Na reprodução reduzida do MultiAge, comparamos **só idade** com **idade + quatro perguntas** (abaixo de 12, 15, 18 e 21 anos). As representações do FaRL foram extraídas uma vez e só o MLP foi treinado. Usamos UTKFace e APPA-REAL/CLAP2016 no treino; o FG-NET entrou apenas na avaliação.

Para menores de 18 anos, com os cortes escolhidos na CLAP2016, o F₂ passou de **0,7233 para 0,7717** com as quatro perguntas, com recall de **99,21%** nos dois modelos. Ao transferir os cortes para o FG-NET, o F₂ subiu de **0,9276 para 0,9350**, mas o recall caiu de **99,32% para 98,33%**. Um F₂ maior não garante atingir a meta de recall.

### Três contribuições

Cada comparação muda um componente e usa as mesmas partições e as mesmas três sementes em relação ao seu controle.

| Contribuição | O que encontramos |
| --- | --- |
| [Cinco faixas em vez de quatro cabeças independentes](docs/multiage-cinco-faixas.md) | Eliminou contradições entre escores. Com corte fixo, elevou o F₂ para menores de 18 no UTKFace extra e na CLAP2016, mas não no FG-NET. |
| [Idade aparente como tarefa auxiliar](docs/multiage-objetivos-de-treino.md) | Sobre o modelo de cinco faixas, reduziu falsos alarmes nas três bases com cortes fixos, sem queda no recall médio. Não melhorou em todas as bases quando o recall foi igualado. |
| [Cabeças adicionais para 13 e 16 anos](docs/multiage-tres-contribuicoes.md) | O F₂ médio nesses dois limites caiu na CLAP2016 e subiu no FG-NET. Não houve melhora consistente. |

Os cortes das contribuições foram fixados na calibração do UTKFace com alvo de recall de pelo menos 99%, sem reajuste nas bases de avaliação. O teste reservado original do UTKFace não foi usado. O protótipo não comprova a idade de uma pessoa e não deve ser usado para controle de acesso.

## Reproduzir e conferir a pesquisa

| Material | Conteúdo |
| --- | --- |
| [Dados e condições de uso](docs/data-sources.md) | Origem das bases e dos pesos. O Git não distribui fotos, pesos, representações individuais nem credenciais. |
| [Notebook de EDA](notebooks/04_auditoria_eda.ipynb) e [protocolo](configs/protocol-v1.json) | Limpeza, oito visualizações interpretadas e partições congeladas. |
| [Extração FaRL](docs/task-05-features-farl.md) e [comparação inicial](docs/task-07-comparacao.md) | Ambiente GPU, features congeladas, baseline da mediana e comparação entre KNN, Random Forest e MLP. |
| [Matriz suplementar](reports/paper-replication/matriz-final.md) | 18 configurações com três sementes; seis configurações que exigiam CACD2000 não foram executadas. |
| [MLflow: avaliações retrospectivas](reports/paper-replication/mlflow-contribuicoes.json) e [treinos rastreados desde o início](reports/paper-replication/mlflow-contribuicoes-ao-vivo.json) | 18 registros retrospectivos preservados e 15 treinos com MAE de seleção por época, métricas finais e checkpoints. |

Para preparar o ambiente científico no Windows, use Python 3.12. Leia as condições dos ativos antes de baixá-los:

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python
.\.venv\Scripts\python.exe -m scripts.prepare_assets --accept-research-terms
.\.venv\Scripts\python.exe -m scripts.check_assets
.\.venv\Scripts\python.exe -m scripts.verify_backbone
~~~

Para repetir as contribuições, siga as instruções de [extração FaRL](docs/task-05-features-farl.md) e de [preparo das bases ampliadas](docs/bases-de-dados.md). Use `tools.expanded_age_data` para o recorte adicional do UTKFace e `tools.prepare_multiage_features` para a CLAP2016 e o FG-NET. Com as features prontas, o MLflow local ativo e os runs retrospectivos disponíveis, execute no ambiente GPU:

~~~powershell
.\runtime\gpu-env\Scripts\python.exe -X utf8 -m tools.track_live_contributions
~~~

## Estrutura e histórico

- `src/` e `tools/`: código de modelagem e experimentos.
- `services/` e `airflow_dags/`: simulador, ingestão, inferência, dashboard e orquestração.
- `notebooks/` e `reports/`: análises, relatório SBC, apresentação e evidências.

O [histórico do desenvolvimento](docs/) preserva os protocolos, as hipóteses e os testes de cada etapa. Para citar as conclusões, use o relatório e a apresentação vinculados em **Entrega**.
