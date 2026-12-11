# AgeLens

Projeto acadêmico que investiga se estimar a idade de um rosto e responder a perguntas de menoridade melhora a identificação de menores, em comparação com estimar apenas a idade. Também demonstra como uma previsão percorre um sistema de ML, do simulador ao dashboard.

**Gabriel Antonio de Oliveira Rocha** ([@gantonioo003](https://github.com/gantonioo003)) · Aprendizado de Máquina · CESAR School

**Entrega:** [Site do AgeLens](https://sites.google.com/cesar.school/agelens/in%C3%ADcio) · [Relatório SBC (PDF)](reports/Relatorio_AgeLens_SBC.pdf) · [Apresentação oral (PPTX)](reports/Apresentacao_AgeLens_7_a_10_min.pptx) · [Slides técnicos](reports/Apresentacao_AgeLens.pptx) · [Roteiro da demo](docs/task-16-entrega.md)

## Mapa do repositório

| Estrutura sugerida | Onde encontrar no AgeLens |
| --- | --- |
| `data/` · Dados | [Bases, acesso e condições de uso](docs/data-sources.md) e [configuração dos ativos](configs/assets.json). As fotos não são distribuídas pelo Git. |
| `notebooks/` · Análise exploratória | [Auditoria e EDA](notebooks/04_auditoria_eda.ipynb) e [extração de features](notebooks/05_features_farl.ipynb). |
| `src/` · Treinamento | [Código de modelagem](src/agelens/) e [experimentos](tools/). |
| `embedded/` · Simulador | [Publicação de um evento via MQTT](services/ingest/simulator.py). |
| `dags/` · Airflow | [Definição dos DAGs](airflow_dags/agelens.py). |
| `api/` · Inferência | [API que serve o modelo](services/inference/api.py). |
| `app/` · Dashboard | [Aplicação Dash](services/dashboard/app.py). |
| `mlruns/` · MLflow | [Servidor de tracking e armazenamento local](docs/task-06-mlflow.md) e [evidências dos experimentos](reports/paper-replication/). Os runs são consultados no MLflow. |
| `Dockerfile` e `docker-compose.yml` · Execução | [Dockerfile](Dockerfile) e [compose.yaml](compose.yaml), que reúne os serviços. |
| `reports/` · Entregáveis | [Relatório SBC](reports/Relatorio_AgeLens_SBC.pdf) e [apresentação oral](reports/Apresentacao_AgeLens_7_a_10_min.pptx). |
| `requirements.txt` · Dependências | [Requisitos do ambiente](requirements.txt). |

## Como rodar a demonstração

**Requisitos:** Docker Compose v2 com contêineres Linux x86-64. A API roda em CPU. Siga o [preparo inicial](docs/task-14-compose.md#preparo-inicial) para configurar o arquivo privado `.env` e obter os pesos oficiais do FaRL.

A API usa o **combinado** (cinco faixas + idade aparente + 13/16, semente 2026). Em um clone novo sem o run original no MLflow, peça uma cópia autorizada do checkpoint `head.pt` do run `2942762780aa496fa698864eab3464a5`. Instale com Python 3.11+; o instalador confere o SHA-256:

~~~powershell
python tools/install_demo_checkpoint.py "caminho/head.pt"
~~~

**Contato para executar a demo em outro computador:** para solicitar acesso ao arquivo `head.pt` para uso acadêmico, escreva para Gabriel Antonio de Oliveira Rocha: [gabriel.antonio.de.oliveira.rocha@gmail.com](mailto:gabriel.antonio.de.oliveira.rocha@gmail.com). Não é necessário compartilhar senhas ou o arquivo `.env`.

Depois do preparo, basta um comando para construir e subir a pilha:

~~~powershell
docker compose up -d --build --wait --wait-timeout 180
~~~

[Dashboard](http://127.0.0.1:18505) · [API](http://127.0.0.1:18080/docs) · [Airflow](http://127.0.0.1:18090) · [MLflow](http://127.0.0.1:15000)

**Sem terminal:** em **Operação → Analisar uma foto**, escolha uma foto autorizada ou sintética, selecione o corte para menores de 18 e clique em **Analisar**. Em **Eventos recentes → Ver detalhes**, compare as duas decisões para a mesma pontuação. O corte próprio usa a validação UTKFace; o médio combina UTKFace e CLAP. O envio usa MQTT, com armazenamento local da imagem no PostgreSQL. Nenhum resultado comprova idade.

Para reproduzir a demo histórica R0, use `AGELENS_DEMO_MODEL=r0` no `.env`, o instalador acima com `age_mlp.pt` e o simulador por terminal. Para testar por terminal em qualquer modo, coloque uma imagem sintética chamada `exemplo.png` em `runtime/ingest/inbox/` e execute:

~~~powershell
docker compose run --rm simulator python -m services.ingest.simulator --image exemplo.png
~~~

Anote o UUID exibido e acompanhe o evento na aba **Operação** do dashboard até ficar **Concluído**. O simulador publica via MQTT, o consumidor armazena o evento no PostgreSQL e o Airflow aciona a API de inferência. O [comprovante da demo](reports/task16/verification.json) registra a conferência do mesmo evento no banco, na API e no painel.

Os serviços ficam em localhost. Para parar sem apagar dados, use `docker compose stop`. Consulte o [guia do Docker Compose](docs/task-14-compose.md) para diagnóstico e persistência.

## Resultados

Na reprodução reduzida do MultiAge, comparamos **só idade** com **idade + quatro perguntas** (abaixo de 12, 15, 18 e 21 anos). As representações do FaRL foram extraídas uma vez e só o MLP foi treinado. Usamos UTKFace e APPA-REAL/CLAP2016 no treino; o FG-NET entrou apenas na avaliação.

### Comparação principal: cada base com seu próprio corte

Para cada modelo e semente (17, 42 e 2026), o corte foi escolhido mirando 99% de recall em **fotos de validação** e aplicado a **outras fotos da mesma base**. As métricas abaixo são médias das três sementes; o corte muda a decisão, não o treino.

| Modelo | UTKFace extra: F₂ / recall | CLAP2016: F₂ / recall |
|---|---:|---:|
| Só idade | 0,7367 / 99,59% | 0,7260 / 99,12% |
| Idade + quatro perguntas (D) | 0,7411 / 99,70% | 0,7511 / 99,30% |
| Cinco faixas + aparente + 13/16 | 0,7669 / 99,70% | 0,7856 / 98,86% |

**UTKFace extra:** D e o combinado encontraram 327 dos 328 menores em cada semente. Com o corte médio das duas validações, o combinado chegou a F₂ **0,8140**, mas o recall caiu para **98,98%**. Não é um vencedor universal.

**Transferência:** na CLAP com o corte UTK, só idade superou D (F₂ 0,7809 contra 0,6687). No FG-NET com corte da validação CLAP, D superou só idade em F₂ (0,9345 contra 0,9283), mas teve recall menor (98,80% contra 99,32%). O FG-NET nunca definiu um corte. As bases já foram consultadas na exploração.

[Por semente: referências e combinado](reports/paper-replication/combined-cutoffs.json) · [Comparação entre cortes](reports/paper-replication/cutoff-sources.md) · [Fatorial completo](reports/paper-replication/full-factorial.md)

### Contribuições isoladas e combinadas: corte fixado no UTKFace

O controle **D** estima a idade e responde a quatro perguntas (<12, <15, <18 e <21). Em oito configurações, ativamos ou desativamos três mudanças: cinco faixas no lugar das quatro perguntas, idade aparente como exercício extra no treino e duas perguntas dedicadas a 13/16. São **24 treinos** (oito configurações × três sementes). A referência **só idade** reaproveita três modelos anteriores, com o mesmo protocolo.

**F₂ para menores de 18** com cortes escolhidos na calibração UTKFace, sem reajuste. Cada célula é a média de três sementes; a última coluna dá o mesmo peso às três bases.

| Modelo | UTKFace extra | CLAP2016 | FG-NET | Média |
| --- | --- | --- | --- | --- |
| Só idade (referência) | 0,7367 | 0,7809 | 0,9349 | 0,8175 |
| D: idade + quatro perguntas | 0,7411 | 0,6687 | 0,9239 | 0,7779 |
| D + idade aparente | 0,7515 | 0,6883 | 0,9247 | 0,7882 |
| D + 13/16 | 0,7520 | 0,6750 | 0,9237 | 0,7836 |
| Cinco faixas | 0,7651 | 0,6969 | 0,9232 | 0,7951 |
| 13/16 + aparente | 0,7532 | 0,6868 | 0,9258 | 0,7886 |
| Faixas + 13/16 | 0,7701 | 0,6995 | 0,9255 | 0,7984 |
| Faixas + aparente | 0,7712 | 0,7148 | 0,9272 | 0,8044 |
| As três ideias | 0,7669 | 0,7075 | 0,9272 | 0,8005 |

**O que muda na prática:** entre as nove linhas desta tabela, só idade teve o maior F₂ médio, mas encontrou **98,25%** dos menores na CLAP2016 e **98,96%** no FG-NET, abaixo do alvo de 99%. Entre as extensões de D, faixas + aparente teve a maior média: na CLAP2016 os falsos alarmes passaram de 942 para 755 (187 adultos a menos em média), com recall de 100% para 99,82%. Acrescentar 13/16 a essa dupla não aumentou o F₂ médio. Não é um resultado confirmatório em bases inéditas.

[Resultados das oito configurações por semente](reports/paper-replication/common-control.json) · [Referência só idade](reports/paper-replication/age-only-fixed.json)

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

## Histórico

O [histórico do desenvolvimento](docs/) preserva os protocolos, as hipóteses e os testes de cada etapa. Para citar as conclusões, use o relatório e a apresentação vinculados em **Entrega**.
