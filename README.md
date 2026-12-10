# AgeLens
Projeto acadêmico de estimativa de idade e identificação de menores em imagens, utilizando FaRL, MLP e um pipeline integrado de MLOps com MLflow, MQTT, Airflow, API, dashboard e Docker.

Projeto complementar individual de Aprendizado de Máquina na CESAR School, de Gabriel Antonio de Oliveira Rocha ([@gantonioo003](https://github.com/gantonioo003)).

**Entrega:** [Site do AgeLens](https://sites.google.com/cesar.school/agelens/in%C3%ADcio) · [Relatório SBC](reports/Relatorio_AgeLens_SBC.pdf) · [Apresentação](reports/Apresentacao_AgeLens.pptx) · [Roteiro da demo e checklist](docs/task-16-entrega.md).

## Resultados

Na reprodução principal, comparamos **só idade** com **idade mais quatro perguntas (<12, <15, <18 e <21)**. Treinamos apenas o MLP sobre representações fixas do FaRL, com UTKFace e APPA-REAL/CLAP2016; o FG-NET entrou só na avaliação. A [matriz suplementar](reports/paper-replication/matriz-final.md) separa as configurações reproduzidas em escala reduzida das seis que exigem CACD2000. Os três experimentos abaixo mudam um componente por comparação, com as mesmas partições e sementes de cada controle.

| Contribuição | O que encontramos |
| --- | --- |
| [Cinco faixas em vez de quatro cabeças independentes](docs/multiage-cinco-faixas.md) | Eliminou contradições entre escores. Com corte fixo, elevou o F₂ de menores de 18 no UTKFace extra e na CLAP2016, mas não no FG-NET. |
| [Idade aparente como tarefa auxiliar](docs/multiage-objetivos-de-treino.md) | Sobre o modelo de cinco faixas, reduziu falsos alarmes nas três bases com cortes fixos e sem queda no recall médio. Não ganhou sempre quando o recall foi igualado. |
| [Cabeças adicionais para 13 e 16 anos](docs/multiage-tres-contribuicoes.md) | O F₂ médio nesses cortes caiu na CLAP2016 e subiu no FG-NET: sem melhora consistente. |

Nas contribuições, fixamos os cortes na calibração UTKFace para recall de pelo menos 99%. Na reprodução, também mostramos separadamente o diagnóstico com corte escolhido na CLAP2016 e transferido ao FG-NET. O teste reservado original do UTKFace não foi usado. No MLflow local, a matriz tem runs de treino e as [três contribuições](reports/paper-replication/mlflow-contribuicoes.json) têm registros retrospectivos identificados como avaliações. A demo continua servindo o R0.

As três comparações também foram [retreinadas com rastreamento desde o início](reports/paper-replication/mlflow-contribuicoes-ao-vivo.json): cinco variantes distintas em três sementes, com um run por treino e MAE de seleção a cada época. O modelo de cinco faixas participa de dois pares, sem duplicar seu treino. Para repetir no ambiente GPU com os dados preparados e o MLflow local ativo: `runtime\gpu-env\Scripts\python.exe -X utf8 -m tools.track_live_contributions`.

## Histórico do desenvolvimento

Os documentos por etapa, seus PDFs e os ensaios exploratórios preservam o protocolo e as hipóteses de cada fase. Não são versões alternativas da entrega. Para citar as conclusões, use o relatório SBC e a apresentação vinculados em **Entrega**; para a lista de execuções incluídas e excluídas, consulte a matriz suplementar acima.

- [Task 01: escopo e decisoes](docs/task-01-escopo.md)
- [Task 02: dados, licencas e protocolo experimental](docs/task-02-dados-e-protocolo.md)
- [Task 03: ambiente e infraestrutura inicial](docs/task-03-ambiente.md)
- [Task 04: auditoria integral e EDA interpretada](docs/task-04-auditoria-eda.md)
- [Notebook executado da auditoria e EDA](notebooks/04_auditoria_eda.ipynb)
- [Verificacao independente da task 04](reports/task04/verification.json)
- [Task 05: features FaRL congeladas e verificadas](docs/task-05-features-farl.md)
- [Notebook executado das features](notebooks/05_features_farl.ipynb)
- [Verificacao independente da task 05](reports/task05/verification.json)
- [Task 06: configuracao e verificacao do MLflow](docs/task-06-mlflow.md)
- [Comprovante da task 06](reports/task06/verification.json)
- [Task 07: comparacao de regressores e resultados](docs/task-07-comparacao.md)
- [Comprovante da task 07](reports/task07/verification.json)
- [Task 08: comparacao pareada R0 x R4](docs/task-08-r0-r4.md)
- [Comprovante da task 08](reports/task08/verification.json)
- [Task 09: contribuicao e comparacao R4 x R6](docs/task-09-r4-r6.md)
- [Comprovante da task 09](reports/task09/verification.json)
- [Task 10: simulador, MQTT e PostgreSQL](docs/task-10-ingestao.md)
- [Comprovante da task 10](reports/task10/verification.json)
- [Task 11: API de inferencia e recarga do modelo](docs/task-11-api.md)
- [Comprovante da task 11](reports/task11/verification.json)
- [Task 12: Airflow, inferencia agendada e dados rotulados](docs/task-12-airflow.md)
- [Comprovante da task 12](reports/task12/verification.json)
- [Task 13: dashboard operacional e experimentos](docs/task-13-dashboard.md)
- [Comprovante da task 13](reports/task13/verification.json)
- [Task 14: Docker Compose e teste de integração](docs/task-14-compose.md)
- [Comprovante da task 14](reports/task14/verification.json)
- [Task 16: roteiro da demonstração e checklist de entrega](docs/task-16-entrega.md)
- [Comprovante da demonstração](reports/task16/verification.json)
- [Fontes, condicoes de uso e procedencia dos dados](docs/data-sources.md)
- [Protocolo estruturado](configs/protocol-v1.json)

Projeto complementar individual de AM. UTKFace adquirido por espelho rastreado, com revisao e hash fixos; pesos FaRL obtidos do release oficial. Imagens, pesos, cache, credenciais e dados derivados individuais permanecem fora do Git.

A task 04 auditou tecnicamente as 23.708 imagens, colocou rotulos inconsistentes/conflitos exatos em quarentena e congelou 15.000 exemplos: treino 9.001, validacao de selecao 1.500, calibracao 1.499 e teste 3.000. Grupos de copias/similaridade nao cruzam particoes nem folds de treino. Isso nao comprova separacao de identidades. A EDA tem oito graficos interpretados; as distribuicoes de atributos sao analisadas somente no treino.

A task 05 extraiu as 15.000 representacoes FaRL de 512 dimensoes em FP32 na RTX 5050, sem TF32, aumento aleatorio ou ajuste de pesos. Cache privado, normalizacao L2 por imagem, splits/folds originais preservados e hashes vinculados ao protocolo. Cinquenta testes locais aprovados, 16 recomputacoes independentes e quatro conferencias em CPU validaram o resultado. O ambiente CPU anterior foi preservado; o ambiente CUDA separado e reproduzido por scripts/setup_features_gpu.ps1 e requirements-features-gpu.lock.

A task 06 configurou o tracking local com persistencia e verificou parametros, tags, historico de metricas e artefatos com runs sinteticos. A procedencia vincula cada run ao protocolo, aos manifests, ao codigo e ao cache aprovado.

A task 07 comparou mediana, KNN, Random Forest e MLP R0 com 19 runs de validacao cruzada e 12 ajustes finais no MLflow. O MLP teve o menor MAE em val_select: 4,65 anos (DP 0,05, tres sementes). O backbone FaRL nao foi treinado. A calibracao foi usada em etapa posterior; o teste reservado segue sem avaliacao.

A task 08 comparou o R0 preservado com o R4 nas mesmas tres sementes. Em val_select, o MAE geral ficou praticamente igual; o F2 provisorio nos limiares de 18 e 21 anos caiu com R4. Os runs, checkpoints e o resumo pareado foram conferidos no MLflow.

A task 09 foi o ensaio inicial das cabecas de 13 e 16. Em val_select, a media de F2 nos dois cortes caiu de 0,9420 (R4) para 0,9324 (R6), com delta negativo nas tres sementes. O ensaio ampliado acima usa outro controle.

## Reproduzir a task 04

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_data
.\.venv\Scripts\python.exe -m scripts.build_eda
.\.venv\Scripts\python.exe -m pytest -q --junitxml=artifacts/private/task04-tests.xml
.\.venv\Scripts\python.exe -m scripts.verify_data_audit
```

O notebook repete a auditoria e exige manifests identicos. O protocolo e a politica estao em configs/protocol-v1.json e configs/audit-v1.json. Resultados agregados e figuras ficam em reports/task04; manifests individuais e pares de similaridade continuam em data/manifests, fora do Git. Antes de qualquer mudanca no recorte ou splits, versionar o protocolo; nao sobrescrever manifests congelados silenciosamente.

## Executar a pilha local

Requisitos: Docker Compose v2 com contêineres Linux x86-64. A API roda em CPU. Antes do primeiro uso, [prepare o FaRL e o arquivo privado .env](docs/task-14-compose.md#preparo-inicial). Em um clone sem o run original, obtenha do responsável a cópia privada autorizada de `age_mlp.pt` e execute `python tools/install_demo_checkpoint.py "caminho/age_mlp.pt"` (Python 3.11+). O instalador confere a assinatura SHA-256 esperada antes de instalar o R0. O Git não distribui fotos, credenciais nem pesos. Depois, na raiz do projeto:

```powershell
docker compose up -d --build --wait --wait-timeout 180
```

[Dashboard](http://127.0.0.1:18505) · [API](http://127.0.0.1:18080/docs) · [Airflow](http://127.0.0.1:18090) · [MLflow](http://127.0.0.1:15000). MQTT local: 127.0.0.1:18883. Não é necessário iniciar serviços Python no host.

Para reproduzir os experimentos científicos, configure o ambiente Windows com Python 3.12 e leia as condições de uso:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python
.\.venv\Scripts\python.exe -m scripts.prepare_assets --accept-research-terms
.\.venv\Scripts\python.exe -m scripts.check_assets
.\.venv\Scripts\python.exe -m scripts.verify_backbone
```

Para verificar o ambiente e os servicos:

```powershell
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m scripts.check_services
.\.venv\Scripts\python.exe -m pytest -q
docker compose --profile check run --rm workspace-check
```

As imagens Docker não incluem dados ou pesos. O simulador roda sob demanda; a pilha padrão só executa inferência e não monta partições de pesquisa. O [modo de pesquisa opcional](docs/task-14-compose.md#pesquisa-opcional) prepara o snapshot rotulado sem treinar modelos.

As portas estao restritas a localhost. A configuracao nao e adequada para publicacao na Internet sem autenticacao e TLS. Para parar sem apagar dados: `docker compose stop`.
