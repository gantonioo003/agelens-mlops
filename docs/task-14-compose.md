# AgeLens | Task 14: pilha integrada no Docker

## Preparo inicial

1. Use um host Linux x86-64 ou Docker Desktop com contêineres Linux x86-64 e Compose v2.
   A API usa CPU. Reserve cerca de 8 GiB de RAM para o ambiente Docker, além de espaço
   em disco para imagens, cache de build, pesos e volumes. O primeiro build baixa o PyTorch.
2. Crie o arquivo privado .env a partir de .env.example, com uma senha local forte em
   POSTGRES_PASSWORD. No Windows, scripts/setup.ps1 pode criar esse arquivo e o ambiente
   científico sem substituir um .env existente.
3. Confira as [condições de uso dos ativos](data-sources.md). Coloque o FaRL oficial no
   caminho definido em configs/assets.json. Para baixar **só os pesos**, sem o dataset:

   ~~~powershell
   python -m services.inference.deployment --download-backbone --accept-research-terms
   ~~~

   Nesse comando, use o ambiente do projeto com as dependências já instaladas.
4. **Instale o modelo combinado no computador novo.** Na máquina de origem, o
   arquivo aprovado fica em `models/serving/head.pt`. Ele também está no MLflow
   original, no run `2942762780aa496fa698864eab3464a5`, em **Artifacts → model → head.pt**.
   Obtenha uma cópia por um canal autorizado. No novo clone, a partir da raiz,
   execute com Python 3.11 ou superior (substitua o caminho pelo da cópia recebida):

   ~~~powershell
   python tools/install_demo_checkpoint.py "caminho/head.pt"
   ~~~

   O instalador confere o SHA-256 e deve mostrar `Checkpoint conferido: head.pt`.
   O destino é `models/serving/head.pt`. Não é necessário treinar, baixar o dataset nem
   copiar o banco do MLflow. Sem o checkpoint aprovado ou o run no MLflow da pilha,
   a API não fica pronta. Não publique pesos, fotos, volumes nem o `.env` no Git.

   **Somente para a versão histórica R0:** `age_mlp.pt` e a opção `--export-checkpoint`
   pertencem ao R0, não ao modelo combinado. Não são necessários no preparo padrão.

## Iniciar e demonstrar

~~~powershell
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
~~~

O Compose aguarda o MLflow antes de subir a API e aguarda a API para iniciar o Airflow
e o dashboard. Por padrão, a API carrega o modelo combinado (semente 2026)
usando o serviço interno `mlflow:5000`. Em um MLflow novo,
importa o checkpoint verificado em agelens-deployment-v1 e registra o ID do run
original como procedência, sem inventar métricas de treinamento. A reinicialização
reutiliza a importação. Airflow e dashboard usam api:8080 na mesma rede Docker.
[Ordem de inicialização no Compose](https://docs.docker.com/compose/how-tos/startup-order).

O [dashboard](http://127.0.0.1:18505) abre sem necessidade de um servidor Python
no host. Em **Operação → Escolher foto**, selecione uma imagem autorizada ou sintética.
A idade de referência é opcional e não entra na previsão. Escolha o corte, clique
em **Analisar** e confira **Eventos recentes → Concluído → Ver detalhes**.
Como alternativa por terminal, coloque a imagem em `runtime/ingest/inbox/` e use:

~~~powershell
docker compose run --rm simulator python -m services.ingest.simulator --image exemplo.png
~~~

O UUID aparece no painel e muda de estado depois do DAG agendado, que roda a cada
minuto. O painel consulta o banco a cada cinco segundos. Os serviços ficam em
localhost e o PostgreSQL não publica porta. O protótipo não tem autenticação
ou TLS de produção e não serve para verificar idade ou controlar acesso.

## Persistência e diagnóstico

Os volumes preservam eventos e resultados no PostgreSQL, metadados e artefatos do
MLflow, histórico do Airflow, dados do broker e o SQLite da API em contêiner.
Resultados do SQLite antigo no host não são migrados automaticamente.
Use `docker compose stop` ou `docker compose down` sem --volumes para preservar o estado.

~~~powershell
docker compose ps -a
docker compose logs --tail 100 api ingestion dashboard
docker compose stats --no-stream
~~~

Se a API estiver indisponível, o dashboard sinaliza a queda e mantém os resultados
persistidos visíveis. Eventos pendentes voltam a ser processados após a recuperação;
o Airflow aplica o limite de tentativas da política operacional. Os pesos e os relatórios
são montados somente para leitura. Não compartilhe logs de inicialização do Airflow,
que podem conter a senha local gerada.

## Pesquisa opcional

A pilha padrão não monta o dataset nem o cache de features. Para habilitar somente a
preparação rotulada da task 12, use o cache privado e o manifest de treino auditados:

~~~powershell
docker compose -f compose.yaml -f compose.research.yaml up -d --build --wait airflow
~~~

Esse complemento prepara um snapshot de treino; não ajusta modelos nem roda avaliação.
Ele não é usado na verificação de integração da task 14.

## Verificação em outro computador

Em um clone novo, com volumes vazios, faça o preparo acima e envie uma única foto pelo painel.
Confira se o evento ficou **Concluído**, se o modelo é `agelens-combined-2026-v1`
e se os detalhes mostram o corte escolhido. O [ensaio isolado da versão R0](../reports/task14/verification.json)
é um registro histórico; não comprova que o combinado foi executado nesse novo computador.
