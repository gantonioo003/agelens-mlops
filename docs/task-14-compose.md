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
4. No ambiente que possui o run selecionado, com seu MLflow original em 127.0.0.1:15000,
   exporte o checkpoint privado:

   ~~~powershell
   python -m services.inference.deployment --export-checkpoint
   ~~~

   A exportação verifica o SHA-256 antes de gravar models/serving/age_mlp.pt. Para um
   volume MLflow novo, disponibilize esse arquivo no clone por um canal autorizado.
   Não publique pesos, imagens, .env, SQLite ou volumes no Git. Se o MLflow já contém
   o run original, o arquivo exportado não é necessário. Sem o run ou a cópia
   verificada, a API não fica pronta; não há substituição por um modelo diferente.

## Iniciar e demonstrar

~~~powershell
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
~~~

O Compose aguarda o MLflow antes de subir a API e aguarda a API para iniciar o Airflow
e o dashboard. A API lê o R0 pelo serviço interno mlflow:5000. Em um MLflow novo,
importa o checkpoint verificado em agelens-deployment-v1 e registra o ID do run
original como procedência, sem inventar métricas de treinamento. A reinicialização
reutiliza a importação. Airflow e dashboard usam api:8080 na mesma rede Docker.
[Ordem de inicialização no Compose](https://docs.docker.com/compose/how-tos/startup-order).

O [dashboard](http://127.0.0.1:18505) abre sem necessidade de um servidor Python
no host. Coloque apenas uma imagem sintética ou autorizada em runtime/ingest/inbox.
Exemplo com um arquivo já presente:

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

## Verificação isolada

Com o checkpoint privado já exportado e o Edge com Playwright disponíveis:

~~~powershell
python -m tools.verify_compose
~~~

O script usa um nome de projeto aleatório, novos volumes e portas alternativas.
Publica um PNG sintético durante uma queda simulada da API, aguarda o Airflow e
confere o resultado no painel, na API e no banco. Depois recria os contêineres
sem apagar os volumes intermediários e verifica persistência e deduplicação.
Ao final remove apenas a pilha isolada. Não toca a pilha principal, o dataset ou
o teste reservado. [Comprovante](../reports/task14/verification.json).
