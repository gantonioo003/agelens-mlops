# AgeLens | Task 13: dashboard integrado

## Executar

Após o [preparo inicial da task 14](task-14-compose.md#preparo-inicial), inicie a pilha
para receber eventos do simulador, processar no Airflow e mostrar o resultado:

```powershell
docker compose up -d --build --wait --wait-timeout 180
```

Abra [AgeLens](http://127.0.0.1:18505). O dashboard é local, não autentica usuários e não
deve ser exposto na Internet. O contêiner roda sem privilégios de root, monta apenas os
relatórios agregados em modo de leitura e consulta o banco em transações somente leitura.

## O que o painel mostra

**Operação.** O PostgreSQL é a fonte dos eventos e das inferências. A API fornece a versão
carregada via `/health`; cada linha mostra a versão que produziu o resultado persistido,
que pode ser outra. A aba consulta as fontes a cada cinco segundos via
[`dcc.Interval`](https://dash.plotly.com/dash-core-components/interval).

- Recebidos, concluídos e falhas são contagens dos eventos ainda retidos em `ingest_events`.
  Rejeições antes da ingestão não entram nessas contagens.
- A fila e o processamento mostram o estado no instante da consulta. A tabela lista até
  25 eventos recentes. A latência p95 é calculada sobre as inferências persistidas; não
  inclui o tempo de fila.
- Se só a API cair, resultados persistidos continuam visíveis. Sem acesso ao banco, a
  aba sinaliza indisponibilidade, sem exibir zeros como se fossem medições. Uma fila vazia
  consultada com sucesso exibe zero.
- Não são consultados bytes da imagem, caminhos, hashes ou idades reais. As saídas são
  estimativas de pesquisa, não uma verificação de idade.

**Experimentos.** A aba lê `reports/task07/summary.json`, `reports/task09/outcome.json` e
`reports/task09/paired_summary.csv`. Mostra MAE geral e de 10 a 21 anos, F2 e recall por
limiar e a contribuição do R6 com desvio padrão e diferença por semente. Todos esses
resultados são de `val_select`, não de eventos operacionais nem do teste reservado.

## Verificação de ponta a ponta

Para reproduzir no Windows com o Edge instalado, use o ambiente do projeto:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.56.0
.\.venv\Scripts\python.exe -m tools.verify_dashboard
```

O verificador abre a página antes de publicar um PNG sintético via MQTT, espera o
processamento agendado e confere a atualização sem recarregar a aba. Verifica o mesmo
evento na tela, no banco e na API e confere ambas as abas em desktop e celular.
[Comprovante do teste](../reports/task13/verification.json). Capturas ficam em
`artifacts/private/dashboard`, fora do Git. O script não treina modelos nem usa o
teste reservado.
