# AgeLens | Task 13: dashboard integrado

## Executar

Após o [preparo inicial da task 14](task-14-compose.md#preparo-inicial), inicie a pilha
para receber eventos do simulador, processar no Airflow e mostrar o resultado:

```powershell
docker compose up -d --build --wait --wait-timeout 180
```

Abra [AgeLens](http://127.0.0.1:18505). O dashboard é local, não autentica usuários e não
deve ser exposto na Internet. O painel consulta os resultados no banco; o envio de uma foto segue o fluxo de ingestão por MQTT.

## O que o painel mostra

**Operação.** Em **Analisar uma foto**, envie um JPEG ou PNG, escolha o corte do UTKFace ou o médio UTKFace + CLAP e clique em **Analisar**. Os dois usam o mesmo modelo combinado, semente 2026. A previsão mais recente entre os eventos listados tem destaque, com idade estimada,
classificação aos 18 e código completo para copiar. A tabela recolhe a versão, o tempo e os
limiares em **Ver detalhes** e permite buscar por código e filtrar por estado. O PostgreSQL é a fonte dos eventos e das inferências. A API fornece a versão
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
- A idade de referência é opcional: aparece para comparação, mas não entra na previsão. A prévia da foto é local; o histórico não exibe a imagem. As saídas não comprovam idade.

**Experimentos.** A aba compara as três contribuições e a reprodução da pesquisa ampliada,
com resultados agregados de `reports/paper-replication/`. As contribuições usam cortes da calibração
UTKFace. A reprodução permite alternar entre o corte da CLAP2016 (mostrado na apresentação)
e o corte independente do UTKFace.
O histórico de validação inicial fica recolhido e mantém o MAE por modelo e os resultados de R4
e R6 por limiar. Esses números não vêm dos eventos do simulador nem do teste reservado.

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
