# AgeLens: roteiro da demonstração e checklist de entrega

## O que mostrar

Use a [apresentação oral de 7 a 10 minutos](../reports/Apresentacao_AgeLens_7_a_10_min.pptx) e o [relatório SBC](../reports/Relatorio_AgeLens_SBC.pdf). A [versão técnica](../reports/Apresentacao_AgeLens.pptx) inclui a arquitetura da demonstração.

Apresentação individual de Gabriel Antonio de Oliveira Rocha. Planeje cerca de
8 minutos de fala. Deixe a demonstração pronta para as perguntas.

| Sequência | Ponto principal |
| --- | --- |
| Problema e método | Estimar idade por uma foto não comprova idade. FaRL congelado: só idade versus idade mais quatro perguntas (<12, <15, <18 e <21). |
| Dados e algoritmos | No recorte inicial, R0 foi o melhor estimador (MAE 4,65 anos em val_select). No estudo ampliado, 19.402 imagens de treino de UTKFace e CLAP2016; FG-NET só para avaliação. |
| Cinco faixas | Os escores deixaram de se contradizer. O F2 abaixo de 18 melhorou em duas bases com corte fixado no UTKFace e não no FG-NET. |
| Idade aparente | Uma tarefa extra só no treino reduziu falsos alarmes nas três bases com corte fixo, com recall na CLAP de 100% para 99,82% (controle D, sem faixas). |
| Perguntas de 13 e 16 | Na CLAP2016, acrescentar as duas perguntas melhorou o F₂ médio desses limites com o corte da própria validação CLAP (0,647 para 0,694), mas piorou com o corte da validação UTKFace (0,854 para 0,802). No FG-NET, houve ganho com ambos os cortes transferidos. |
| Síntese com controle D | Com corte próprio, D superou só idade em F₂ médio nas duas bases. No UTK extra, o combinado chegou a 0,7669 / 99,70%; com corte médio, 0,8140 / 98,98%. [Tabela e controles](multiage-tres-contribuicoes.md). |
| Calibração | A meta de 99% de recall vale na escolha do corte, não como garantia em outra base. Nenhum resultado usa o teste reservado do UTKFace. |
| Arquitetura e demo | Envie a foto pelo painel, escolha o corte e abra o evento concluído. O run combinado no MLflow é `2942762780aa496fa698864eab3464a5`. |
| Limite | A demonstração comprova integração, não generalização nem adequação para controle de acesso. |

## Ensaio ao vivo

Após o [preparo dos ativos](task-14-compose.md#preparo-inicial), cheque a pilha:

~~~powershell
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
~~~

**Na apresentação:** abra [Operação](http://127.0.0.1:18505) → **Analisar uma foto**, selecione JPEG/PNG, escolha o corte e clique em **Analisar**. A tabela já filtra o evento. Quando estiver **Concluído**, abra **Ver detalhes** para mostrar as duas decisões do combinado (semente 2026). A aparência é uma tarefa auxiliar do treino, não uma idade real inferida.

**Ensaio histórico R0 pelo terminal** (opcional, veja o seletor de implantação no README):

1. Abra o dashboard na aba Operação antes de enviar o evento.
2. Crie um PNG sintético na pasta da fila e publique a referência pelo simulador:

   ~~~powershell
   .\.venv\Scripts\python.exe -c "from pathlib import Path; from PIL import Image; p=Path('runtime/ingest/inbox'); p.mkdir(parents=True,exist_ok=True); Image.new('RGB',(112,96),'#477082').save(p/'demo-agelens.png')"
   docker compose run --rm simulator python -m services.ingest.simulator --image demo-agelens.png
   ~~~

3. Identifique a linha pelo UUID retornado. O Airflow roda a cada minuto e o painel
   consulta o banco a cada cinco segundos. Espere a linha ficar **Concluído**,
   sem recarregar a aba ou disparar o DAG à mão.
4. Mostre idade estimada, seis limiares, versão e latência. A imagem sintética
   não tem idade real; os valores demonstram apenas o fluxo. Compare o UUID com
   o retorno de GET /v1/results/{uuid} na [API](http://127.0.0.1:18080/docs).
5. Mostre a aba Experimentos e o
   [run R0 no MLflow](http://127.0.0.1:15000/#/experiments/1/runs/6d23b37765bc45bdb41e46720a93ccbd).
   Para distinguir pesquisa de operação, abra também os experimentos locais de reprodução e de contribuições. Se houver atraso, mostre a evidência do ensaio abaixo e explique a fila.

O [ensaio verificado](../reports/task16/verification.json) identifica o evento
sintético pelo campo `synthetic_event_id` e acompanhou sua conclusão sem recarga de página.
Banco, API e painel retornaram o mesmo resultado. A API serviu agelens-r0-v1
e o run original no MLflow foi consultado com status FINISHED e variante R0.
A [instalação limpa](../reports/task14/verification.json) também verificou
queda da API, persistência após recriação e reenvio sem duplicação.

## Auditoria da entrega

| Requisito | Situação local | Evidência |
| --- | --- | --- |
| EDA, limpeza e pelo menos cinco visualizações interpretadas | Pronto | [Notebook](../notebooks/04_auditoria_eda.ipynb) e [oito interpretações](task-04-auditoria-eda.md) |
| Holdout de seleção, calibração separada, CV e busca em grade | Pronto no escopo realizado; sem avaliação do teste reservado | [Protocolo](../configs/protocol-v1.json) e [grade](../reports/task07/cv_candidates.csv) |
| Baseline, três algoritmos e três contribuições com variabilidade | Pronto | [Comparação](../reports/task07/summary.json), [cinco faixas](../reports/paper-replication/five-bands.json), [idade aparente](../reports/paper-replication/five-bands-objectives.json) e [13/16](../reports/paper-replication/three-extensions.json) |
| MLflow da pesquisa | 24 treinos do controle comum e combinações; 54 treinos da matriz; nas três contribuições, 18 avaliações retrospectivas preservadas e 15 novos treinos com histórico por época | [Matriz final](../reports/paper-replication/matriz-final.md), [avaliações](../reports/paper-replication/mlflow-contribuicoes.json) e [novos treinos](../reports/paper-replication/mlflow-contribuicoes-ao-vivo.json) |
| Aquisição simulada, Airflow, API, dashboard e Docker | Verificados de ponta a ponta com evento sintético | [Execução](task-14-compose.md) e [ensaio](../reports/task16/verification.json) |
| Relatório SBC e README com autoria, solução e instruções | PDF final disponível; Google Sites publicado e vinculado no README | [Relatório](../reports/Relatorio_AgeLens_SBC.pdf), [README](../README.md) e [site público](https://sites.google.com/cesar.school/agelens/in%C3%ADcio) |

A comparação ampliada aplica cortes calibrados no UTKFace à avaliação da
CLAP2016 e do FG-NET sem reajuste. Essas bases já foram consultadas ao
longo da exploração. Não substituem uma confirmação em dados nunca vistos;
o teste reservado do UTKFace segue fechado. Os comprovantes anteriores são do R0;
a demonstração interativa atual usa o combinado.

## Antes de enviar

- [ ] Fazer commit e push das alterações finais e conferir que o PDF atualizado,
  a apresentação, Dockerfile.api, compose.yaml e as evidências abriram no GitHub.
- [x] Publicar o Google Sites e inserir seu endereço público no README.
- [ ] Combinar com o professor como executar o modelo em uma instalação nova,
  pois o checkpoint combinado e os pesos não vão no Git. Use o
  [preparo documentado](task-14-compose.md#preparo-inicial) e transferência
  privada autorizada quando necessária. Com a cópia recebida, rode
  `python tools/install_demo_checkpoint.py "caminho/head.pt"` na raiz do clone.
  O instalador confere o SHA-256 e não sobrescreve um arquivo divergente. Não inclua dados, credenciais,
  vetores individuais ou pesos na submissão.
- [ ] Para a apresentação de 7 a 10 minutos, manter Docker
  Desktop, dashboard e MLflow prontos para o ensaio.
- [ ] Depois de checar a versão remota, entregar no Classroom **somente**
  o [PDF SBC](../reports/Relatorio_AgeLens_SBC.pdf) e o
  [link do repositório](https://github.com/gantonioo003/agelens-mlops).
  O prazo informado é 11/12/2026 às 23h59, horário de Fortaleza.

A triagem dos arquivos versionados e dos candidatos à publicação não encontrou
pastas privadas nem padrões comuns de token do GitHub ou chave privada. É uma
checagem limitada; revise o diff selecionado antes de commitar. Não houve commit,
push, publicação do site ou submissão externa neste ensaio.
