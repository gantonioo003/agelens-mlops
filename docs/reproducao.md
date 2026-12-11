# Reprodução dos experimentos

Os comandos abaixo partem da raiz do clone. Para executar apenas a demonstração, consulte o [README](../README.md#como-rodar-a-demonstração).

## Contribuições isoladas e combinadas: corte fixado no UTKFace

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

[Resultados das oito configurações por semente](../reports/paper-replication/common-control.json) · [Referência só idade](../reports/paper-replication/age-only-fixed.json)

Os cortes das contribuições foram fixados na calibração do UTKFace com alvo de recall de pelo menos 99%, sem reajuste nas bases de avaliação. O teste reservado original do UTKFace não foi usado. O protótipo não comprova a idade de uma pessoa e não deve ser usado para controle de acesso.

## Reproduzir e conferir a pesquisa

| Material | Conteúdo |
| --- | --- |
| [Dados e condições de uso](data-sources.md) | Origem das bases e dos pesos. Só o checkpoint combinado é distribuído; fotos, representações individuais, outros pesos e credenciais ficam fora do Git. |
| [Notebook de EDA](../notebooks/04_auditoria_eda.ipynb) e [protocolo](../configs/protocol-v1.json) | Limpeza, oito visualizações interpretadas e partições congeladas. |
| [Extração FaRL](task-05-features-farl.md) e [comparação inicial](task-07-comparacao.md) | Ambiente GPU, features congeladas, baseline da mediana e comparação entre KNN, Random Forest e MLP. |
| [Matriz suplementar](../reports/paper-replication/matriz-final.md) | 18 configurações com três sementes; seis configurações que exigiam CACD2000 não foram executadas. |
| [MLflow: avaliações retrospectivas](../reports/paper-replication/mlflow-contribuicoes.json) e [treinos rastreados desde o início](../reports/paper-replication/mlflow-contribuicoes-ao-vivo.json) | 18 registros retrospectivos preservados e 15 treinos com MAE de seleção por época, métricas finais e checkpoints. |

Para preparar o ambiente científico no Windows, use Python 3.12. Leia as condições dos ativos antes de baixá-los:

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python
.\.venv\Scripts\python.exe -m scripts.prepare_assets --accept-research-terms
.\.venv\Scripts\python.exe -m scripts.check_assets
.\.venv\Scripts\python.exe -m scripts.verify_backbone
~~~

Para repetir as contribuições, siga as instruções de [extração FaRL](task-05-features-farl.md) e de [preparo das bases ampliadas](bases-de-dados.md). Use `tools.expanded_age_data` para o recorte adicional do UTKFace e `tools.prepare_multiage_features` para a CLAP2016 e o FG-NET. Com as features prontas, o MLflow local ativo e os runs retrospectivos disponíveis, execute no ambiente GPU:

~~~powershell
.\runtime\gpu-env\Scripts\python.exe -X utf8 -m tools.track_live_contributions
~~~
