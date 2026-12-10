# MultiAge: reduzir a dependencia da origem das fotos

Hipotese: se a representacao das cinco faixas mantiver menos pistas da
base de origem, pode classificar melhor em um conjunto externo com o
corte definido antes do teste. A comparacao e pareada nas sementes
17, 42 e 2026, com checkpoint original verificado por SHA-256.

A referencia e o modelo de cinco faixas normal. A variante acrescenta
uma tarefa auxiliar de identificar UTKFace ou CLAP2016. Em cada lote,
oferecemos 24 pares auxiliares cuja idade real coincide. O classificador
recebe a faixa e aprende a identificar a origem; o gradiente invertido
de peso 0,20 incentiva o MLP compartilhado a dificultar essa tarefa.
O FaRL permanece congelado e a cabeca auxiliar nao e usada na inferencia.
Os lotes supervisionados e demais configuracoes continuam os mesmos,
com 19.402 fotos de treino (15.290 UTKFace e 4.112 CLAP2016).

Para checar se sobraram pistas de origem, ajustar separadamente um
classificador linear na representacao congelada de cada checkpoint.
Usar a validacao original UTKFace e CLAP2016 para o ajuste da sonda,
e o UTKFace extra e o teste CLAP2016 para medi-la. Igualar a quantidade
de fotos de cada idade entre as duas origens em ambas as divisoes.
Com esse balanceamento, chutar a origem ao acaso da 50%.

Avaliar a decisao <18 com o corte calibrado no UTKFace (alvo de 99%
de recall) e aplicado ao UTKFace extra, CLAP2016 e FG-NET sem
recalibracao. O FG-NET nunca entra no treino ou na calibracao.
Tambem comparar os dois modelos com recall igualado no UTKFace extra
e na CLAP2016, apenas como diagnostico. O teste reservado UTKFace
continua fechado. A avaliacao e exploratoria, porque as bases de
avaliacao ja foram consultadas nos experimentos anteriores.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_source
```

## Resultados

Medias de tres sementes com corte fixado antes das avaliacoes.

| Base | F2 <18 (antes/depois) | Recall <18 (antes/depois) | Falsos alarmes por rodada (antes/depois) |
|---|---:|---:|---:|
| UTKFace extra | 0,765 / 0,771 | 99,70% / 99,59% | 498,3 / 479,7 |
| CLAP2016 | 0,697 / 0,736 | 99,82% / 99,30% | 822,3 / 667,3 |
| FG-NET | 0,923 / 0,930 | 99,95% / 99,90% | 264,7 / 238,0 |

No FG-NET, falsos alarmes diminuiam em 29, 38 e 13 fotos,
respectivamente, sem reajustar o corte. Houve um menor a mais
nao identificado na segunda semente; nas demais, o numero nao mudou.
Na CLAP2016, cada rodada deixou passar dois menores a mais.
Com recall igualado na CLAP2016, o F2 caiu de 0,776 para 0,766;
no UTKFace extra, mudou de 0,805 para 0,808.

Na sonda independente (2.196 exemplos de ajuste, 2.884 de avaliacao),
o acerto na origem nao caiu: **97,76% para 98,16%**. A hipotese de
remover pistas de origem nao foi confirmada com esse peso e esse
treino. O ganho com corte fixo no FG-NET deve ser descrito como uma
melhora de F2 acompanhada de uma pequena perda de recall, sem
atribui-lo a invariancia de origem.

[Resultados e contagens por semente](../reports/paper-replication/five-bands-source.json).
