# MultiAge: as tres abordagens em bases disponiveis

Reproducao reduzida das [tabelas 6 e 7 do artigo](https://arxiv.org/html/2506.10689v2#S5.SS4).
Nao substitui as corridas anteriores nem altera a selecao do modelo servido.

| Variante | Saidas | Arquitetura e mascara |
|---|---|---|
| So idade | Idade numerica, usada como escore para cada limite | WS, Eq. 1; linha sem CACD e com reamostragem da Tabela 6 |
| Idade + <18 | Idade numerica e uma cabeca <18 | WS sem lacuna; modelo C |
| Idade + quatro | Idade numerica e cabecas <12, <15, <18 e <21 | WS sem lacuna; modelo D |
| Modelo F | Mesmas cinco saidas do modelo D | IND com gargalo 256, Eq. 2, lacuna relativa Eq. 9, sem efeito focal ou reponderacao de classe |

Para as tres primeiras variacoes, fixar arquitetura e reamostragem como nas
linhas sem CACD da Tabela 6, mudando as cabecas. Em F, a arquitetura e a
lacuna mudam junto; seu efeito nao pode ser atribuido somente as cabecas.
D e F usam a cabeca <18 para decidir <18. C usa idade numerica nos outros
limiares, nos quais nao tem uma cabeca dedicada.

## Dados e avaliacao

- Treino: 15.290 fotos UTKFace + 4.112 CLAP2016 (uma duplicata exata do
  teste CLAP2016 removida do treino). Selecao por menor MAE da idade:
  val_select UTKFace (1.500) + validacao oficial CLAP2016 (1.500).
- FaRL ep16 congelado (512 dimensoes), idade numerica por expectativa
  do softmax, Adam 0,0001, lote 100, 20 epocas e sementes 17, 42 e 2026.
  Reamostragem etaria com suavizacao 10, conforme codigo publico adjacente.
  As variantes com cabecas somam BCE por cabeca, com media no lote apos o
  mascaramento e peso local 0,25 por cabeca.
- Procedimento similar ao artigo: calibrar para recall de pelo menos 99%
  no teste CLAP2016 (1.978), uso diagnostico do mesmo conjunto para medir
  F2, e aplicar esses cortes no FG-NET (1.002) sem ajuste. CLAP2016 e
  FG-NET nao sao os benchmarks ASORES-39k e ASWIFT-20k.
- Procedimento independente adicional: congelar o corte em 1.499 fotos
  de calibracao do UTKFace e avaliar o mesmo corte nos dois testes, sem
  escolher modelos ou epocas a partir desses testes.
- FG-NET entra apenas no teste externo. O teste reservado UTKFace (3.000)
  nao foi usado. Manter os dois testes externos separados nas tabelas.

## Limites

A receita foi reproduzida em escala reduzida, nao os numeros originais:
faltam as demais bases e os splits dos autores. Trabalhamos com a copia
UTKFace ja auditada, os recortes oficiais CLAP2016 e o alinhamento local
do FG-NET com os seus 68 pontos. As features congeladas usam uma vista
por foto; nao reproduzem o recorte e a augmentacao dinamica do artigo.
Os pesos exatos da perda, o criterio de checkpoint e o conjunto completo
de hiperparametros de C/D/F nao foram publicados juntos; o codigo publico
de referencia foi inspecionado no commit
[`22618dd`](https://gitlab.com/gvis-lab/MultiAge/-/tree/22618dd3e9f8b2ecbc8ce421af6ef04a5181b1f5).
Nenhuma identidade exclusiva entre fontes foi comprovada.

## Resultados para menores de 18

Medias de tres sementes. No primeiro bloco, o corte e ajustado no
proprio teste CLAP2016 e transferido sem mudanca ao FG-NET.

| Variante | F2 CLAP2016 (DP) | F2 FG-NET (DP) | Recall FG-NET |
|---|---:|---:|---:|
| So idade | 0,7233 (0,0095) | 0,9276 (0,0007) | 99,32% |
| Idade + <18 | 0,7688 (0,0121) | 0,9346 (0,0033) | 98,33% |
| Idade + quatro (D) | 0,7717 (0,0243) | 0,9350 (0,0014) | 98,33% |
| Modelo F | 0,7273 (0,0034) | 0,9292 (0,0035) | 99,06% |

Na CLAP2016, todas as variantes detectaram 377 de 380 menores; a taxa
de adultos erroneamente sinalizados foi 44,4%, 34,8%, 34,3% e 43,5%,
respectivamente. Uma ou quatro cabecas reduziram falsos alarmes perante
a idade numerica no diagnostico, mas a vantagem de D sobre C foi pequena
e nao se repetiu em todas as sementes. No FG-NET, D e C obtiveram
recall menor que o alvo. O FG-NET tem 640 menores de 18 entre 1.002
fotos, proporcao bem maior que a CLAP2016 (380 de 1.978); nao comparar
valores absolutos de F2 entre essas bases como se tivessem a mesma mistura.

Com o corte definido anteriormente na calibracao do UTKFace:

| Variante | F2 CLAP2016 | Recall CLAP2016 | F2 FG-NET | Recall FG-NET |
|---|---:|---:|---:|---:|
| So idade | 0,7809 | 98,25% | 0,9349 | 98,96% |
| Idade + <18 | 0,6319 | 100% | 0,9187 | 100% |
| Idade + quatro (D) | 0,6687 | 100% | 0,9239 | 100% |
| Modelo F | 0,6207 | 100% | 0,9155 | 100% |

As cabecas com corte fixo produziram mais falsos alarmes, apesar de
encontrarem todos os menores. Na CLAP2016, por exemplo, D sinalizou
58,95% dos adultos, contra 31,12% de so idade. O resultado nao sustenta
que o maior F2 no diagnostico com recalibracao vale para qualquer corte
transferido de outra base.

[Resultados por idade e semente](../reports/paper-replication/three-ways-two-bases.json).
