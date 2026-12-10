# MultiAge: cinco faixas em vez de quatro perguntas

Hipotese: um unico classificador de faixas pode reduzir os falsos
alarmes em <18 no mesmo recall, mantendo a ordem logica dos escores.
A comparacao usa o modelo D local (quatro perguntas sem lacuna),
pois ele e a referencia originalmente treinada com todas as idades
em todas as perguntas.

Em vez de quatro perdas binarias, treinar uma unica saida que escolhe
entre 0--11, 12--14, 15--17, 18--20 e 21+. Manter o estimador de idade
numerica, o encoder FaRL congelado, a parte compartilhada do MLP, o
peso total da perda adicional, as 19.402 fotos de treino, a ordem de
amostragem, a selecao por MAE, Adam e 20 epocas. Sementes 17, 42 e 2026.
O escore <18 e a soma das probabilidades das tres primeiras faixas.
Comparar os mesmos modelos com cortes calibrados em 1.499 fotos do
UTKFace (alvo de 99% de recall), fixados antes da avaliacao.

No UTKFace extra e na CLAP2016, calcular tambem o diagnostico de F2
ao equiparar o recall na propria particao. Esse diagnostico permite
comparar a ordenacao dos escores; nao e avaliacao de um corte
independente. No FG-NET aplicar apenas o corte fixo do UTKFace.
O teste reservado do UTKFace nao entra no experimento.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_bands
```

## Resultados

Medias de tres sementes. F2 abaixo de 18 e contagem media de
adultos marcados por engano com o corte congelado:

| Base | F2 quatro perguntas | F2 cinco faixas | Falsos alarmes, antes/depois | Recall, antes/depois |
|---|---:|---:|---:|---:|
| UTKFace extra | 0,741 | 0,765 | 568 / 498 | 99,70% / 99,70% |
| CLAP2016 | 0,669 | 0,697 | 942 / 822 | 100% / 99,82% |
| FG-NET | 0,924 | 0,923 | 264 / 265 | 100% / 99,95% |

No UTKFace extra, com recall igualado em 99,09%, as cinco faixas
produziram em media 29 falsos alarmes adicionais (F2 0,816 para 0,805,
queda nas tres sementes). Na CLAP2016, com recall igualado em 99,21%,
houve 14 falsos alarmes a menos em media (F2 0,772 para 0,776, melhora
em duas sementes). Nao houve ganho consistente ao mesmo recall.

O novo modelo teve zero inversoes de escores nas tres bases nas tres
sementes. O controle teve em media 785, 498 e 100 fotos com pelo menos
uma inversao, respectivamente (considerada diferenca acima de 1e-6).
Isso demonstra a coerencia dos escores por construcao, nao um aumento
geral da acuracia. Se limiares distintos forem usados para cada
pergunta, a coerencia dos escores nao garante a coerencia das decisoes.

[Contagens e variacao por semente](../reports/paper-replication/five-bands.json).
