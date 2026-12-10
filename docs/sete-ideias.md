# Sete ideias para o AgeLens

## Comparacoes

Usar 19.402 fotos de treino, as sementes 17, 42 e 2026 e o modelo F
local como referencia. Sem abertura do teste reservado UTKFace. O
corte de cada escore para <18 e escolhido na calibracao UTKFace
(1.499 fotos, alvo de recall 99%), depois congelado. Avaliar a
validacao extra UTKFace (1.747), CLAP2016 (1.978) e FG-NET (1.002),
sem agregar bases de prevalencias diferentes em uma unica taxa.
Essas bases ja foram inspecionadas nas comparacoes anteriores e o
novo ensaio continua exploratorio.

1. **Cabecas <13 e <16**: reaproveitar o experimento pareado de tres
   sementes da [comparacao anterior](multiage-tres-contribuicoes.md),
   incluindo resultados nos dois limites novos; mesma base e cortes.
2. **Trocar FaRL**: usar ResNet-18 pre-treinado no ImageNet-1K, com
   512 features normalizadas, a preparacao de imagem oficial dos
   pesos e a mesma parte treinavel do modelo F e protocolo.
3. **Somar palpites <18**: trocar a media das idades pela soma das
   probabilidades de 0 a 17 geradas pelo mesmo modelo, sem novo treino.
   Comparar tambem com a cabeca binaria do mesmo checkpoint.
4. **Duplas perto de 18**: acrescentar uma perda de ordenacao entre
   menores (15 a 17) e adultos (18 a 20) do mesmo lote. O objetivo e
   que o escore de menoridade do primeiro seja maior. Manter o
   mascaramento original das perdas supervisionadas.
5. **Remover fundo**: substituir por cinza os pixels que um segmentador
   leve nao classifica como pessoa fora de uma regiao central protegida.
   Medir o mesmo checkpoint e mesmo corte na foto original e na foto
   mascarada. Nao e recorte facial perfeito: o segmentador pode errar e
   partes de roupa/cabelo e do fundo central podem permanecer.
6. **Estabilidade a compressao**: antes de treinar, fixar 1.536 fotos
   de treino e criar pares JPEG qualidade 20. Incentivar o escore
   <18 na versao comprimida a se aproximar do escore da original de
   forma adicional, sem trocar os lotes principais. Avaliar F2 e
   trocas de decisao entre imagens originais e comprimidas.
7. **Revisao**: quando a idade media indicar <18 mas a cabeca binaria
   discordar, ou vice-versa, encaminhar para revisao. Contar revisoes
   e erros automaticos; revisao nao e acerto e nao recebe F2 diretamente
   comparavel ao sistema que classifica tudo.

Os experimentos 2 a 7 nao alteram o checkpoint de referencia. O peso
das perdas adicionais de 4 e 6 e 0,25, fixado antes da avaliacao.
Para mostrar o efeito de 3 e 4 quando o recall e o mesmo, o diagnostico
na validacao extra tambem reporta F2 com recall igualado la; esse
ajuste nao e encaminhado aos testes.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.prepare_seven_ideas
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_seven_ideas
```

## Resultados verificados

Medias das tres sementes. F2 <18 nas fotos originais, com cortes
definidos antes da avaliacao:

| Escore ou modelo | UTKFace extra | CLAP2016 | FG-NET |
|---|---:|---:|---:|
| FaRL + pergunta <18 (referencia) | 0,696 | 0,621 | 0,916 |
| Mesmo modelo, idade media | 0,748 | 0,792 | 0,936 |
| Mesmo modelo, soma dos palpites 0 a 17 | 0,757 | 0,709 | 0,924 |
| ResNet-18 + pergunta <18 | 0,598 | 0,556 | 0,903 |
| FaRL + treino com duplas | 0,782 | 0,710 | 0,918 |
| FaRL + treino com consistencia JPEG | 0,707 | 0,636 | 0,918 |

- **13 e 16:** no corte fixo, o F2 medio nesses dois limites baixou
  de 0,850 para 0,735 na CLAP2016 e subiu de 0,915 para 0,932 no
  FG-NET. Sem ganho que se mantenha nas duas bases.
- **ResNet-18:** pior nas tres bases frente ao FaRL nessa comparacao;
  isso vale para estes pesos publicos, nao para todo outro extrator.
- **Palpites:** no UTKFace extra, 25 adultos a menos por rodada e
  mesmo recall (99,70%) em relacao a idade media. Na CLAP2016 e no
  FG-NET, a soma teve mais recall que a media, mas tantos falsos
  alarmes a mais que o F2 baixou.
- **Duplas:** maior ganho de F2 entre as mudancas de treino com corte
  fixo. Na CLAP2016, falsos menores cairam de 1.161 para 744 em media,
  mas o recall caiu de 100% para 98,68%. Na faixa real de 18 a 21, os
  falsos menores na CLAP2016 passaram de 132 para 122 entre 137 fotos.
  Na validacao extra, ao igualar o recall em 99,09%, o F2 das duplas
  foi 0,791 contra 0,816 da referencia. Portanto, o ganho de F2 com
  corte fixo nao demonstra melhor separacao ao mesmo recall.
- **Fundo:** o F2 caiu de 0,621 para 0,609 na CLAP2016 e mudou de
  0,916 para 0,917 no FG-NET. A mascara removeu em media 33,4% e
  19,4% da area respectivamente.
- **Comprimir:** a regra reduziu trocas de resposta entre as versoes
  originais e JPEG (CLAP2016: 238 para 202; FG-NET: 61 para 43),
  mas piorou o F2 das fotos comprimidas (CLAP2016: 0,658 para 0,648;
  FG-NET: 0,923 para 0,919). Nas fotos originais, o F2 subiu um pouco
  e o recall nao caiu nas tres bases.
- **Revisao:** encaminhou 41,0% do UTKFace extra, 58,4% da CLAP2016 e
  33,0% do FG-NET. Na CLAP2016 evitou muitas decisoes automaticas erradas,
  mas tambem encaminhou em media 50 menores entre as cerca de 1.155
  fotos para revisao. Nao sabemos o desfecho dessas fotos.

Nenhuma das sete ideias demonstrou ganho geral de identificacao
para o objetivo de pelo menos 99% de recall nas diferentes bases.
Os efeitos uteis foram especificos: votos no UTKFace, treinamento
com JPEG para estabilidade, e duplas quando se aceita a troca
entre falso adulto e falso menor.

[Metricas por semente, previsoes agregadas e contagens](../reports/paper-replication/seven-ideas.json).
