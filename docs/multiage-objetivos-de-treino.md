# MultiAge: quatro objetivos de treino para cinco faixas

Referencia: cinco faixas original, recuperada pelo checksum e reavaliada
nas mesmas particoes. Usar as mesmas 19.402 imagens de treino, sementes
17, 42 e 2026, representacao FaRL, inicializacao, lotes, otimizador e escolha
de epoca por MAE. Em cada variante, somar apenas uma perda com peso 0,25.

1. **Cauda do recall:** ordenar os menores com os escores mais baixos
   (1% no lote, arredondado para cima) acima da metade dos adultos com
   escores mais altos. A escolha e feita pelo escore, nao pela idade
   estar perto de 18. E uma aproximacao de treino, nao garante 99%.
2. **Distancia entre faixas:** penalizar a quantidade esperada de
   fronteiras cruzadas entre a faixa prevista e a correta. Manter a
   perda de faixa original e a coerencia da soma de probabilidades.
3. **Aparencia vs. idade real:** adicionar, somente durante o treino,
   uma tarefa auxiliar de estimar a faixa que a pessoa aparenta ter,
   usando a media dos avaliadores nas 4.112 imagens CLAP2016 de
   treino. A tarefa principal e a avaliacao usam a idade real.
4. **Alvo de F1 de 0,99:** penalizar a diferenca ate o alvo por meio de
   F1 suave no lote (usar probabilidades no lugar de decisoes 0/1).
   Isso e um objetivo de treino, nao uma promessa de resultado.

Medir em tres condicoes distintas:

- Corte definido para recall de pelo menos 99% na calibracao UTKFace
  (1.499 fotos), aplicado sem ajuste nas tres avaliacoes.
- Comparacao diagnostica com recall igualado no UTKFace extra e na
  CLAP2016, sem usar esse corte no FG-NET.
- Corte que maximiza F1 na calibracao UTKFace, aplicado sem ajuste nas
  tres avaliacoes. Em empates exatos de F1, escolher o maior recall.

O FG-NET nao participa de treino ou calibracao. O teste reservado
do UTKFace permanece fechado. As demais particoes ja foram
consultadas em experimentos anteriores, portanto a analise e exploratoria.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_objectives
```

## Resultados

F2 <18 com o corte fixado para recall de 99% na calibracao (medias de
tres sementes):

| Treino | UTKFace extra | CLAP2016 | FG-NET |
|---|---:|---:|---:|
| Cinco faixas original | 0,765 | 0,697 | 0,923 |
| Cauda do recall | 0,782 | 0,756 | 0,927 |
| Distancia entre faixas | 0,765 | 0,698 | 0,923 |
| Idade aparente auxiliar | 0,771 | 0,715 | 0,927 |
| F1 suave com alvo 0,99 | 0,760 | 0,693 | 0,922 |

- **Cauda do recall:** 228 falsos alarmes a menos por rodada na
  CLAP2016, mas tres menores a mais nao identificados. Com recall
  igualado na CLAP2016 e no UTKFace extra, gerou mais falsos alarmes.
- **Distancia:** sem mudanca consistente na pergunta <18.
- **Idade aparente:** 17, 67 e 13 falsos alarmes a menos por rodada em
  UTKFace extra, CLAP2016 e FG-NET, com recall medio nao inferior
  ao original nas tres bases. No FG-NET, encontrou todos os 640
  menores nas tres sementes. Ao igualar recall, o F2 subiu no
  UTKFace extra (0,805 para 0,811) e caiu na CLAP2016 (0,776 para
  0,773). O ganho de corte fixo nao e prova de melhor ordenacao
  geral dos escores.

## Alvo de F1

O melhor F1 de uma rodada na propria calibracao foi 0,9358, abaixo
do alvo de 0,99. Treinar com F1 suave e transferir o corte que
maximizou F1 na calibracao produziu F1 medio de 0,912 no UTKFace
extra, 0,860 na CLAP2016 e 0,904 no FG-NET. Na CLAP2016, esse
criterio deixou escapar cerca de 50 dos 380 menores por rodada:
maximizar F1 nao e equivalente a exigir recall de 99%.

A tarefa auxiliar de idade aparente e a candidata mais interessante
como segunda contribuicao nesta rodada. Ainda precisa de confirmacao
em avaliacao que nao tenha sido consultada durante a exploracao.

[Contagens e metricas por semente](../reports/paper-replication/five-bands-objectives.json).

## Ensaio adicional: F1 de 90%

Repetir o mesmo treino com F1 suave, trocando o alvo de 0,99 por 0,90.
Para isolar o efeito do alvo de treino, aplicar a mesma politica de
corte aos tres modelos: cinco faixas normal, F1 suave com alvo 0,99 e
F1 suave com alvo 0,90. Entre os cortes cujo F1 na calibracao UTKFace
e de pelo menos 0,90, escolher o que identifica mais menores.
Transferir o corte separadamente para as tres avaliacoes, sem reajuste.
O teste reservado permanece fechado.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_f1_90
```

Com esse corte, o treino com alvo 0,90 obteve F1 medio de 90,23% na
calibracao, 87,97% no UTKFace extra, 79,99% na CLAP2016 e 90,66%
no FG-NET. Os recalls externos correspondentes foram 95,02%,
93,42% e 94,79%: em media, 16,3, 25,0 e 33,3 menores nao foram
identificados por rodada, respectivamente.

O FG-NET superou F1 de 90% nas tres sementes, mas UTKFace extra e
CLAP2016 nao atingiram a meta em nenhuma. Aplicando a mesma politica
de corte, o treino com alvo 0,99 obteve F1 medio de 88,59%, 80,63%
e 90,85% nessas tres bases. Portanto, reduzir o alvo do treino a
0,90 nao melhorou o F1 transferido nas bases avaliadas.

[Comparacao de F1 de 90% por semente](../reports/paper-replication/five-bands-f1-90.json).
