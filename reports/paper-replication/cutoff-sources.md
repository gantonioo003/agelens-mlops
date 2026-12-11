# Menores de 18: corte por base ou média dos cortes?

Os mesmos pesos foram reaproveitados nas sementes 17, 42 e 2026. Cada corte busca recall de pelo menos 99% na partição em que é escolhido. A média é aritmética, calculada **por modelo e por semente**, antes de classificar: não é uma média das métricas nem das saídas dos dois modelos.

## Teste principal: calibração e avaliação com fotos distintas

Calibração: UTKFace, 1.499 fotos (270 menores); CLAP2016, 1.500 fotos da validação oficial (299 menores). A validação CLAP já serviu para selecionar checkpoints; não é o teste oficial. Avaliação: UTKFace extra, 1.747 fotos (328 menores); CLAP2016, 1.978 fotos do teste oficial (380 menores). O teste reservado original do UTKFace não foi utilizado.

| Corte | Avaliação | Só idade: F₂ ± DP | Recall | Adultos sinalizados | Quatro perguntas: F₂ ± DP | Recall | Adultos sinalizados |
|---|---|---:|---:|---:|---:|---:|---:|
| UTKFace | UTKFace extra | 0,7367 ± 0,0145 | 99,59% | 579,0 | 0,7411 ± 0,0118 | 99,70% | 567,7 |
| CLAP (validação) | UTKFace extra | 0,6842 ± 0,0147 | 99,70% | 751,3 | 0,8158 ± 0,0191 | 98,88% | 352,3 |
| Média UTK + CLAP (validação) | UTKFace extra | 0,7088 ± 0,0098 | 99,70% | 668,0 | 0,7886 ± 0,0155 | 99,39% | 429,7 |
| UTKFace | CLAP2016 | 0,7809 ± 0,0065 | 98,25% | 497,3 | 0,6687 ± 0,0121 | 100,00% | 942,0 |
| CLAP (validação) | CLAP2016 | 0,7260 ± 0,0189 | 99,12% | 698,7 | 0,7511 ± 0,0209 | 99,30% | 616,0 |
| Média UTK + CLAP (validação) | CLAP2016 | 0,7542 ± 0,0124 | 98,68% | 591,7 | 0,7181 ± 0,0162 | 99,74% | 740,7 |

## Quais foram as réguas?

Valores abaixo são médias descritivas das três sementes. No modelo só idade, sinaliza-se quando a idade estimada é **menor ou igual** ao corte operacional; o alvo verdadeiro continua sendo idade real abaixo de 18. No de quatro perguntas, sinaliza-se quando a pontuação é **maior ou igual** ao corte; a pontuação foi multiplicada por 100 para facilitar a leitura e não é uma idade.

| Origem | Só idade (anos estimados) | Quatro perguntas (pontos de 0 a 100) |
|---|---:|---:|
| UTKFace | 30,14 | 1,64 |
| CLAP (validação) | 34,19 | 4,11 |
| Média UTK + CLAP (validação) | 32,17 | 2,87 |
| CLAP (teste; diagnóstico) | 34,42 | 5,02 |
| Média UTK + CLAP (teste; diagnóstico) | 32,28 | 3,33 |

## Diagnóstico: usando exatamente o corte CLAP da análise anterior

Aqui as 1.978 fotos da CLAP participam da escolha do corte CLAP. Portanto, tanto o resultado direto quanto o da média nessa base são **descritivos**, não um teste independente. O corte UTK é idêntico ao da tabela principal.

| Corte | Avaliação | Só idade: F₂ ± DP | Recall | Adultos sinalizados | Quatro perguntas: F₂ ± DP | Recall | Adultos sinalizados |
|---|---|---:|---:|---:|---:|---:|---:|
| CLAP (teste; diagnóstico) | UTKFace extra | 0,6823 ± 0,0053 | 99,70% | 757,3 | 0,8318 ± 0,0231 | 98,68% | 311,0 |
| Média UTK + CLAP (teste; diagnóstico) | UTKFace extra | 0,7059 ± 0,0051 | 99,70% | 677,3 | 0,8009 ± 0,0187 | 99,29% | 396,3 |
| CLAP (teste; diagnóstico) | CLAP2016 | 0,7233 ± 0,0095 | 99,21% | 709,3 | 0,7717 ± 0,0243 | 99,21% | 547,3 |
| Média UTK + CLAP (teste; diagnóstico) | CLAP2016 | 0,7522 ± 0,0060 | 98,77% | 599,7 | 0,7325 ± 0,0203 | 99,65% | 687,3 |

Variação entre três sementes não mede a incerteza em uma população nova. As bases avaliadas já foram consultadas antes. [Resultados por semente e contagens](cutoff-sources.json).

## Transferência para o FG-NET

640 menores em 1.002 fotos. Médias das sementes 17, 42 e 2026; nenhuma foto do FG-NET usada na calibração.

| Origem | Só idade: F₂ / recall | D: F₂ / recall |
|---|---:|---:|
| Validação UTKFace | 0,9349 / 98,96% | 0,9239 / 100,00% |
| Validação CLAP | 0,9283 / 99,32% | 0,9345 / 98,80% |
| Média dos dois cortes | 0,9318 / 99,22% | 0,9312 / 99,43% |

As doze comparações por semente que incluem o combinado (faixas, aparente e 13/16) estão em [combined-cutoffs.json](combined-cutoffs.json). O combinado não foi avaliado no FG-NET sob os três cortes nessa tabela.
