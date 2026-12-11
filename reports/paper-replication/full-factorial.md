# Menores de 18: comparação das 16 configurações

Todos os modelos estimam a idade. Variamos de forma independente as quatro perguntas (<12, <15, <18, <21), a cabeça de cinco faixas, o objetivo auxiliar de idade aparente e as perguntas <13/<16. Quando há faixas, a decisão de <18 usa a soma das três primeiras probabilidades, inclusive quando o modelo também treina as quatro perguntas. Sem faixas, usa a cabeça <18 quando presente; caso contrário, usa a idade estimada. Não escolhemos a saída depois de olhar os resultados.

São 48 avaliações modelo-semente: 21 treinos novos no experimento MLflow AgeLens-fatorial-completo e 27 avaliações reaproveitadas sob o mesmo protocolo. Sementes 17, 42 e 2026, 19.402 imagens de treino, seleção por MAE e cortes específicos de cada modelo e semente para recall ≥99% nas 1.499 fotos de calibração UTKFace. Nenhum reajuste nos três conjuntos de avaliação. O F₂ abaixo é a média das sementes; a média final dá o mesmo peso às três bases, e o desvio-padrão representa a variação da média entre as sementes. A última coluna é o menor recall médio entre as três bases; não garante o mínimo em cada semente. Avaliação exploratória em bases já consultadas; o teste reservado não foi utilizado.

| Modelo | F₂ UTK extra | F₂ CLAP2016 | F₂ FG-NET | F₂ médio ± DP | Menor recall médio |
|---|---:|---:|---:|---:|---:|
| idade + aparente + 13/16 | 0,7634 | 0,8044 | 0,9380 | 0,8353 ± 0,0016 | 98,07% |
| idade + 13/16 | 0,7567 | 0,7951 | 0,9366 | 0,8295 ± 0,0072 | 98,07% |
| idade + aparente | 0,7380 | 0,7876 | 0,9355 | 0,8204 ± 0,0065 | 98,16% |
| idade | 0,7367 | 0,7809 | 0,9349 | 0,8175 ± 0,0073 | 98,25% |
| idade + faixas + aparente | 0,7712 | 0,7148 | 0,9272 | 0,8044 ± 0,0091 | 99,70% |
| idade + faixas + aparente + 13/16 | 0,7669 | 0,7075 | 0,9272 | 0,8005 ± 0,0105 | 99,70% |
| idade + faixas + 13/16 | 0,7701 | 0,6995 | 0,9255 | 0,7984 ± 0,0025 | 99,65% |
| idade + 4 perguntas + faixas + aparente | 0,7648 | 0,7011 | 0,9260 | 0,7973 ± 0,0014 | 99,59% |
| idade + faixas | 0,7651 | 0,6969 | 0,9232 | 0,7951 ± 0,0076 | 99,70% |
| idade + 4 perguntas + faixas + aparente + 13/16 | 0,7616 | 0,6970 | 0,9255 | 0,7947 ± 0,0033 | 99,59% |
| idade + 4 perguntas + faixas | 0,7616 | 0,6854 | 0,9220 | 0,7897 ± 0,0056 | 99,70% |
| idade + 4 perguntas + aparente + 13/16 | 0,7532 | 0,6868 | 0,9258 | 0,7886 ± 0,0131 | 99,70% |
| idade + 4 perguntas + aparente | 0,7515 | 0,6883 | 0,9247 | 0,7882 ± 0,0136 | 99,70% |
| idade + 4 perguntas + faixas + 13/16 | 0,7589 | 0,6814 | 0,9222 | 0,7875 ± 0,0072 | 99,70% |
| idade + 4 perguntas + 13/16 | 0,7520 | 0,6750 | 0,9237 | 0,7836 ± 0,0247 | 99,74% |
| idade + 4 perguntas | 0,7411 | 0,6687 | 0,9239 | 0,7779 ± 0,0094 | 99,70% |

[Contagens, cortes e resultados por semente](full-factorial.json).
