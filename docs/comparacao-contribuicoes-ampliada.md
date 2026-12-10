# Comparacao ampliada das contribuicoes

**Registro exploratório anterior à seleção final.** Esta comparação investigou a máscara de treino e o R6. As três contribuições da entrega são cinco faixas de idade, idade aparente e cabeças de 13 e 16 anos. Veja os controles e resultados finais no [relatório SBC](../reports/Relatorio_AgeLens_SBC.pdf).

## Antes de treinar

As duas contribuicoes sao comparadas contra o mesmo R4, mudando apenas a
mascara de 15 a 20 anos na cabeca <18 ou acrescentando as duas cabecas de
<13 e <16. Hipoteses: retirar a mascara reduz falsos menores sem diminuir
recall aos 18; acrescentar cabecas melhora o F2 medio de <13 e <16.
Para comparar em um objetivo comum, usar tambem a tarefa <18 nos tres modelos.

- Usar as 9.001 imagens originais de treino mais as imagens elegiveis
  que ficaram fora somente pelo teto de custo. Nao usar grupos ja presentes
  em particoes congeladas para os dados extras. Preservar as alocacoes das
  218 fotos de treino e do painel anterior de 220 fotos; usar um fold
  estratificado por grupos para avaliar o restante e quatro para treino.
- FaRL congelado, mesmos exemplos e ordem de amostragem por semente, mesmos
  hiperparametros, sementes 17, 42 e 2026 e 40 epocas fixas.
- Calibrar em val_calibration para pelo menos 99% de recall por modelo,
  semente e limiar de idade. Medir separadamente na val_select original e
  na avaliacao extra, sem reajustar o corte.
- Reportar F2, recall, falsos menores e falsos adultos. Para distinguir
  qualidade do ranking de transferencia do corte, incluir o F2 diagnostico
  com recall equiparado na propria avaliacao, sem confundi-lo com uma
  validacao de deploy. Reportar media e desvio-padrao pareados.
- As duas avaliacoes sao de desenvolvimento: val_select ja foi inspecionada
  em experimentos anteriores, e a avaliacao extra inclui o painel antigo.
  Nenhum exemplo do teste reservado e usado. Os grupos impedem cruzamento
  de duplicatas conhecidas, mas nao garantem identidades distintas.

Reproduzir da raiz no ambiente GPU:

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.expanded_age_data
& runtime/gpu-env/Scripts/python.exe -B -m tools.compare_age_contributions
```

## Resultados

Entraram as 8.036 fotos elegiveis que ficaram fora do teto: 6.289 no
treino, que chegou a 15.290, e 1.747 na avaliacao extra. A val_select
original tem mais 1.500 fotos; as 1.499 da calibracao permanecem
separadas. As duas avaliacoes incluem 24 fotos de 19 anos ao todo.

Resultado em <18, media de tres sementes, com corte fixado na calibracao:

| Avaliacao | Modelo | F2 | Recall | Adultos sinalizados incorretamente |
|---|---|---:|---:|---:|
| Extra | R4 | 0,715 | 98,07% | 43,53% |
| Extra | R4 inclui 15 a 20 | 0,792 | 98,48% | 28,66% |
| Extra | R6 | 0,706 | 98,17% | 45,69% |
| Val_select | R4 | 0,718 | 99,14% | 41,95% |
| Val_select | R4 inclui 15 a 20 | 0,795 | 99,26% | 27,64% |
| Val_select | R6 | 0,708 | 99,26% | 44,44% |

Na avaliacao extra, incluir 15 a 20 melhorou o F2 em todas as sementes
(diferenca pareada media +0,077, desvio-padrao amostral 0,048). O recall
nesse conjunto variou de 97,56% a 99,09%; uma das sementes deixou dois
menores a mais passarem que o R4. A queda de falsos menores concentrou-se
nos adultos de 30 anos ou mais (307 para 125 por rodada, em media).
A faixa de 18 a 21 anos continuou dificil e nao melhorou consistentemente.

No diagnostico separado que iguala o recall na avaliacao extra, o F2
de <18 foi 0,666 (R4), 0,774 (R4 inclui 15 a 20) e 0,663 (R6).
O ganho pareado ao incluir as idades foi +0,108 (desvio-padrao 0,025).
Nesse mesmo diagnostico, o F2 medio em <13 e <16 caiu de 0,914 para
0,842 ao acrescentar as duas cabecas. Com corte fixo, a queda media
nesse objetivo foi menor, de 0,882 para 0,878, sem sinal consistente
entre as sementes da avaliacao extra.

Nesta comparação, a mudança da máscara foi uma candidata promissora. Ela não foi escolhida como contribuição final. O teste reservado do UTKFace permaneceu fechado; o estudo ampliado avaliou a transferência para o FG-NET.

[Metricas, contagens por idade e resultados por semente](../reports/age-gap/expanded-contributions.json).
