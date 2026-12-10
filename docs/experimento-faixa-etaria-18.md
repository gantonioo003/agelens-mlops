# Experimento: faixa de 15 a 20 anos na tarefa <18

## Hipotese

Incluir no treino da cabeca <18 os exemplos de 15 a 20 anos hoje
mascarados pode reduzir a proporcao de adultos sinalizados como menores,
sem aumentar os erros em menores. Reportar efeitos nas duas direcoes,
mesmo quando os objetivos entrarem em conflito.

## Desenho definido antes da execucao

- Dos registros de 15 a 25 anos excluidos apenas pelo teto da auditoria do
  UTKFace, usar no maximo uma foto por grupo de duplicatas e nenhum grupo ja
  selecionado no protocolo original. Embaralhar com semente 42; separar ate
  20 fotos por idade para um painel novo e ate outras 20 para ampliar o treino.
- Treinar as duas variantes com o mesmo treino ampliado, mesma inicializacao,
  ordem de amostragem, FaRL congelado e hiperparametros do R4. Usar 40 epocas
  fixas para ambas, sem selecionar epoca na particao pontuada, e sementes
  17, 42 e 2026. Alterar apenas a mascara da perda da cabeca <18.
- Para cada modelo, escolher o corte em val_calibration com alvo de recall
  de 99% e aplicar sem reajuste em val_select e no painel novo. Reportar F2,
  recall, falsos adultos e falsos menores; no painel balanceado por idade,
  interpretar as taxas como especificas da sua composicao. Comparar erros por
  faixa e variacao das diferencas pareadas entre sementes.
- O painel novo e independente por grupos de duplicatas, nao por identidade
  verificada. Val_select ja foi usada em pesquisas anteriores. O teste
  reservado nao entra em nenhuma etapa deste experimento.
- Este A/B mede o efeito da mascara no treino ampliado, nao o efeito de
  aumentar os dados. Nenhum arquivo da base congelada ou do deploy e alterado.

No ambiente CUDA do projeto, execute da raiz:

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.compare_lt18_gap
```

## Resultados

Foram acrescentadas 218 fotos ao treino (total: 9.219) e separadas outras
220 para o painel novo (20 por idade). Para 19 anos, foram 18 fotos
acrescentadas ao treino e 20 ao painel. A calibracao permaneceu inalterada.

| Particao | Metrica | R4 com mascara | R4 inclui 15 a 20 |
|---|---|---:|---:|
| Val_select (n=1.500) | F2 | 0,764 | 0,813 |
| Val_select | Recall de menores | 98,40% | 98,52% |
| Val_select | Adultos marcados como menores | 32,06% | 23,66% |
| Painel novo (n=220) | F2 | 0,705 | 0,732 |
| Painel novo | Recall de menores | 96,11% | 96,67% |
| Painel novo | Adultos marcados como menores | 69,58% | 61,25% |

O ganho pareado medio de F2 em val_select foi 0,049 (desvio-padrao amostral
0,017) e ocorreu nas tres sementes. O recall alcancou 99,26% na calibracao,
mas nao se manteve em 99% ao aplicar o corte fixo fora dela.

No painel novo, a taxa de falsos menores caiu de 75,4% para 66,7% aos
18--21 anos (80 fotos) e de 80,0% para 73,3% aos 19 anos (20 fotos). Na
val_select, a taxa aos 18--21 subiu de 68,8% para 75,8% (62 fotos); a maior
reducao em numero absoluto foi nos 30+, de 173 para 89 falsos menores
em media (753 fotos). Portanto, o ganho geral nao demonstra melhora
consistente aos 18--21. Os numeros por idade ainda tem amostras pequenas.

Os resultados por semente, limiares fixados e contagens por idade estao em
[`reports/age-gap/lt18-comparison.json`](../reports/age-gap/lt18-comparison.json).
