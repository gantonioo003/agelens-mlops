# MultiAge: coerencia entre as respostas

Hipotese: penalizar inversoes entre escores de idade pode reduzir
decisoes contraditorias sem piorar a deteccao de menores de 18.
Por exemplo, se a resposta para <18 e positiva, <21 tambem deveria ser.

A referencia e o modelo F da comparacao anterior. Nas duas versoes,
usar as mesmas quatro perguntas, lacunas etarias, 19.402 fotos de treino,
inicializacao por semente, dados de selecao, FaRL congelado, reamostragem
e hiperparametros. Manter as sementes 17, 42 e 2026. A unica mudanca
e somar a perda `0,25 * media(max(p_<T - p_<T_seguinte, 0))`.
Esse peso e fixo, sem busca nos conjuntos avaliados.

Calibrar cada pergunta separadamente nas 1.499 fotos de calibracao
UTKFace usando o alvo de 99% de recall. Aplicar sem ajuste na validacao
extra UTKFace (1.747), na CLAP2016 (1.978) e no FG-NET (1.002).
Nenhuma foto do teste reservado UTKFace entra no experimento.

Medir separadamente dois tipos de inversao: escore de uma idade menor
acima do escore de uma idade maior por mais de um ponto percentual, e
respostas finais de sim/nao que se contradizem. A segunda pode continuar
ocorrendo mesmo com escores coerentes, pois os cortes de cada pergunta
sao calibrados separadamente. Medir ainda F2, recall e falsos alarmes
para <18. O F2 com recall igualado na propria base e apenas diagnostico,
nao substitui a avaliacao com corte congelado.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_consistency
```

## Resultado

Medias de tres sementes. Os casos de conflito incluem qualquer inversao
entre duas perguntas consecutivas.

| Base | Escores invertidos (antes/depois) | Respostas contraditorias (antes/depois) | F2 <18 com corte fixo (antes/depois) |
|---|---:|---:|---:|
| UTKFace, validacao extra | 2,58% / 1,91% | 4,88% / 5,02% | 0,6956 / 0,6948 |
| CLAP2016, teste | 2,19% / 1,48% | 6,85% / 6,50% | 0,6207 / 0,6205 |
| FG-NET, teste externo | 0,60% / 0,53% | 0,73% / 0,67% | 0,9155 / 0,9152 |

Na validacao extra, as contradicoes finais ficaram em 66, 89 e 101
fotos para o controle e 73, 89 e 101 com a regra; a grande maioria
foi entre <18 e <21. O recall de <18 permaneceu em 100% nos tres
grupos com o corte fixo. Isso nao significa 100% de acerto: na
validacao extra, mais de metade dos adultos foi sinalizada por engano
com esse corte. No diagnostico com recall igualado nessa validacao,
o F2 <18 permaneceu praticamente igual (0,8164 / 0,8156).

Conclusao: a regra de treino deixou os escores mais ordenados, mas
nao resolveu as contradicoes apos aplicar os cortes separados nem
gerou ganho relevante em <18. Um proximo experimento distinto seria
calibrar ou corrigir as decisoes em conjunto, medindo o impacto sobre
cada faixa de idade.

[Contagens e metricas por semente](../reports/paper-replication/consistency.json).
