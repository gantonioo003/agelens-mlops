# MultiAge: cabeças de 13 e 16 e outros ensaios exploratórios

O experimento de adicionar cabeças de 13 e 16 foi incluído no
[relatório final](../reports/Relatorio_AgeLens_SBC.pdf). Os outros
dois ensaios desta página ficam como histórico de pesquisa.

Comparacao pareada em relacao ao modelo F local, com idade numerica e
quatro perguntas (<12, <15, <18, <21). Para o controle, restaurar os tres
checkpoints anteriores pelo SHA-256 e reproduzir as metricas originais.

| Experimento | Hipotese e intervencao |
|---|---|
| Idade + 6 perguntas | Adicionar <13 e <16 pode melhorar o F2 medio desses dois limites. A mascara etaria permanece para todas as perguntas. |
| Manter quatro e incluir 15 a 20 na pergunta <18 | Ensinar <18 com os exemplos antes ignorados pode reduzir alarmes falsos a recall semelhante. Apenas a mascara de <18 e retirada. |
| Idade + 14 perguntas | Uma pergunta para cada inteiro de 12 a 25 pode melhorar o F2 medio nesses limites. Todas conservam a mascara etaria. |

Empregar as mesmas 19.402 fotos de treino (UTKFace + CLAP2016), 3.000 de
selecao por MAE, features FaRL congeladas, Adam, lotes de 100, 20 epocas e
sementes 17, 42 e 2026 da [comparacao anterior](multiage-tres-abordagens.md).
Para nao aumentar automaticamente a influencia da parte binaria na perda,
manter peso total de 1, dividido igualmente entre as perguntas. Na variante
de 15 a 20 nao duplicar dados, mudar lotes ou adicionar epocas: essas fotos
apenas passam a contribuir com peso normal na cabeca <18.

Avaliar os 14 limites para todos os modelos, usando a estimativa numerica
quando nao houver uma cabeca dedicada. Reportar duas leituras:

- Procedimento diagnostico do artigo: fixar o corte para recall de pelo
  menos 99% na CLAP2016 e usar o mesmo corte no FG-NET.
- Corte anterior ao teste: fixar o corte nas 1.499 fotos de calibracao do
  UTKFace e aplicar sem ajuste na CLAP2016 (1.978) e no FG-NET (1.002).

Relatar F2, recall, falsos alarmes, variacao entre sementes e erros na faixa
de 18 a 21 para a decisao <18. CLAP2016 e FG-NET ja foram usadas para a
comparacao anterior; este ensaio e exploratorio. FG-NET nao entra no
treino ou na calibracao. O teste reservado do UTKFace segue intocado.

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& runtime/gpu-env/Scripts/python.exe -B -m tools.run_multiage_extensions
```

## Resultados

No treino, 1.343 das 19.402 fotos tem idade de 15 a 20 anos. A tabela
mostra a media das tres sementes. O corte foi ajustado na CLAP2016, onde
todas as variantes alcancaram recall de 99,21% para <18, e transferido
sem alteracao ao FG-NET.

| Variante | F2 <18 CLAP2016 | F2 <18 FG-NET | Recall <18 FG-NET | F2 medio <13/<16 CLAP2016 | F2 medio <12 a <25 CLAP2016 |
|---|---:|---:|---:|---:|---:|
| F original | 0,7272 | 0,9292 | 99,06% | 0,7186 | 0,7328 |
| Adicionar <13/<16 | 0,7273 | 0,9283 | 99,01% | 0,6120 | 0,7183 |
| Incluir 15 a 20 na pergunta <18 | 0,7503 | 0,9340 | 99,64% | 0,7145 | 0,7341 |
| Adicionar todas de <12 a <25 | 0,7395 | 0,9315 | 98,91% | 0,6188 | 0,7051 |

- Incluir 15 a 20 elevou o F2 de <18 nas tres sementes em ambas
  as bases. Na CLAP2016, a taxa de adultos sinalizados por engano
  caiu de 43,49% para 38,53% (cerca de 79 fotos por rodada). Na faixa
  especifica de 18 a 21, os erros cairam apenas de 120,7 para 119,7
  em media na CLAP2016 e subiram de 89,7 para 93,3 no FG-NET.
- Adicionar <13 e <16 nao melhorou <18 frente ao F. A media de F2
  para os dois limites novos caiu de 0,7186 para 0,6120 na CLAP2016
  e subiu de 0,8931 para 0,9027 no FG-NET.
- Fazer todas as perguntas melhorou um pouco <18, mas a media
  nos 14 limites caiu de 0,7328 para 0,7051 na CLAP2016 e ficou
  quase estavel no FG-NET (0,9315 para 0,9328).

Com corte definido antes do teste, na calibracao UTKFace, incluir as
idades elevou o F2 de <18 de 0,6207 para 0,6401 na CLAP2016 e o manteve
praticamente igual no FG-NET (0,9155 para 0,9153). As outras duas mudancas
tambem nao melhoraram o F2 de <18 de forma consistente nesse procedimento.

A remocao da mascara em <18 e a contribuicao mais promissora das tres
partindo do modelo F. Nao significa que seja a melhor arquitetura geral:
o modelo D da comparacao anterior, com outra arquitetura e sem lacuna
nas quatro perguntas, obteve F2 de 0,7717 na CLAP2016 no diagnostico.

[Contagens, metricas por idade e variacao por semente](../reports/paper-replication/three-extensions.json).
