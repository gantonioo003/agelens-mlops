# MultiAge: comparação com a receita do artigo

Ensaio adicional no UTKFace. Não substitui os experimentos R0/R4/R6 originais
nem altera a seleção do modelo servido na demo.

## O que foi reproduzido

- O [artigo, tabelas 6 e 7](https://arxiv.org/html/2506.10689v2#S5.SS4),
  compara a referência de idade com MLP de pesos compartilhados (WS), sem
  reamostragem, ao modelo F: MLP de duas camadas independentes com gargalo 256,
  quatro cabeças, reamostragem etária e exclusão de idades próximas ao corte
  na perda binária. O modelo F reportado na tabela 7 não usa o efeito focal
  (gama zero) nem destaca a classe minoritária pela perda.
- O ensaio implementa a arquitetura WS da equação 1 e a independente da
  equação 2 com o mesmo cache FaRL congelado do projeto. Para as cabeças,
  usa entropia cruzada binária, a lacuna relativa da equação 9 e média no
  lote após mascaramento. Acrescenta um controle de idade apenas com o mesmo
  MLP independente e a mesma reamostragem do modelo multitarefa para isolar
  o efeito de adicionar as cabeças.
- A [versão pública do código](https://gitlab.com/gvis-lab/MultiAge/-/tree/22618dd3e9f8b2ecbc8ce421af6ef04a5181b1f5)
  forneceu a suavização de 10 na reamostragem e a configuração de referência
  com Adam, taxa 0,0001, lotes de 100 e 20 épocas. Essa configuração pública
  é de uma variante de 18 anos, não a configuração integral de quatro
  cabeças do modelo F. Mantivemos o peso por cabeça e a seleção da época pelo
  MAE de validação do AgeLens; não alegamos identidade de implementação.
- O artigo define o ponto de comparação com falso adulto próximo a 1% no
  ASORES-39k. Em nossa partição de diagnóstico, aplicamos a mesma ideia:
  encontrar, para cada modelo e corte, o maior limiar de escore que ainda
  atinge recall de pelo menos 99%, preservando empates, e calcular o F₂ nesse
  ponto. O recall empírico pode ficar um pouco acima por causa da amostra finita.

## Limites da comparação

Não temos aqui as mesmas bases, recortes, volumes de treino ou os conjuntos
ASORES-39k e ASWIFT-20k dos autores. A avaliação local usa 9.001 exemplos de
treino do UTKFace, 1.500 para escolher a época e 1.499 para medir o ponto de
alto recall. Os escores são lidos só nesse conjunto já usado para calibração
da demo. A escolha e a medição de corte na mesma partição são diagnósticas,
não uma estimativa independente do desempenho operacional. Nenhuma linha do
teste de 3.000 exemplos foi materializada. Foram mantidos os vetores FaRL
locais, já normalizados, sem refazer a preparação de imagem dos autores.

WS sem balanceamento versus multitarefa muda arquitetura, amostragem e
cabeças. Só a comparação com o controle independente balanceado ajuda
a isolar a última mudança, e apenas neste recorte.

## Resultado observado

F₂ médio com alvo de recall de 99%, nas três sementes, em val_calibration:

| Modelo | <12 | <15 | <18 (média ± DP) | <21 |
| --- | ---: | ---: | ---: | ---: |
| Só idade, WS, sem balancear | 0,9213 | 0,9153 | 0,7340 ± 0,0368 | 0,7479 |
| Só idade, independente, balanceado | 0,9347 | 0,9475 | 0,7823 ± 0,0028 | 0,7476 |
| Idade + 4 cabeças, independente, balanceado | 0,9067 | 0,9547 | 0,7129 ± 0,0068 | 0,7696 |

Em <18, as três variantes detectaram 268 dos 270 menores em cada semente
(99,26%). A versão com quatro cabeças marcou em média 43,26% dos adultos
como menores, contra 29,70% no controle de mesma arquitetura e amostragem.
O delta de F₂ pareado contra esse controle foi -0,0693 (DP 0,0066) e foi
negativo nas três sementes. Contra a referência WS, o delta médio foi
-0,0210 (DP 0,0424) e o sinal não foi o mesmo nas três sementes.

O artigo reportou 0,801 → 0,857 no ASORES-39k; no nosso recorte não se
repetiu a melhora média em <18. Isso não demonstra que o modelo oficial é
pior no benchmark original. O resultado isola o efeito das cabeças
somente na comparação local controlada. Foram conferidos os 36 pontos
reportados: contagens somam 1.499 por avaliação, recall atinge o alvo, e
o F₂ confere com as contagens.

## Reexecutar

Na raiz do projeto, com o cache local aprovado:

~~~powershell
$env:PYTHONPATH = Join-Path $PWD src
.\runtime\gpu-env\Scripts\python.exe -m tools.compare_multiage_paper --device cuda
~~~

O [resultado agregado](../reports/paper-replication/utkface-diagnostic.json)
guarda as médias e desvios entre as sementes 17, 42 e 2026, além das
contagens agregadas para cada corte. Nenhum dado individual ou peso é exportado.
