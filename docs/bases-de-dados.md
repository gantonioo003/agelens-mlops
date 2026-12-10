# Bases do AgeLens

As fotos, arquivos baixados e manifestos com caminhos ficam no armazenamento
privado do projeto e nao devem ser publicados no Git. Os relatorios em
`reports/data-sources/` contem apenas contagens e checksums.

| Base | Organizacao |
|---|---|
| [UTKFace](https://susanqq.github.io/UTKFace/) | Usar a copia recortada ja auditada: 23.708 arquivos, 23.036 elegiveis, 672 excluidos. Manter treino ampliado (15.290), validacao (3.247), calibracao (1.499) e teste reservado (3.000). Os manifestos extras nao substituem os arquivos congelados. |
| [CLAP2016 / APPA-REAL](https://chalearnlap.cvc.uab.es/dataset/26/description/) | Manter as divisoes da distribuicao oficial: treino (4.113), validacao (1.500) e teste (1.978). Usar a idade cronologica dos arquivos `gt_avg_*.csv`. O ZIP inclui originais e recortes correspondentes; contar uma foto por registro e preferir o recorte fornecido. |
| [FG-NET](https://yanweifu.github.io/FG_NET_data/) | As 1.002 fotos de 82 pessoas ficam integralmente no teste externo. Nao incluir no treino, validacao, calibracao ou selecao de parametros. A idade e o identificador de pessoa vem do nome oficial do arquivo. |

Na CLAP2016, um recorte identico aparece no treino e no teste oficial.
O inventario original foi preservado; a lista `clap2016-train_eligible.csv`
exclui a copia de treino e contem 4.112 fotos. Use essa lista para treino.

Antes de combinar bases, auditar duplicatas cruzadas e a qualidade dos
recortes. O checksum de pixels identifica apenas copias exatas; nao prova
separacao por identidade nem descarta copias com recorte diferente.
Organizar os arquivos nao equivale a treinar ou testar um modelo.

Com os arquivos oficiais em `data/raw`, recrie os manifestos a partir da
raiz do repositorio:

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
& .venv/Scripts/python.exe -B -m tools.prepare_external_datasets utkface clap2016 fgnet
```
