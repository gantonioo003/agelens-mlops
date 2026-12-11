# Fonte do relatório AgeLens

O arquivo agelens.tex usa sbc-template.sty sem modificações, obtido do
[pacote oficial para publicação de artigos da SBC](https://www.sbc.org.br/wp-content/uploads/2024/07/modelosparapublicaodeartigos.zip).
O texto e as figuras usam os relatórios agregados que já estão no repositório.

Para recompilar, use Tectonic ou uma instalação de TeX Live com os pacotes
do modelo. A partir desta pasta, no PowerShell:

~~~powershell
tectonic --outdir .. agelens.tex
~~~

As figuras vetoriais já estão na pasta figures. Para regerá-las, use o
ambiente científico com Matplotlib e rode, na raiz do repositório:

~~~powershell
python -m tools.build_sbc_figures
~~~

Dados-fonte das figuras do relatório: suporte e frequências de treino da
task 04 e arquitetura do Compose verificado na task 14. A tabela das três
contribuições usa os JSONs agregados em [paper-replication](../paper-replication/).
A figura da task 09 é histórica e não faz parte do PDF final. A compilação não
lê imagens do dataset, features individuais ou resultados do teste reservado.

O texto principal distingue calibração própria, transferência e diagnóstico no teste. O arquivo `cortes-apendice.tex` contém os resultados por semente (inclusive no FG-NET) e a comparação das 16 configurações. As fontes são `combined-cutoffs.json`, `cutoff-sources.json`, `full-factorial.json` e `clap-factorial-2026.json` em `reports/paper-replication/`.
