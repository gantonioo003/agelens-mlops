# Matriz suplementar: MultiAge em escala reduzida

18 configurações × 3 sementes (17, 42 e 2026). O modelo D aparece nas duas tabelas do artigo, mas conta uma vez. Apenas o MLP foi treinado. Nenhuma execução usou o teste reservado UTKFace.

Comparação principal: só idade e idade + quatro cabeças, com reamostragem balanceada. Os demais treinos são suplementares. UTKFace e CLAP2016 entraram no treino; FG-NET apenas na avaliação. Os dados, o pré-processamento e os conjuntos de teste não são idênticos aos do artigo.

A tabela mostra média ± desvio-padrão entre sementes para menores de 18, com o corte escolhido na CLAP2016 e transferido ao FG-NET. O JSON contém também o corte independente, fixado na calibração UTKFace, e os limiares 12, 15 e 21.

| Configuração | F₂ CLAP2016 | Recall CLAP2016 | F₂ FG-NET | Recall FG-NET |
| --- | ---: | ---: | ---: | ---: |
| t6_age_only_balanced | 0.7233 ± 0.0095 | 0.9921 ± 0.0000 | 0.9276 ± 0.0007 | 0.9932 ± 0.0018 |
| t6_age_only_natural | 0.6879 ± 0.0099 | 0.9921 ± 0.0000 | 0.9254 ± 0.0014 | 0.9969 ± 0.0016 |
| t6_age_plus_four_balanced | 0.7717 ± 0.0243 | 0.9921 ± 0.0000 | 0.9350 ± 0.0014 | 0.9833 ± 0.0074 |
| t6_age_plus_four_natural | 0.7819 ± 0.0177 | 0.9921 ± 0.0000 | 0.9368 ± 0.0005 | 0.9891 ± 0.0016 |
| t6_age_plus_18_balanced | 0.7688 ± 0.0121 | 0.9921 ± 0.0000 | 0.9346 ± 0.0033 | 0.9833 ± 0.0050 |
| t6_age_plus_18_natural | 0.8004 ± 0.0153 | 0.9921 ± 0.0000 | 0.9360 ± 0.0029 | 0.9849 ± 0.0074 |
| t7_ws_alpha_eq5 | 0.7582 ± 0.0133 | 0.9921 ± 0.0000 | 0.9342 ± 0.0030 | 0.9948 ± 0.0033 |
| t7_ws_focal | 0.7697 ± 0.0027 | 0.9921 ± 0.0000 | 0.9354 ± 0.0038 | 0.9849 ± 0.0024 |
| t7_ws_gap1 | 0.7716 ± 0.0230 | 0.9921 ± 0.0000 | 0.9332 ± 0.0031 | 0.9797 ± 0.0083 |
| t7_ws_gap2 | 0.7710 ± 0.0237 | 0.9921 ± 0.0000 | 0.9347 ± 0.0027 | 0.9781 ± 0.0068 |
| t7_ws_gap3 | 0.7560 ± 0.0289 | 0.9921 ± 0.0000 | 0.9338 ± 0.0027 | 0.9760 ± 0.0063 |
| t7_ws_shared_rel | 0.7512 ± 0.0333 | 0.9921 ± 0.0000 | 0.9334 ± 0.0027 | 0.9766 ± 0.0062 |
| t7_ind512 | 0.7621 ± 0.0091 | 0.9921 ± 0.0000 | 0.9331 ± 0.0002 | 0.9938 ± 0.0016 |
| t7_ind256 | 0.7604 ± 0.0026 | 0.9921 ± 0.0000 | 0.9346 ± 0.0030 | 0.9948 ± 0.0009 |
| t7_ind256_gap3 | 0.7303 ± 0.0020 | 0.9921 ± 0.0000 | 0.9311 ± 0.0018 | 0.9922 ± 0.0027 |
| t7_ind256_gap3_focal | 0.7200 ± 0.0015 | 0.9921 ± 0.0000 | 0.9273 ± 0.0020 | 0.9917 ± 0.0048 |
| t7_ind256_rel | 0.7272 ± 0.0034 | 0.9921 ± 0.0000 | 0.9292 ± 0.0035 | 0.9906 ± 0.0016 |
| t7_ind128 | 0.7512 ± 0.0040 | 0.9921 ± 0.0000 | 0.9345 ± 0.0022 | 0.9948 ± 0.0024 |

**Não executadas:** as três opções de saídas da Tabela 6, cada uma com e sem balanceamento, exigindo CACD2000 (seis condições). Sem substituição de dados.

Na Tabela 7, WS reaproveita pesos entre camadas; IND usa camadas independentes. Duas implementações preliminares (WS com faixa relativa e WS com reponderação) foram substituídas após conferência das equações e da arquitetura. Seus runs ficam fora dos resultados.

[Artigo, tabelas 6 e 7](https://arxiv.org/html/2506.10689v2#S5.SS4) · [Médias e desvios das duas políticas de corte](matriz-final.json) · [Resultados por semente e IDs do MLflow](final-matrix/).
