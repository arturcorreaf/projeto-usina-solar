# Relatório técnico — Análise de desempenho de usina solar fotovoltaica

**Projeto:** Análise de desempenho e Machine Learning em usina solar  
**Período analisado:** 01 a 31 de outubro de 2026  
**Estado do relatório:** Fase 1 concluída; resultados das demais fases serão incorporados ao longo do projeto.

## 1. Resumo executivo

A análise exploratória foi conduzida sobre três bases de telemetria e geração de uma usina fotovoltaica: inversores, estação meteorológica e resumo diário do sistema supervisório (SCADA). O objetivo é conhecer o comportamento operacional da usina, avaliar a qualidade dos dados e identificar indícios de desempenho inferior que orientem o tratamento, a integração das informações e o desenvolvimento dos modelos de Machine Learning.

A usina possui 20 inversores de potência nominal de 125 kW cada, totalizando **2.500 kW de potência nominal AC**. A potência instalada de módulos em kWp por inversor ainda será determinada na Fase 3; não deve ser confundida com a potência nominal AC.

Os principais resultados da Fase 1 são:

| Indicador | Resultado |
| --- | ---: |
| Energia registrada no mês pelo SCADA | **352,76 MWh** |
| Produção média diária | 11,38 MWh |
| Maior produção diária (19/10) | 18,9692 MWh |
| Menor produção diária (06/10) | 3,4101 MWh |
| Inversores identificados | 20 |
| Cobertura temporal da estação meteorológica | 99,46% |
| Disponibilidade de medições de potência nos horários observados dos inversores | 99,18% |
| Duplicatas exatas excedentes nas três bases | 1.175 |
| Colunas completamente vazias | 11 |
| Colunas constantes | 13 |
| Ocorrências de códigos/valores inválidos conhecidos nas variáveis investigadas | 31 |

O dia 25/10 apresentou a maior irradiação acumulada entre os dias com cobertura meteorológica completa, mas produziu 17,15% menos energia que o dia 19/10, apesar de receber aproximadamente 0,69% mais irradiação. Também foram identificadas diferenças nas distribuições de potência entre inversores e uma concentração de leituras zeradas nos equipamentos `2093517_1_9_3` e `2093517_1_2_1`.

Esses resultados são **indícios para investigação**, não diagnósticos definitivos de falhas. A energia e a receita perdidas ainda não foram estimadas, e nenhum modelo foi avaliado ou recomendado para produção nesta etapa.

## 2. Fase 1 — Carga e Análise Exploratória (EDA)

### 2.1. Objetivo e carregamento dos dados

A Fase 1 tem por objetivo compreender a estrutura, a qualidade e as características estatísticas das bases, produzir visualizações explicativas e fundamentar as decisões de tratamento da Fase 2, conforme a seção 6 do enunciado do projeto.

As bases foram carregadas com Pandas, preservando a nomenclatura original das variáveis do SCADA.

| Base | Arquivo | Frequência | Linhas | Colunas |
| --- | --- | --- | ---: | ---: |
| Inversores | `inversores_5min_out2026.csv` | 5 min, nos períodos com transmissão | 91.626 | 31 |
| Estação meteorológica | `estacao_meteorologica_5min_out2026.csv` | 5 min, durante 24 h | 8.969 | 17 |
| Resumo diário | `usina_diario_out2026.csv` | Diária | 31 | 25 |

A inspeção inicial identificou separador de campos por vírgulas, separador decimal por ponto, campos vazios representados por espaços e registros em ordem cronológica decrescente. No final do arquivo da estação meteorológica havia uma linha textual adicional: `8969 row(s) affected`.

O carregamento utiliza `sep=","`, `decimal="."`, `skipinitialspace=True` e `na_values` para interpretar corretamente os campos. Na estação meteorológica, `skipfooter=1` e `engine="python"` foram utilizados para desconsiderar a linha de encerramento, que não representa uma medição. Esse ajuste é específico do arquivo fornecido.

Os identificadores `PSKEY` e as datas foram inicialmente reconhecidos como texto; `PSID`, nas bases em que está presente, como inteiro; as demais variáveis de medição foram reconhecidas predominantemente como números de ponto flutuante. A conversão das datas para o tipo temporal foi feita em cópias para as visualizações, sem alterar as bases originais.

Foram registrados tamanho, tipos, quantidade e percentual de nulos por coluna e sumários estatísticos com `.describe()`. A análise complementar foi efetuada com a neutralização temporária dos valores inválidos conhecidos, permitindo comparar as estatísticas antes e depois desse ajuste.

**Evidências:** [dimensões](outputs/tables/eda_dimensoes_bases.csv), [análise descritiva](outputs/tables/eda_analise_descritiva.csv), [sumário estatístico bruto](outputs/tables/eda_sumario_estatistico_bruto.csv) e [sumário complementar](outputs/tables/eda_sumario_estatistico_complementar.csv).

### 2.2. Qualidade dos dados

#### 2.2.1. Valores ausentes

Considerando as bases brutas, as seguintes variáveis apresentaram valores nulos parciais:

| Base | Variável | Nulos | Percentual |
| --- | --- | ---: | ---: |
| Inversores | `INTERNALAIRTEMPERATURE` | 1.377 | 1,50% |
| Inversores | `MPPT1VOLTAGE` | 457 | 0,50% |
| Inversores | `TOTALACTIVEPOWER` | 729 | 0,80% |
| Estação meteorológica | `SLOPETRANSIENTIRRADIATION` | 52 | 0,58% |
| Estação meteorológica | `TEMPPVMODULE` | 178 | 1,98% |
| Estação meteorológica | `WINDSPEED` | 133 | 1,48% |

O resumo diário não apresentou valores nulos. As colunas totalmente vazias são tratadas separadamente na seção a seguir.

É importante distinguir uma célula ausente em um registro existente da ausência de um registro inteiro em determinado horário. A primeira exige avaliar a recuperação ou imputação da variável; a segunda requer analisar a cobertura temporal e as condições de transmissão. Nenhuma imputação definitiva foi efetuada na EDA.

#### 2.2.2. Colunas vazias e constantes

Foram identificadas **11 colunas completamente vazias** e **13 colunas constantes sem nulos**, contabilizadas por base:

| Base | Colunas vazias | Colunas constantes |
| --- | ---: | ---: |
| Inversores | 5 | 1 |
| Estação meteorológica | 6 | 2 |
| Resumo diário | 0 | 10 |
| **Total** | **11** | **13** |

- **Inversores — vazias:** `UUID`, `DEVICENAME`, `DEVFAULTSTATUS`, `DEVSTATUS` e `COMMUNICATIONDEVSN`.
- **Estação meteorológica — vazias:** `TOTALHORIZONTALIRRADIATION`, `TOTALSLOPEIRRADIATION`, `UUID`, `DEVICENAME`, `DEVFAULTSTATUS` e `COMMUNICATIONDEVSN`.
- **Identificadores constantes:** `PSID` dos inversores; `PSKEY` e `PSID` da estação; `PSKEY` do resumo diário.
- **Campos zerados no resumo diário:** `INVERTERACPOWERNORMALIZATION`, `INVERTERACPOWER`, `INSTALLEDPOWEROFPLANT`, `PLANTPOWER`, `LOADPOWER`, `DAILYFEEDINENERGY`, `DAILYLOADENERGYCONSUMPPV`, `DAILYPURCHASEDENERGY` e `DAILYFEEDINENERGYPV`.

O dicionário do projeto explica que parte dos campos instantâneos/cadastrais está zerada no resumo diário e que quatro campos de medição de fronteira não estão instalados. Tais zeros não demonstram que a usina tenha potência instalada nula ou que não tenha produzido energia.

Na Fase 2, os campos vazios e os constantes sem informação operacional serão removidos das bases analíticas. Identificadores constantes poderão ser preservados como metadados quando necessários à rastreabilidade, mas não como variáveis preditoras. O identificador variável `PSKEY` dos inversores deverá ser preservado como chave.

A variável `PRADIATIONH` não é constante (mínimo de 0,10 e máximo de 2,13), porém sua definição não está estabelecida no dicionário do projeto. Sua utilização dependerá de justificativa específica na Fase 2; não deverá ser interpretada como uma grandeza conhecida sem evidência.

**Evidência:** [diagnóstico de colunas vazias e constantes](outputs/tables/eda_colunas_vazias_constantes.csv).

#### 2.2.3. Duplicidades e integridade temporal

A verificação das chaves de identificação e horário encontrou somente duplicatas exatas, sem registros conflitantes para uma mesma chave.

| Base | Registros brutos | Duplicatas excedentes | Percentual | Registros após deduplicação |
| --- | ---: | ---: | ---: | ---: |
| Inversores | 91.626 | 1.086 | 1,1853% | 90.540 |
| Estação meteorológica | 8.969 | 89 | 0,9923% | 8.880 |
| Resumo diário | 31 | 0 | 0,00% | 31 |

**Estação meteorológica.** Para 31 dias de coleta a cada cinco minutos durante 24 horas, esperavam-se 8.928 horários distintos (31 × 288). Após desconsiderar as duplicatas, foram encontrados 8.880 horários, correspondentes a 99,46% de cobertura. Os 48 horários faltantes concentram-se em 09/10 (36) e 27/10 (12). Os outros 29 dias possuem toda a grade temporal, sem horários fora da grade esperada. A deduplicação e o tratamento das lacunas serão formalizados na Fase 2.

**Inversores.** Após deduplicação temporária, cada um dos 20 equipamentos possui registros nos mesmos 4.527 horários distintos, totalizando 90.540 registros (4.527 × 20). Como os inversores não transmitem dados à noite, conforme o enunciado, não se deve comparar esse volume diretamente com as 24 horas diárias da estação meteorológica. Essa cobertura relativa tampouco exclui lacunas comuns a todos os equipamentos durante o funcionamento.

**Resumo diário.** Os 31 dias de outubro estão presentes, sem datas duplicadas, faltantes ou fora do período. As três bases, portanto, precisam de tratamentos temporais distintos na etapa de preparação.

**Evidências:** [diagnóstico mensal de duplicidades](outputs/tables/eda_diagnostico_duplicidades.csv) e [completude da estação meteorológica](outputs/tables/01_completude_estacao_eda.csv).

#### 2.2.4. Códigos de erro e valores fisicamente impossíveis

A busca pelo código `2147483647` nas colunas numéricas identificou 14 ocorrências exclusivamente em `TOTALACTIVEPOWER` (0,0153% dos registros brutos dos inversores), distribuídas em dez equipamentos. O valor coincide com o limite superior de um inteiro sinalizado de 32 bits e é incompatível com a potência nominal de 125 kW dos inversores.

A ocorrência de 25/10 às 15:30, no inversor `2093517_1_4_2`, produzia uma soma artificial de 2.148.909,525 kW, muito superior aos 2.500 kW nominais da usina. Após neutralizar temporariamente esse código como nulo, o pico de potência somada do dia passou a ser 2.433,749 kW, às 10:55.

Também foram encontrados valores de 3.276,7 °C nas medições de temperatura interna e ambiente. Tais valores são fisicamente incompatíveis com a operação de uma usina fotovoltaica e podem corresponder a um código sentinela de 16 bits escalonado (32767/10), hipótese que não foi confirmada pelo fabricante.

| Variável | Ocorrências de 3.276,7 °C | Média original (°C) | Média sem valor inválido (°C) | Desvio padrão original (°C) | Desvio padrão sem valor inválido (°C) | Máximo sem valor inválido (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `INTERNALAIRTEMPERATURE` | 11 | 45,1909 | 44,7970 | 37,2551 | 10,7231 | 80,8 |
| `AMBIENTTEMPERATURE` | 6 | 22,2315 | 20,0529 | 84,3567 | 5,0083 | 34,6752 |
| `TEMPPVMODULE` | 0 | 24,6746 | 24,6746 | 11,1950 | 11,1950 | 63,7057 |

As ocorrências totalizam 31 células com códigos ou valores impossíveis nas variáveis investigadas. As estatísticas complementares demonstram que poucos valores extremos podem distorcer fortemente a dispersão e a média, particularmente da temperatura ambiente. Na base de inversores ainda com duplicatas, a potência ativa passa de 729 nulos originais para 743 após a neutralização das 14 ocorrências; no conjunto sem duplicatas usado no boxplot, são 738 nulos.

Outros extremos que merecem investigação incluem o mínimo de 6 kΩ da resistência de isolamento (abaixo da referência aproximada de 20 kΩ indicada no dicionário), frequência de rede e tensões elétricas zeradas, bem como temperaturas internas elevadas. Esses casos são diferentes dos códigos inequivocamente inválidos: podem refletir eventos reais ou condições de operação, e não devem ser removidos automaticamente.

**Evidências:** [códigos de erro](outputs/tables/eda_codigos_erro.csv), [temperaturas anômalas](outputs/tables/eda_temperaturas_anomalas.csv) e [estatísticas complementares](outputs/tables/eda_sumario_estatistico_complementar.csv).

### 2.3. Análise visual

Foram produzidas sete figuras, incluindo cinco gráficos principais e duas visualizações complementares. Os dados brutos permaneceram inalterados; as remoções de duplicatas e neutralizações necessárias aos gráficos foram realizadas apenas em cópias de trabalho.

#### 2.3.1. Gráfico 1 — Distribuição da irradiância no plano dos módulos

![Histograma da irradiância no plano dos módulos](outputs/figures/01_histograma_irradiancia_plano.png)

A distribuição de `SLOPETRANSIENTIRRADIATION` é fortemente assimétrica à direita. O histograma contém 8.917 leituras não nulas da base bruta, incluindo duplicatas e valores extremos. A média supera significativamente a mediana, refletindo a coexistência de numerosas medições próximas de zero com valores elevados em períodos de incidência solar.

| Indicador | Todas as leituras não nulas | Leituras ≥ 200 W/m² |
| --- | ---: | ---: |
| Quantidade | 8.917 | 2.731 |
| Média (W/m²) | 206,98 | 611,73 |
| Mediana (W/m²) | 10,88 | 554,94 |
| Desvio padrão (W/m²) | 322,46 | 311,35 |
| Mínimo (W/m²) | 0,10 | 200,07 |
| 1º quartil (W/m²) | 0,352 | 317,07 |
| 3º quartil (W/m²) | 280,51 | 901,9962 |
| Máximo (W/m²) | 2.525,69 | 2.525,69 |
| Assimetria | 1,7020 | 0,5980 |

Das leituras não nulas, 6.186 (69,37%) encontram-se abaixo de 200 W/m². Essa concentração é compatível com medições noturnas e períodos de baixa disponibilidade solar.

![Histograma complementar para irradiância igual ou superior a 200 W/m²](outputs/figures/01_histograma_irradiancia_filtrada.png)

A visualização complementar aplica o limiar de 200 W/m², coerente com a janela operacional adotada nas fases posteriores do projeto. O critério não é uma definição de dia e noite: valores abaixo do limiar também podem ocorrer durante o dia. A filtragem mantém 2.731 leituras (30,63%) e reduz a assimetria, evidenciando melhor o comportamento em condições de maior incidência solar.

Não foram encontradas leituras no intervalo de 1.200 a menos de 1.600 W/m², mas nove registros (0,10% das leituras não nulas brutas) atingem pelo menos 1.600 W/m². A separação entre a distribuição principal e esses picos recomenda investigar a consistência com outros sensores e com a resposta da geração. Ainda não é possível distinguir, para cada ocorrência, erro de sensor de intensificação transitória da irradiância, como um possível efeito de borda de nuvem. Por esse motivo, os picos foram mantidos, inclusive na visualização complementar.

Os resultados também alertam contra o preenchimento global de irradiância por média ou mediana, pois isso poderia produzir irradiância artificial durante a noite ou ocultar variações reais durante o dia.

**Evidências:** [distribuição por faixas](outputs/tables/01_distribuicao_irradiancia.csv), [estatísticas brutas](outputs/tables/01_estatisticas_irradiancia.csv) e [estatísticas filtradas](outputs/tables/01_estatisticas_irradiancia_filtrada.csv).

#### 2.3.2. Gráficos 2 e 3 — Irradiância e potência ativa somada

Os dias de referência foram selecionados entre aqueles com grade meteorológica completa de 288 horários. Utilizou-se o máximo diário do contador acumulado `SLOPEDAILYIRRADIATION`, e não o maior valor instantâneo de irradiância.

- **25/10/2026:** maior irradiação acumulada, 8.232,634 Wh/m².
- **06/10/2026:** menor irradiação acumulada, 1.372,1816 Wh/m².

**Evidência da seleção dos dias:** [irradiação acumulada
dos dias completos](outputs/tables/01_irradiacao_dias_completos.csv).

As curvas foram construídas agregando a potência ativa dos inversores por horário, após retirada de duplicatas exatas e neutralização do código inválido. A soma usa apenas as medições disponíveis e preserva o valor nulo quando todas estão ausentes. A unidade foi convertida de W para kW. A integração temporal foi auditada com uma junção externa e, para a visualização, os horários em comum foram selecionados.

![Irradiância e potência ativa no dia de maior irradiação](outputs/figures/02_irradiancia_potencia_25-10-2026.png)

![Irradiância e potência ativa no dia de menor irradiação](outputs/figures/03_irradiancia_potencia_06-10-2026.png)

| Indicador | 25/10 — Maior irradiação | 06/10 — Menor irradiação |
| --- | ---: | ---: |
| Duplicatas meteorológicas retiradas temporariamente | 3 | 4 |
| Duplicatas dos inversores retiradas temporariamente | 37 | 39 |
| Códigos de erro de potência neutralizados | 1 | 0 |
| Horários em comum | 152 | 139 |
| Horários exclusivos da estação | 136 | 149 |
| Horários exclusivos dos inversores | 0 | 0 |
| Inversores com registro por horário integrado | 20 | 20 |
| Medições de potência disponíveis por horário | 18 a 20 | 19 a 20 |
| Horários com potência incompleta | 13 | 13 |
| Potência média somada (kW) | 1.234,69 | 293,37 |
| Potência mediana somada (kW) | 1.200,00 | 221,28 |
| Pico de potência somada (kW) | 2.433,749 | 871,809 |
| Horário do pico | 10:55 | 12:55 |
| Irradiância no pico de potência (W/m²) | 1.041,7507 | 343,1204 |

Os horários exclusivos da estação meteorológica são compatíveis, ao menos em parte, com a ausência de transmissão noturna dos inversores. A classificação precisa desses horários e a investigação de eventuais lacunas comuns dependerão da integração mensal. Nos 13 horários incompletos de cada dia, a potência somada pode subestimar a potência total da usina; nenhuma imputação foi aplicada.

No dia de maior irradiação, as curvas indicam forte geração ao longo de parte do período de funcionamento. No horário de pico, 13 dos 20 equipamentos registraram exatamente 125 kW, valor nominal de cada inversor. Esse comportamento é compatível com operação no limite nominal, que não constitui necessariamente defeito ou leitura inválida. O pico de 2.433,749 kW corresponde a aproximadamente 97,35% dos 2.500 kW nominais AC da usina.

Ainda em 25/10, observou-se visualmente um trecho de potência próxima de 1.200 kW apesar da elevada irradiância, sugerindo uma possível limitação coletiva de geração. Trata-se de uma hipótese prioritária para as fases de integração e performance, e não de um evento sistêmico já confirmado.

No dia de menor irradiação, a potência registrada foi significativamente inferior, com maior variabilidade do recurso solar. Houve picos instantâneos de irradiância sem elevação proporcional da potência, reforçando a necessidade de investigar os extremos do sensor. A ocorrência de chuva não pode ser confirmada apenas com essas variáveis.

**Evidências de 25/10:** [dados integrados](outputs/tables/02_dados_grafico_irradiancia_potencia.csv), [auditoria da integração](outputs/tables/02_auditoria_integracao.csv) e [potências individuais no pico](outputs/tables/02_potencias_individuais_pico.csv).

**Evidências de 06/10:** [dados integrados](outputs/tables/03_dados_grafico_irradiancia_potencia.csv), [auditoria da integração](outputs/tables/03_auditoria_integracao.csv) e [potências individuais no pico](outputs/tables/03_potencias_individuais_pico.csv).

#### 2.3.3. Gráfico complementar — Comparação entre os dias de maior e menor irradiação

![Comparação de irradiância e potência ativa entre os dias selecionados](outputs/figures/03_comparativo_irradiancia_potencia.png)

As curvas foram apresentadas lado a lado com escalas iguais de irradiância (0 a 3.000 W/m²), potência (0 a 2.500 kW) e horário (06:00 a 20:00), evitando que escalas independentes criassem uma impressão enganosa de magnitudes semelhantes. A verificação dos limites confirmou que nenhuma leitura integrada ficou fora desses intervalos.

A maior irradiância instantânea encontrada nos horários integrados foi de 2.072,0316 W/m² em 25/10 e 2.289,2362 W/m² em 06/10. O segundo dia teve maior pico instantâneo, mas menor irradiação acumulada e menor produção. Isso exemplifica a diferença entre irradiância (potência por área, em W/m²) e irradiação (energia acumulada por área, em Wh/m² ou kWh/m²).

A comparação indica a influência da disponibilidade solar sobre a geração, sem estabelecer ainda uma correlação quantificada ou causalidade. A análise de correlação será realizada na Fase 4.

#### 2.3.4. Gráfico 4 — Distribuição da potência ativa por inversor

![Boxplot da potência ativa por inversor](outputs/figures/04_boxplot_potencia_inversores.png)

O boxplot permite comparar mediana, quartis, dispersão e extremos das medições de potência ativa em kW. A linha de referência de 125 kW representa a potência nominal do inversor, não uma potência que cada equipamento deveria produzir constantemente.

Após neutralização do código de erro e remoção das duplicatas exatas, foram encontradas 89.802 medições de potência disponíveis em 90.540 registros (99,18%). O percentual individual variou de 98,72% a 99,38%. Foram identificadas 738 medições ausentes e nenhuma potência negativa ou superior à nominal nesse conjunto.

Embora a disponibilidade de registros seja semelhante entre os inversores, há diferenças relevantes nas suas distribuições de potência:

| Inversor (PSKEY) | Média (kW) | Mediana (kW) | Máximo (kW) |
| --- | ---: | ---: | ---: |
| `2093517_1_10_3` | 37,08 | 25,64 | 113,82 |
| `2093517_1_6_3` | 40,93 | 28,26 | 124,80 |
| `2093517_1_3_2` | 41,26 | 28,57 | 125,00 |
| `2093517_1_9_3` | 42,37 | 28,73 | 125,00 |
| `2093517_1_4_2` | 43,30 | 30,88 | 125,00 |
| `2093517_1_4_1` (maior média observada) | 49,84 | 35,32 | 125,00 |

Entre os equipamentos, 18 alcançaram 125 kW pelo menos uma vez. O inversor `2093517_1_10_3` apresentou a menor potência média e não atingiu o valor nominal no mês, apesar de contar com 4.499 medições disponíveis e apenas dez zeros. Já `2093517_1_6_3` e `2093517_1_3_2` também se destacam pelas médias e medianas inferiores. Essas diferenças podem decorrer da capacidade de módulos conectados a cada equipamento ou de problemas operacionais; a potência nominal AC comum não implica igualdade de potência instalada DC.

Além disso, foram contabilizadas 798 leituras de potência igual a zero:

| Inversor (PSKEY) | Leituras zeradas | Percentual das medições disponíveis |
| --- | ---: | ---: |
| `2093517_1_9_3` | 275 | 6,12% |
| `2093517_1_2_1` | 261 | 5,81% |
| `2093517_1_1_1` | 58 | 1,29% |
| `2093517_1_7_3` | 46 | 1,02% |
| Demais inversores, individualmente | 9 a 10 | Aproximadamente 0,20% a 0,22% |

Os dois primeiros equipamentos concentram 536 dos 798 zeros (67,17%). Essa concentração justifica investigá-los prioritariamente, cruzando a irradiância e as variáveis elétricas no momento dos registros. Zeros de potência não serão descartados automaticamente, pois podem representar desligamentos, condições de baixa irradiância ou outros eventos reais.

A análise foi deliberadamente realizada em potência absoluta e considerando todos os horários registrados. Não constitui um ranking normalizado de eficiência. A confirmação de baixa performance dependerá da estimativa de potência de módulos instalada por inversor (kWp), da irradiação disponível e do cálculo do Performance Ratio (PR), conforme as fases 3 e 4.

**Evidências:** [estatísticas por inversor](outputs/tables/04_estatisticas_potencia_inversores.csv) e [diagnóstico de cobertura e qualidade](outputs/tables/04_diagnostico_potencia_inversores.csv).

#### 2.3.5. Gráfico 5 — Série temporal da energia diária

![Série temporal da energia diária da usina em outubro de 2026](outputs/figures/05_serie_temporal_energia_diaria.png)

A base diária apresenta os 31 registros esperados, sem nulos, energias negativas ou energias zeradas. Verificou-se equivalência integral entre `DAILYYIELDOFPLANT`, `DAILYVIELDBYINVERTER` e `DAILYLOADCONSUMPTION`. Conforme o dicionário, as três colunas reproduzem o mesmo valor de energia produzida no dia. Utilizou-se apenas `DAILYYIELDOFPLANT`, evitando a contabilização em duplicidade, com conversão de Wh para MWh pela divisão por 1.000.000.

| Estatística de energia diária | Resultado |
| --- | ---: |
| Total mensal | 352,76 MWh |
| Média | 11,379445 MWh |
| Desvio padrão | 5,905645 MWh |
| Mínimo (06/10) | 3,4101 MWh |
| 1º quartil | 4,61345 MWh |
| Mediana | 12,4660 MWh |
| 3º quartil | 17,4961 MWh |
| Máximo (19/10) | 18,9692 MWh |

O gráfico apresenta grande variabilidade entre os dias. A escala do eixo vertical inicia em zero, de forma a representar a magnitude da produção. A comparação entre os dias de referência e os extremos da geração evidencia que a maior irradiação não necessariamente coincide com a maior produção:

| Data | Irradiação diária (kWh/m²) | Energia produzida (MWh) | Observação |
| --- | ---: | ---: | --- |
| 06/10 | 1,3722 | 3,4101 | Menor irradiação e menor produção |
| 19/10 | 8,1760 | 18,9692 | Maior produção |
| 25/10 | 8,2326 | 15,7164 | Maior irradiação |

Em relação a 19/10, o dia 25/10 teve cerca de 0,69% mais irradiação e 17,15% menos energia produzida, diferença de 3,2528 MWh. Essa diferença é um indício de que outros fatores, além do recurso solar, podem ter influenciado a geração (temperatura, limitação de potência, disponibilidade dos equipamentos etc.).

**A diferença de 3,2528 MWh não é uma estimativa comprovada de energia perdida.** A produção esperada de 25/10 deverá ser estimada nas etapas apropriadas, considerando as condições de operação e os métodos definidos no projeto.

Como referência descritiva do próprio SCADA, o `PLANTPR` apresentou média diária de aproximadamente 79,24%, mínimo de 64,15% e máximo de 83,52%. A média simples dos PRs diários não deve ser confundida com PR mensal ponderado; esses dados servirão de referência para a validação do PR calculado na Fase 3.

**Evidência:** [dados da energia diária](outputs/tables/05_dados_energia_diaria.csv).

### 2.4. Tomada de decisão para a Fase 2

A análise estatística e visual revelou que, embora as três bases contenham informações suficientes para dar continuidade ao projeto, a qualidade dos dados não permite sua utilização direta em modelos de Machine Learning. Colunas vazias e constantes acrescentam pouca ou nenhuma informação preditiva; duplicatas podem inflar somas e enviesar estatísticas; códigos sentinela distorcem médias e desvios padrão. A assimetria da irradiância, sua dependência do horário e seus extremos tornam inadequada uma imputação global por média ou mediana. As unidades originais também exigem conversões explícitas e coerentes: W para kW, Wh para kWh ou MWh, e distinção entre irradiância instantânea e irradiação acumulada. Assim, a preparação deverá eliminar inconsistências verificadas, preservar eventos operacionais reais e empregar tratamentos específicos por variável, respeitando a estrutura temporal e a identidade dos inversores. Essa abordagem evita contaminar as etapas de integração, cálculo do PR, diagnóstico de performance e treinamento dos modelos.

As ações previstas são:

| Achado | Decisão ou investigação prevista |
| --- | --- |
| Campos vazios e constantes | Remover das bases analíticas quando não informativos; preservar chaves e metadados necessários. Justificar o destino de `PRADIATIONH`. |
| Duplicatas exatas | Remover e validar a unicidade das chaves, sem somar registros repetidos. |
| Datas textuais e ordem decrescente | Converter com os formatos conhecidos e ordenar cronologicamente. |
| Horários faltantes na estação | Mapear as lacunas; avaliar reconstrução temporal somente quando justificável. Diferenciar intervalos diurnos e noturnos. |
| `2147483647` e 3.276,7 °C | Neutralizar como nulos e definir tratamento adequado por variável, mantendo a rastreabilidade das ocorrências. |
| Nulos em potência e variáveis meteorológicas/elétricas | Avaliar alternativas de imputação, reconstrução ou exclusão, considerando a natureza da variável, a duração das lacunas e os riscos de gerar valores artificiais. |
| Irradiância próxima de zero à noite, picos elevados e possíveis sensores travados | Investigar o contexto temporal e a coerência com outras medições antes de decidir limites ou substituições. |
| Potências zeradas, valores elétricos baixos e operação no limite nominal | Preservar eventos reais ou plausíveis; cruzar com irradiância, tensão, corrente, temperatura e resistência de isolamento. |
| Diferenças de potência entre inversores | Normalizar pela capacidade instalada de módulos e pelo recurso solar nas fases de integração e performance. |

A escolha final dos métodos de tratamento e das regras de outliers será documentada na Fase 2, com justificativas e verificação dos efeitos sobre as distribuições. Isso é particularmente importante para métodos sensíveis a escalas e distâncias, como KNN.

### 2.5. Reprodutibilidade e limitações

A implementação da EDA está em [`src/fase_01_eda.py`](src/fase_01_eda.py), com configurações centralizadas em [`src/config.py`](src/config.py). O script pode ser executado a partir da raiz do repositório com:

```bash
python src/fase_01_eda.py
```

A etapa gera sete figuras em PNG a 300 DPI e 21 tabelas em CSV, com codificação UTF-8 com BOM, separador por vírgula e ponto decimal. As saídas permitem conferir as estatísticas e os dados utilizados nas visualizações, sem depender do versionamento do log do terminal. As bases brutas são obtidas conforme as instruções do [README](README.md).

A cobertura dos inversores é relativa aos horários observados; os histogramas usam dados brutos não nulos, ainda com duplicatas; as curvas agregadas podem conter somas parciais; e o boxplot não controla pela potência instalada DC nem pela irradiância simultânea. Essas limitações restringem interpretações causais e não invalidam o objetivo exploratório das visualizações.

### 2.6. Conclusão da Fase 1

A carga, a análise descritiva, as visualizações e a fundamentação das decisões de preparação foram concluídas. A EDA permitiu estabelecer a produção registrada no mês, identificar inconsistências de telemetria, delimitar lacunas temporais e priorizar a investigação de determinados inversores e dias de operação.

As bases originais foram preservadas. Os ajustes definitivos, as estimativas de capacidade instalada, os cálculos de PR, os diagnósticos de causa, as perdas energéticas e financeiras e a recomendação de modelo serão apresentados nas fases seguintes, com evidências próprias.

## 3. Próximas etapas do relatório

| Fase | Estado |
| --- | --- |
| 2 — Tratamento e Limpeza dos Dados | A desenvolver |
| 3 — Integração e Engenharia de Atributos | A desenvolver |
| 4 — Correlação e Análise de Performance | A desenvolver |
| 5 — Modelo de Regressão | A desenvolver |
| 6 — Modelo de Classificação | A desenvolver |
| 7 — Avaliação e Recomendação de Negócio | A desenvolver |

## Referências do projeto

- Enunciado do Projeto Avaliativo — Machine Learning e Visão Computacional [T4], especialmente o dicionário de dados (seção 4), os requisitos das fases (seção 6) e as exigências de documentação (seção 7).
- Bases de telemetria e resumo diário do SCADA de outubro de 2026, disponibilizadas para o projeto.
- Código-fonte, tabelas e figuras da Fase 1, referenciados ao longo deste relatório.
