# Relatório técnico — Análise de desempenho de usina solar fotovoltaica

**Projeto:** Análise de desempenho e Machine Learning em usina solar  
**Período analisado:** 01 a 31 de outubro de 2026  
**Estado do relatório:** Fases 1, 2 e 3 concluídas; resultados das demais fases serão incorporados ao longo do projeto.

## 1. Resumo executivo

A análise exploratória foi conduzida sobre três bases de telemetria e geração de uma usina fotovoltaica: inversores, estação meteorológica e resumo diário do sistema supervisório (SCADA). O objetivo é conhecer o comportamento operacional da usina, avaliar a qualidade dos dados e identificar indícios de desempenho inferior que orientem o tratamento, a integração das informações e o desenvolvimento dos modelos de Machine Learning.

A usina possui 20 inversores de potência nominal de 125 kW cada, totalizando **2.500 kW de potência nominal AC**. A potência instalada de módulos fotovoltaicos foi estimada na Fase 3 em **2.975,70 kWp (2,9757 MWp)**, resultando em uma relação DC/AC de aproximadamente 1,19. Foram identificados quatro grupos distintos de capacidade instalada entre os inversores.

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

A preparação dos dados resultou na remoção de 25 colunas e 1.175 duplicatas exatas, na neutralização de 31 valores inválidos e na recuperação de 2.873 valores ausentes (98,19% das ausências inicialmente identificadas na etapa de imputação). Também foram neutralizados nove picos suspeitos de irradiância, após investigação da coerência entre sensores e medições vizinhas. As três bases foram validadas e exportadas, preservando os eventos operacionais relevantes e mantendo 62 células ausentes cuja reconstrução não foi suficientemente fundamentada.

A integração temporal preservou os 90.540 registros dos inversores, com correspondência meteorológica de 99,7349%, e possibilitou a criação dos cinco atributos obrigatórios do projeto. Dos 53.440 registros com Performance Ratio válido, 4.360 (8,16%) foram classificados como de baixa performance. O PR médio por intervalo foi de 79,13%.

A validação de consistência contra o SCADA confirmou a energia mensal de 352,76 MWh pelo método do contador acumulado. A investigação de uma lacuna simultânea de transmissão nos 20 inversores em 15/10 explicou aproximadamente 98,10% da divergência mensal observada pelo método de integração da potência. Essa divergência está associada à disponibilidade da telemetria e não deve ser interpretada como perda efetiva de geração.

A base integrada foi validada e exportada com 90.540 registros e 42 colunas, estando preparada para as análises de correlação, desempenho operacional e estimativa das perdas energéticas nas próximas fases.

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

**Evidência da seleção dos dias:** [irradiação acumulada dos dias completos](outputs/tables/01_irradiacao_dias_completos.csv).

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

A etapa gera sete figuras em PNG a 300 DPI e 22 tabelas em CSV, com codificação UTF-8 com BOM, separador por vírgula e ponto decimal. As saídas permitem conferir as estatísticas e os dados utilizados nas visualizações, sem depender do versionamento do log do terminal. As bases brutas são obtidas conforme as instruções do [README](README.md).

A cobertura dos inversores é relativa aos horários observados; os histogramas usam dados brutos não nulos, ainda com duplicatas; as curvas agregadas podem conter somas parciais; e o boxplot não controla pela potência instalada DC nem pela irradiância simultânea. Essas limitações restringem interpretações causais e não invalidam o objetivo exploratório das visualizações.

### 2.6. Conclusão da Fase 1

A carga, a análise descritiva, as visualizações e a fundamentação das decisões de preparação foram concluídas. A EDA permitiu estabelecer a produção registrada no mês, identificar inconsistências de telemetria, delimitar lacunas temporais e priorizar a investigação de determinados inversores e dias de operação.

As bases originais foram preservadas. Os ajustes definitivos, as estimativas de capacidade instalada, os cálculos de PR, os diagnósticos de causa, as perdas energéticas e financeiras e a recomendação de modelo serão apresentados nas fases seguintes, com evidências próprias.

## 3. Fase 2 — Tratamento e Limpeza dos Dados (Data Prep)

### 3.1. Objetivo e estratégia de preparação

A Fase 2 teve por objetivo corrigir as inconsistências identificadas na análise exploratória e preparar as três bases para a integração, o cálculo de indicadores de desempenho e o desenvolvimento dos modelos de Machine Learning, conforme a seção 6 do enunciado do projeto.

O tratamento foi realizado separadamente em cada base, respeitando a granularidade temporal e a identidade dos equipamentos. Foram adotados critérios específicos para cada variável, privilegiando a coerência física das medições e a preservação de eventos operacionais relevantes. Valores estatisticamente atípicos não foram considerados automaticamente erros.

Os arquivos brutos permaneceram inalterados. Foram reutilizados os parâmetros de carregamento definidos na Fase 1, incluindo o tratamento dos campos vazios e a desconsideração da linha textual de encerramento do arquivo meteorológico.

### 3.2. Colunas sem informação, datas e duplicidades

#### 3.2.1. Remoção de colunas vazias e constantes

Foram removidas as colunas completamente vazias e as colunas constantes sem nulos que não acrescentavam informação à análise deste conjunto de dados.

| Base | Colunas vazias removidas | Colunas constantes removidas | Outras removidas | Colunas após remoção |
| --- | ---: | ---: | ---: | ---: |
| Inversores | 5 | 1 | 0 | 25 |
| Estação meteorológica | 6 | 2 | 0 | 9 |
| Resumo diário da usina | 0 | 10 | 1 | 14 |
| **Total** | **11** | **13** | **1** | — |

Os campos de cadastro e status não preenchidos, os acumuladores meteorológicos vazios e os identificadores constantes foram removidos. As colunas zeradas relativas a informações instantâneas, de cadastro e ao medidor de fronteira no resumo diário também foram descartadas, conforme as características descritas no dicionário de dados.

O identificador `PSKEY` foi preservado na base dos inversores, pois distingue os 20 equipamentos. Os identificadores constantes da estação meteorológica e do resumo diário não são necessários à integração desta única usina; o período e as chaves temporais foram mantidos.

A coluna `PRADIATIONH` apresentou variabilidade, mas não possui definição ou unidade conhecida na documentação do fabricante, conforme o enunciado. Optou-se por removê-la da base tratada, pois sua interpretação física não pôde ser justificada e ela não é necessária aos cálculos previstos. Os valores originais permanecem disponíveis no arquivo bruto.

No total, foram removidas **25 colunas** das três bases. As colunas de rastreabilidade acrescentadas posteriormente não fazem parte desse total.

**Evidência:** [relação das colunas removidas e justificativas](outputs/tables/fase_02_colunas_removidas.csv).

#### 3.2.2. Conversão das datas e ordenação

As colunas `DEVICETIME` foram convertidas para o tipo temporal com o formato `%Y-%m-%d %H:%M:%S`, e a coluna `DATA` do resumo diário com o formato `%d/%m/%Y`. Foi realizada a ordenação cronológica crescente, utilizando `PSKEY` como critério secundário na base dos inversores.

| Base | Primeira leitura | Última leitura | Datas ausentes |
| --- | --- | --- | ---: |
| Inversores | 01/10/2026 06:25 | 31/10/2026 18:35 | 0 |
| Estação meteorológica | 01/10/2026 00:00 | 31/10/2026 23:55 | 0 |
| Resumo diário da usina | 01/10/2026 | 31/10/2026 | 0 |

A conversão utiliza formatos explícitos e interrompe a execução em caso de incompatibilidade ou ausência de chaves temporais.

#### 3.2.3. Remoção de duplicidades

A remoção foi restrita a duplicatas exatas, evitando contabilizar a mesma medição mais de uma vez. Após o tratamento, foi validada a unicidade das chaves de identificação de cada base.

| Base | Registros originais | Duplicatas removidas | Registros restantes | Chave de identificação |
| --- | ---: | ---: | ---: | --- |
| Inversores | 91.626 | 1.086 | 90.540 | `PSKEY` + `DEVICETIME` |
| Estação meteorológica | 8.969 | 89 | 8.880 | `DEVICETIME` |
| Resumo diário da usina | 31 | 0 | 31 | `DATA` |
| **Total** | **100.626** | **1.175** | **99.451** | — |

Nenhuma chave conflitante permaneceu após a remoção. Foi confirmada a existência de, no máximo, uma leitura por inversor e horário, uma leitura meteorológica por horário e um resumo por dia.

A cobertura meteorológica permaneceu em 8.880 dos 8.928 horários esperados no mês (99,46%), com 48 horários ausentes. Não foram criados registros artificiais para preencher essas lacunas. A base dos inversores contém 4.527 horários distintos, com transmissão dos 20 equipamentos nesses horários, e não deve ser comparada diretamente à grade meteorológica de 24 horas.

### 3.3. Tratamento das leituras inválidas

#### 3.3.1. Códigos de erro e valores fisicamente impossíveis

Os valores inválidos identificados durante a EDA foram substituídos por `NaN`, sem eliminar as demais informações dos respectivos registros.

| Variável | Valor inválido | Ocorrências neutralizadas | Nulos antes da neutralização | Nulos depois |
| --- | ---: | ---: | ---: | ---: |
| `TOTALACTIVEPOWER` | 2.147.483.647 W | 14 | 724 | 738 |
| `INTERNALAIRTEMPERATURE` | 3.276,7 °C | 11 | 1.358 | 1.369 |
| `AMBIENTTEMPERATURE` | 3.276,7 °C | 6 | 0 | 6 |
| **Total de ocorrências** | — | **31** | — | — |

O valor 2.147.483.647 corresponde ao maior inteiro sinalizado de 32 bits e é incompatível com a potência nominal de 125 kW dos inversores. O valor de 3.276,7 °C é fisicamente incompatível com as condições operacionais da usina e pode representar um código sentinela de 16 bits escalonado. A origem específica desses códigos não foi confirmada pelo fabricante.

A neutralização evita que valores sabidamente inválidos influenciem as estatísticas e as estimativas. A recuperação das respectivas informações foi avaliada na etapa de tratamento dos valores ausentes.

#### 3.3.2. Comportamento do piranômetro à noite

Foi adotada uma janela noturna conservadora, das 21h inclusive até antes das 5h, evitando os períodos de transição entre dia e noite. Essa janela não representa um cálculo astronômico exato do nascer e do pôr do sol.

Foram encontrados 2.940 registros meteorológicos nessa janela, com as seguintes características:

| Irradiância | Leituras disponíveis | Média (W/m²) | Mínimo (W/m²) | Máximo (W/m²) |
| --- | ---: | ---: | ---: | ---: |
| Horizontal | 2.940 | 1,1982 | 0,9000 | 1,6000 |
| No plano dos módulos | 2.923 | 0,3476 | 0,1000 | 0,7000 |

Todas as leituras disponíveis eram positivas, nenhuma era negativa e nenhuma ultrapassava 10 W/m². O comportamento é compatível com um pequeno desvio residual de medição, e não com geração solar significativa durante a janela analisada.

Foram corrigidas para zero 2.940 leituras horizontais e 2.923 leituras no plano, totalizando **5.863 células corrigidas**. As 17 leituras ausentes no plano foram mantidas nessa etapa e preenchidas posteriormente, conforme a seção 3.4.

Foi incluída uma validação que interrompe a execução caso a magnitude das leituras noturnas ultrapasse 10 W/m², evitando neutralização automática de valores inesperados em outras execuções. O tratamento corrige para zero desvios não nulos de baixa magnitude, tanto positivos quanto negativos, dentro da janela validada. Não foi aplicado um desconto global de irradiância nem foram modificadas as medições válidas fora da janela.

#### 3.3.3. Investigação de sensores travados e eventos operacionais

Foram investigadas sequências de pelo menos 12 leituras consecutivas iguais, respeitando o intervalo de cinco minutos e a separação por equipamento. Doze leituras abrangem 55 minutos entre a primeira e a última observação. Lacunas de transmissão ou valores ausentes interrompem uma sequência; a janela noturna foi desconsiderada na investigação das variáveis de irradiância para não contabilizar os zeros introduzidos pelo tratamento.

| Variável | Sequências identificadas |
| --- | ---: |
| `ARRAYINSULATIONRESISTANCE` | 640 |
| `BUSVOLTAGE` | 3 |
| `MPPT1CURRENT` | 16 |
| `MPPT1VOLTAGE` | 2 |
| `TOTALACTIVEPOWER` | 200 |
| `TOTALDCPOWER` | 199 |
| **Total** | **1.060** |

A maior sequência apresentou 153 leituras, abrangendo 12h40 entre os extremos. Não foram detectadas sequências prolongadas nas variáveis meteorológicas ou na temperatura interna dos inversores pelo critério adotado.

A resistência de isolamento permaneceu constante em 19 dos 20 inversores. O equipamento `2093517_1_2_1` apresentou 32 valores distintos, variando de 6 a 39 kΩ. A constância nos demais equipamentos pode representar estabilidade da grandeza ou retenção de valores pelo sistema de medição. Como não há evidência suficiente para confirmar falha de sensor, todas as leituras de resistência foram preservadas.

Nas sequências de potência, foram identificadas:

| Grandeza | Valor repetido | Sequências | Maior sequência (leituras) |
| --- | ---: | ---: | ---: |
| Potência ativa | 125 kW | 140 | 45 |
| Potência DC | 126,775 kW | 143 | 45 |
| Potência ativa | 60 kW | 44 | 36 |
| Potência DC | 60,852 kW | 40 | 36 |
| Potência ativa | 0 kW | 16 | 63 |
| Potência DC | 0 kW | 16 | 63 |

A potência ativa repetida em 125 kW é compatível com a limitação física pela potência nominal AC do inversor (*clipping*). O comportamento simultâneo em 60 kW merece atenção: em 11/10, entre 11h00 e 11h45, os 20 equipamentos apresentaram exatamente esse valor em dez horários consecutivos. O comportamento também foi identificado em 25/10, entre 11h00 e 12h10, reforçando a hipótese de limitação coletiva de geração levantada na Fase 1.

Em ambas as ocorrências, a potência total correspondeu a 1.200 kW, ou 48% da potência nominal AC da usina. A recorrência desse comportamento constitui um indício de limitação sistêmica de geração (*curtailment*), cuja causa e impacto energético serão investigados na Fase 4.

A coerência entre as leituras zeradas também foi avaliada por cruzamento exploratório com a estação meteorológica:

| Indicador | Ocorrências |
| --- | ---: |
| Corrente MPPT zerada | 803 |
| Corrente MPPT e potências AC e DC simultaneamente zeradas | 798 |
| Corrente e potências zeradas com irradiância no plano ≥ 200 W/m² | 514 |

Em 99,38% das leituras de corrente zerada, as potências AC e DC também estavam zeradas. As 514 ocorrências em condições de irradiância significativa reforçam a necessidade de investigação operacional. Destacam-se a corrente zerada do inversor `2093517_1_9_3` em 13/10, das 10h55 às 16h05, e os períodos de tensão e corrente zeradas dos inversores `2093517_1_1_1` e `2093517_1_7_3`, em 07/10 e 20/10, respectivamente.

**Nenhuma medição foi removida exclusivamente por apresentar valores consecutivos iguais.** A coerência entre grandezas e equipamentos sugere que parte dessas sequências representa eventos operacionais plausíveis. Sua exclusão poderia mascarar as próprias falhas que o projeto pretende detectar.

**Evidências:** [diagnóstico completo das sequências repetidas](outputs/tables/fase_02_diagnostico_sensores_travados.csv) e [coerência das leituras zeradas](outputs/tables/fase_02_coerencia_leituras_zeradas.csv).

### 3.4. Tratamento dos valores ausentes

O diagnóstico foi refeito após a remoção das duplicatas e a neutralização dos códigos inválidos. Foram identificadas 2.926 células ausentes em sete variáveis, sendo 2.559 na base dos inversores e 367 na estação meteorológica. A base diária não apresentou nulos.

#### 3.4.1. Interpolação temporal das temperaturas e velocidade do vento

Foi utilizada interpolação linear exclusivamente em lacunas delimitadas por observações válidas, dentro de segmentos contínuos de cinco minutos e separadamente por equipamento.

Para as temperaturas interna, ambiente e dos módulos, foi adotado um limite de três leituras consecutivas ausentes (15 minutos de medições faltantes), devido à continuidade temporal dessas grandezas. Para a velocidade do vento, que pode variar mais rapidamente, o limite foi restrito a uma leitura ausente isolada.

Não foi realizada extrapolação nas extremidades das sequências, nem interpolação através de interrupções na transmissão. A imputação por média ou mediana global foi evitada porque poderia ignorar o comportamento temporal das variáveis e a influência das condições de operação de cada inversor.

#### 3.4.2. Reconstrução da potência ativa

A potência ativa foi estimada pela variação da energia diária acumulada `TODAYYIELD`, expressa em Wh. Para duas leituras consecutivas do mesmo inversor, no mesmo dia e separadas por cinco minutos:

```text
Potência média estimada (W) = ΔTODAYYIELD (Wh) / (5/60 h)
                            = ΔTODAYYIELD × 12
```

Foram comparadas as estimativas obtidas pela diferença entre a leitura atual e a anterior e pela diferença entre a leitura seguinte e a atual. A avaliação foi realizada em 88.531 registros com potência medida e ambas as estimativas disponíveis.

| Métrica | Intervalo anterior | Intervalo seguinte |
| --- | ---: | ---: |
| Erro absoluto médio (MAE) | **384,44 W** | 3.894,09 W |
| Erro absoluto mediano | 318,00 W | 2.204,00 W |
| Erro médio (estimativa − medição) | −0,24 W | −6,95 W |
| Correlação de Pearson | 0,9999 | 0,9851 |

A estratégia do intervalo anterior foi selecionada por apresentar redução de aproximadamente 90,13% no erro absoluto médio em relação à alternativa. O MAE corresponde a cerca de 0,31% da potência nominal de 125 kW. Esses resultados validam a adequação da estimativa nos registros avaliados, mas não garantem precisão idêntica em todas as lacunas.

Das 738 leituras ausentes, nove apresentaram estimativas de 126.000 W. A análise de medições originalmente iguais a 125.000 W identificou 4.168 estimativas de 124.800 W e 839 de 126.000 W. O comportamento é compatível com o arredondamento da energia acumulada.

Por esse motivo, as nove estimativas de 126.000 W foram aceitas e limitadas especificamente a 125.000 W, sem alterar as potências originalmente medidas. Não foram aceitas estimativas negativas ou outros valores fora da faixa operacional.

Ao final, foram reconstruídas **734 das 738 leituras (99,46%)**. As quatro restantes não possuíam estimativa disponível e foram mantidas como nulas. A coluna booleana `potencia_reconstruida` identifica as medições recuperadas.

A reconstrução representa uma potência média do intervalo, não necessariamente a potência instantânea exata. Essa distinção deverá ser considerada na validação contra o SCADA e na avaliação dos modelos.

**Evidência:** [métricas da validação das estratégias de reconstrução](outputs/tables/fase_02_validacao_reconstrucoes.csv).

#### 3.4.3. Reconstrução da tensão MPPT

A semelhança identificada na EDA entre `MPPT1VOLTAGE` e `BUSVOLTAGE` motivou a avaliação da tensão do barramento DC como variável auxiliar para recuperar a tensão MPPT.

| Indicador da validação | Resultado |
| --- | ---: |
| Registros avaliados | 90.088 |
| Correlação de Pearson | 0,9999 |
| Erro absoluto médio | 0,1988 V |
| Erro absoluto mediano | 0,0000 V |
| Percentil 95 do erro absoluto | 2,0000 V |
| Percentil 99 do erro absoluto | 3,6000 V |
| Erro absoluto máximo | 4,0000 V |

Foram observados seis registros com tensão MPPT zerada e barramento positivo, indicando que as grandezas não são estritamente equivalentes. Entretanto, o pequeno erro observado e a disponibilidade de `BUSVOLTAGE` em todos os horários ausentes justificaram sua utilização como estimativa no mesmo equipamento e instante.

As **452 leituras ausentes foram recuperadas** (100%), sem modificar as tensões originalmente medidas, inclusive as leituras zeradas. A coluna booleana `tensao_mppt_reconstruida` registra a origem estimada das medições.

**Evidência:** [métricas da validação das estratégias de reconstrução](outputs/tables/fase_02_validacao_reconstrucoes.csv).

#### 3.4.4. Tratamento da irradiância no plano dos módulos

As 17 leituras ausentes dentro da janela noturna validada foram preenchidas com zero. Permaneceram 35 ausências nos demais horários, das quais 11 apresentavam irradiância horizontal abaixo de 10 W/m², 11 entre 10 e menos de 200 W/m² e 13 iguais ou superiores a 200 W/m².

Para os horários de baixa irradiância, foi aplicada interpolação linear somente quando as leituras no plano imediatamente anterior e posterior estavam entre 0 e 10 W/m², a irradiância horizontal também se encontrava nessa faixa e ambos os intervalos temporais eram de cinco minutos. As 11 estimativas obtidas ficaram abaixo de 1,5 W/m², mantendo coerência com as condições observadas.

As outras 24 leituras foram preservadas como ausentes. Não foi utilizada a média ou a mediana mensal, pois a irradiância depende do horário, da nebulosidade e das condições instantâneas; uma imputação inadequada alteraria diretamente o denominador do Performance Ratio (PR), podendo criar classificações artificiais de baixa performance ou mascarar falhas. A irradiância horizontal também não foi empregada como substituição direta, pois representa um plano de medição diferente.

Foram preenchidas 28 das 52 ausências inicialmente identificadas na irradiância no plano (53,85%), sendo 17 por preenchimento noturno e 11 por interpolação. A coluna `irradiancia_plano_preenchida` identifica essas imputações, mas não as leituras noturnas originalmente presentes que foram apenas corrigidas para zero.

**Evidência:** [diagnóstico e tratamento das lacunas de irradiância fora da janela noturna](outputs/tables/fase_02_diagnostico_irradiancia_ausente.csv).

#### 3.4.5. Balanço do tratamento dos valores ausentes

| Variável | Técnica aplicada | Nulos iniciais | Preenchidos | Restantes | Recuperação |
| --- | --- | ---: | ---: | ---: | ---: |
| `INTERNALAIRTEMPERATURE` | Interpolação temporal | 1.369 | 1.351 | 18 | 98,69% |
| `MPPT1VOLTAGE` | Reconstrução via barramento DC | 452 | 452 | 0 | 100,00% |
| `TOTALACTIVEPOWER` | Reconstrução via energia acumulada | 738 | 734 | 4 | 99,46% |
| `SLOPETRANSIENTIRRADIATION` | Zero noturno e interpolação restrita | 52 | 28 | 24 | 53,85% |
| `AMBIENTTEMPERATURE` | Interpolação temporal | 6 | 6 | 0 | 100,00% |
| `TEMPPVMODULE` | Interpolação temporal | 178 | 177 | 1 | 99,44% |
| `WINDSPEED` | Interpolação de lacunas isoladas | 131 | 125 | 6 | 95,42% |
| **Total** | — | **2.926** | **2.873** | **53** | **98,19%** |

A taxa de recuperação de 98,19% representa o tratamento das células ausentes existentes no início desta etapa, após a neutralização dos códigos inválidos. A baixa recuperação relativa da irradiância foi uma decisão intencional de qualidade de dados.

Os 53 valores ainda ausentes foram preservados, pois a ausência de uma variável não invalida necessariamente as outras medições da linha. A exclusão será seletiva nas próximas fases, de acordo com as variáveis necessárias a cada cálculo ou modelo.

**Evidência:** [resumo comparativo do tratamento dos valores ausentes](outputs/tables/fase_02_resumo_tratamento_nulos.csv).

### 3.5. Identificação e tratamento de outliers

#### 3.5.1. Identificação pelo método IQR

Foram elaborados 13 boxplots, distribuídos em três figuras, para identificar valores estatisticamente atípicos nas principais variáveis elétricas, meteorológicas e diárias. Os limites foram calculados a partir do intervalo interquartil (IQR = Q3 − Q1), utilizando Q1 − 1,5 × IQR e Q3 + 1,5 × IQR.

![Boxplots das variáveis elétricas e operacionais dos inversores](outputs/figures/fase_02_boxplots_outliers_inversores.png)

![Boxplots das variáveis da estação meteorológica](outputs/figures/fase_02_boxplots_outliers_estacao.png)

![Boxplots de energia diária e Performance Ratio do SCADA](outputs/figures/fase_02_boxplots_outliers_usina.png)

Os três conjuntos de boxplots e a tabela de diagnóstico pelo IQR correspondem aos dados **após o tratamento dos valores ausentes e antes da neutralização dos picos de irradiância**. Por isso, o máximo de 2.525,69 W/m² ainda aparece nessas evidências, enquanto a base tratada exportada apresenta máximo de 1.176,3989 W/m² na irradiância no plano. As visualizações preservam os extremos que fundamentaram a investigação e a decisão subsequente de tratamento.

| Variável | Limite inferior | Limite superior | Outliers inferiores | Outliers superiores | Percentual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Potência ativa (kW) | −80,38 | 169,59 | 0 | 0 | 0,00% |
| Potência DC (kW) | −81,22 | 171,83 | 0 | 0 | 0,00% |
| Temperatura interna (°C) | 9,80 | 79,40 | 0 | 48 | 0,05% |
| Tensão MPPT (V) | 965,40 | 1.095,80 | 1.440 | 2.216 | 4,04% |
| Corrente MPPT (A) | −79,65 | 167,95 | 0 | 0 | 0,00% |
| Resistência de isolamento (kΩ) | 28,38 | 69,38 | 333 | 0 | 0,37% |
| Irradiância horizontal (W/m²) | −431,25 | 718,75 | 0 | 1.002 | 11,28% |
| Irradiância no plano (W/m²) | −418,75 | 697,92 | 0 | 1.071 | 12,09% |
| Temperatura ambiente (°C) | 5,84 | 33,55 | 0 | 86 | 0,97% |
| Temperatura dos módulos (°C) | −1,65 | 47,11 | 0 | 647 | 7,29% |
| Velocidade do vento (m/s) | −2,08 | 7,85 | 0 | 276 | 3,11% |
| Energia diária (MWh) | −14,71 | 36,82 | 0 | 0 | 0,00% |
| Performance Ratio (%) | 72,14 | 88,44 | 2 | 0 | 6,45% |

Os limites do IQR não representam limites físicos. As altas proporções de outliers de irradiância decorrem, em parte, da distribuição assimétrica e da presença de muitas leituras noturnas ou de baixa irradiância. A remoção automática das observações acima de 697,92 W/m² no plano, por exemplo, eliminaria numerosas medições válidas de forte insolação.

Por outro lado, nenhuma potência ativa zerada foi classificada como outlier pelo IQR, embora a potência nula durante períodos de sol possa representar uma falha operacional. Portanto, o método estatístico foi utilizado como instrumento de identificação, complementado pela avaliação física e temporal.

**Evidência:** [diagnóstico estatístico dos outliers](outputs/tables/fase_02_diagnostico_outliers.csv).

#### 3.5.2. Investigação dos picos de irradiância

A Fase 1 identificou nove leituras no plano iguais ou superiores a 1.600 W/m², sem observações na faixa entre 1.200 e 1.600 W/m². O limite de 1.600 W/m² foi adotado exclusivamente para investigar essa descontinuidade, e não como limite físico universal.

Cada pico foi comparado com a irradiância horizontal contemporânea, as leituras no plano imediatamente anterior e posterior, a irradiância média estimada pela variação de `SLOPEDAILYIRRADIATION` e a potência ativa agregada dos inversores. A estimativa baseada no contador acumulado respeitou a continuidade de cinco minutos e o reinício diário.

| Data e hora | Irradiância no plano (W/m²) | Horizontal (W/m²) | Média do intervalo (W/m²) |
| --- | ---: | ---: | ---: |
| 01/10 11:30 | 1.952,41 | 925,10 | 995,45 |
| 06/10 13:15 | 2.289,24 | 336,87 | 330,52 |
| 11/10 08:05 | 2.105,52 | 434,67 | 437,98 |
| 14/10 13:30 | 2.525,69 | 971,88 | 1.017,36 |
| 21/10 07:55 | 2.407,58 | 470,98 | 455,18 |
| 25/10 07:30 | 1.828,95 | 358,96 | 332,42 |
| 25/10 12:10 | 2.072,03 | 1.071,46 | 1.101,38 |
| 28/10 15:55 | 2.057,54 | 445,47 | 434,88 |
| 30/10 08:05 | 2.305,31 | 504,80 | 479,62 |

Os nove picos apresentaram discrepâncias significativas em relação às medições auxiliares. A razão entre a irradiância no plano e a horizontal variou de 1,93 a 6,80. Todas as potências dos 20 inversores estavam disponíveis nos horários investigados, incluindo eventuais valores reconstruídos. A potência agregada foi utilizada como evidência complementar, não como medida independente capaz de confirmar um erro do sensor: a geração pode estar limitada por clipping ou outras condições operacionais.

Picos instantâneos podem resultar de eventos reais, como o efeito de borda de nuvem, e a irradiância instantânea não precisa coincidir com a média do intervalo. Entretanto, a combinação das discrepâncias com a descontinuidade da distribuição justificou a classificação dessas nove leituras como suspeitas.

Foi adotado um critério exploratório específico desta base: além de atingir 1.600 W/m², a leitura deve superar 1,8 vez o maior valor entre as quatro referências de irradiância disponíveis (horizontal, anterior, seguinte e média do intervalo). O fator foi escolhido com base nas discrepâncias observadas, não como regra física validada de detecção de falhas.

As nove leituras atenderam ao critério e foram substituídas por `NaN`. Não foi aplicado clipping em um valor arbitrário, pois isso introduziria estimativas sem evidência suficiente. As medições originais foram mantidas na tabela de investigação, e a coluna `irradiancia_pico_suspeito` sinaliza os registros neutralizados.

| Indicador | Antes | Depois |
| --- | ---: | ---: |
| Picos investigados ≥ 1.600 W/m² | 9 | 0 |
| Irradiância máxima no plano (W/m²) | 2.525,6912 | 1.176,3989 |
| Nulos de irradiância no plano | 24 | 33 |
| Registros da estação meteorológica | 8.880 | 8.880 |

**Evidência:** [investigação dos picos de irradiância e medições auxiliares](outputs/tables/fase_02_investigacao_picos_irradiancia.csv).

#### 3.5.3. Decisões sobre os demais valores atípicos

| Situação | Decisão | Justificativa |
| --- | --- | --- |
| Picos extremos de irradiância investigados | Neutralização | Discrepâncias combinadas com as medições auxiliares; preservação das demais informações. |
| Irradiâncias elevadas restantes | Manutenção | Possíveis condições reais de forte insolação; IQR não é um limite físico. |
| Temperaturas elevadas, tensão MPPT atípica e vento intenso | Manutenção | Não foram encontradas evidências suficientes de erro nos valores observados. |
| Resistência de isolamento baixa | Manutenção | Possível indicador de falha, relevante para a investigação operacional. |
| PR diário abaixo do limite estatístico | Manutenção | Possível redução real de desempenho da usina. |
| Potência ativa no limite de 125 kW | Manutenção | Compatível com clipping físico. |
| Operação simultânea em 60 kW | Manutenção | Indício de limitação sistêmica de geração. |
| Potência zerada com irradiância significativa | Manutenção | Possível interrupção real da geração. |
| Estimativas de potência de 126 kW | Clipping específico para 125 kW | Arredondamento do contador de energia demonstrado na validação da reconstrução. |

Foi considerada a sensibilidade do KNN a valores extremos e às diferentes escalas das variáveis, que influenciam as distâncias euclidianas, e a maior robustez da Árvore de Decisão decorrente das divisões por limiares. Não foi aplicado clipping generalizado aos limites do IQR. A preservação de eventos operacionais plausíveis é necessária para que os modelos possam aprender comportamentos relevantes ao diagnóstico.

A padronização das variáveis do KNN será ajustada somente nos dados de treino nas fases apropriadas, sem utilizar informações indevidas do conjunto de teste.

### 3.6. Validação final e exportação das bases

Após todos os tratamentos, foram realizadas verificações automáticas das dimensões, das chaves, da ordenação cronológica, do período de análise, da quantidade de inversores, dos códigos inválidos tratados e dos limites da potência ativa.

| Base | Dimensões brutas | Dimensões finais | Chaves nulas | Duplicatas | Valores ausentes finais |
| --- | --- | --- | ---: | ---: | ---: |
| Inversores | (91.626, 31) | (90.540, 27) | 0 | 0 | 22 |
| Estação meteorológica | (8.969, 17) | (8.880, 11) | 0 | 0 | 40 |
| Resumo diário da usina | (31, 25) | (31, 14) | 0 | 0 | 0 |
| **Total de valores ausentes** | — | — | — | — | **62** |

Nenhum registro ficou fora do período de análise. A ordenação cronológica e a quantidade de registros após a deduplicação foram preservadas nas três bases. Foram confirmados os 20 inversores, a ausência dos códigos inválidos anteriormente neutralizados e a faixa de potência ativa entre 0 e 125 kW nas leituras disponíveis.

Os **62 valores ausentes finais** correspondem aos 53 remanescentes do tratamento de nulos acrescidos dos nove picos de irradiância neutralizados. As 33 ausências de irradiância, os 18 valores de temperatura interna, os quatro de potência ativa, o valor de temperatura dos módulos e os seis de velocidade do vento são células ausentes, não necessariamente linhas distintas. Não houve descarte adicional de registros após a remoção das duplicatas.

A diferença entre o número de colunas após a remoção e as dimensões finais deve-se à adição de quatro indicadores booleanos de rastreabilidade:

| Coluna acrescentada | Base | Finalidade |
| --- | --- | --- |
| `potencia_reconstruida` | Inversores | Identifica as 734 potências ativas reconstruídas. |
| `tensao_mppt_reconstruida` | Inversores | Identifica as 452 tensões MPPT reconstruídas. |
| `irradiancia_plano_preenchida` | Estação meteorológica | Identifica as 28 imputações de irradiância no plano. |
| `irradiancia_pico_suspeito` | Estação meteorológica | Identifica os nove picos de irradiância neutralizados. |

As bases foram exportadas separadamente para `data/processed/`, preservando suas granularidades originais:

| Arquivo processado | Dimensões |
| --- | --- |
| `inversores_5min_tratados.csv` | (90.540, 27) |
| `estacao_meteorologica_5min_tratada.csv` | (8.880, 11) |
| `usina_diario_tratada.csv` | (31, 14) |

**Evidência:** [validação final das bases tratadas](outputs/tables/fase_02_validacao_final.csv).

### 3.7. Reprodutibilidade e limitações

A preparação foi implementada em [`src/fase_02_data_prep.py`](src/fase_02_data_prep.py), com os caminhos, constantes operacionais, critérios metodológicos e parâmetros de exportação centralizados em [`src/config.py`](src/config.py). O script pode ser executado a partir da raiz do repositório:

```bash
python src/fase_02_data_prep.py
```

A execução gera três figuras em PNG a 300 DPI, contendo 13 boxplots, nove tabelas de evidências em CSV e três bases processadas. Os CSVs utilizam codificação UTF-8 com BOM, separador por vírgula, ponto decimal e datas no formato ISO (AAAA-MM-DD HH:MM:SS). A opção `EXIBIR_FIGURAS` permite controlar a abertura das janelas, sem impedir a exportação das figuras. A reprodução depende do acesso às bases originais, conforme as instruções do [README](README.md).

Algumas limitações deverão ser consideradas nas etapas seguintes:

- A reconstrução de potência a partir da energia acumulada é uma estimativa de potência média e não uma leitura instantânea independente. Potências reconstruídas não devem ser usadas indistintamente como referência de avaliação dos modelos; os indicadores de rastreabilidade permitem sua identificação e análise de sensibilidade.
- Na seleção de atributos, deverá ser evitado o vazamento de dados decorrente da utilização de variáveis auxiliares que permitam reproduzir o alvo (por exemplo, `TODAYYIELD` e suas diferenças para potência ativa, ou `BUSVOLTAGE` para tensão MPPT). O risco depende do alvo, do horizonte de previsão e da disponibilidade da informação no momento da inferência. As flags `potencia_reconstruida` e `tensao_mppt_reconstruida` permitirão identificar medições estimadas, priorizar medições reais na avaliação e testar a sensibilidade dos modelos à inclusão de registros reconstruídos. Essas variáveis auxiliares permanecem nas bases tratadas para análises operacionais.
- As interpolações temporais foram realizadas retrospectivamente e utilizam observações dos dois lados da lacuna. Na avaliação dos modelos, será necessário evitar o uso de informações futuras indisponíveis em produção ou de observações do conjunto de teste para preparar o conjunto de treino.
- Os nove picos neutralizados são medições suspeitas, não falhas de sensor comprovadas. A regra exploratória adotada foi ajustada às características desta base.
- Horários sem transmissão e medições ausentes não são equivalentes a potência zero. As exclusões serão realizadas seletivamente conforme as variáveis necessárias, especialmente na integração, no cálculo do PR e na preparação dos modelos.
- O PR não pode ser calculado de forma confiável sem irradiância válida e potência disponível. Registros sem PR válido não devem receber automaticamente a classe de desempenho normal.

### 3.8. Conclusão da Fase 2

A preparação das três bases foi concluída com a remoção de 25 colunas sem informação útil para o projeto ou sem interpretação física documentada, a eliminação de 1.175 duplicatas exatas, a neutralização de 31 ocorrências de valores inválidos e a correção de 5.863 leituras de irradiância noturna.

Foram investigadas 1.060 sequências de valores repetidos, preservando comportamentos compatíveis com eventos operacionais reais. Recuperaram-se 2.873 das 2.926 células ausentes do diagnóstico de imputação (98,19%). A investigação dos outliers possibilitou ainda neutralizar nove picos de irradiância suspeitos com base em evidências complementares, sem remover as linhas correspondentes.

As bases tratadas mantêm 90.540 registros de inversores, 8.880 observações meteorológicas e 31 registros diários, sem duplicatas ou chaves nulas. Foram preservadas as medições restantes cuja reconstrução não pôde ser suficientemente fundamentada, assim como os sinais de possíveis falhas operacionais.

As bases tratadas constituíram a entrada da Fase 3, destinada à integração temporal dos dados, à estimativa da potência instalada em kWp, ao cálculo dos indicadores de desempenho e à validação contra o SCADA. Os diagnósticos definitivos, as estimativas de energia e receita perdidas e a recomendação de modelo permanecem reservados às fases seguintes.

## 4. Fase 3 — Integração e Engenharia de Atributos (Feature Engineering)

### 4.1. Objetivo e estratégia de integração

A Fase 3 tem por objetivo integrar as bases tratadas na Fase 2, criar os cinco atributos obrigatórios definidos na seção 4.4 do enunciado, analisar a distribuição da variável-alvo e validar os indicadores de energia e desempenho em relação ao resumo diário do sistema supervisório (SCADA).

Foram carregados os três arquivos processados, com reconversão das colunas temporais para o tipo datetime e verificação das dimensões, das chaves de identificação e do período de análise.

| Base | Dimensões iniciais | Chaves nulas | Duplicatas por chave | Valores ausentes |
| --- | --- | ---: | ---: | ---: |
| Inversores | (90.540, 27) | 0 | 0 | 22 |
| Estação meteorológica | (8.880, 11) | 0 | 0 | 40 |
| Resumo diário da usina | (31, 14) | 0 | 0 | 0 |

Foram confirmados os 20 inversores e a ausência de registros fora do período de outubro de 2026. A base diária foi mantida separadamente como referência para a validação dos indicadores agregados, evitando replicar valores diários em registros de cinco minutos.

### 4.2. Integração temporal das bases

A integração entre as bases de inversores e da estação meteorológica foi realizada pela coluna `DEVICETIME`, utilizando uma junção à esquerda (left join). A base de inversores foi adotada como referência para preservar todas as informações operacionais e energéticas, inclusive as leituras sem correspondência meteorológica.

Foi utilizada a validação `many_to_one`, pois vários inversores compartilham uma mesma leitura da estação meteorológica em cada horário. Essa restrição evita a multiplicação indevida dos registros durante a integração.

#### 4.2.1. Auditoria da cobertura temporal

| Indicador | Resultado |
| --- | ---: |
| Horários distintos dos inversores | 4.527 |
| Horários distintos da estação meteorológica | 8.880 |
| Horários presentes nas duas bases | 4.515 |
| Horários exclusivos dos inversores | 12 |
| Horários exclusivos da estação meteorológica | 4.365 |
| Registros antes da integração | 90.540 |
| Registros após a integração | 90.540 |
| Registros com correspondência meteorológica | 90.300 |
| Registros sem correspondência meteorológica | 240 |
| **Percentual de correspondência** | **99,7349%** |

A ausência de correspondência concentrou-se em 27/10/2026, quando 12 horários da estação meteorológica estavam ausentes e os 20 inversores possuíam registros. Dessa forma, 240 registros operacionais permaneceram na base integrada sem as variáveis meteorológicas correspondentes.

A lacuna de 36 horários meteorológicos identificada em 09/10 na Fase 1 não coincidiu com os horários registrados pelos inversores e, portanto, não afetou a integração.

A maior parte dos horários exclusivos da estação é compatível com as diferenças entre as janelas de transmissão: a estação meteorológica realiza medições ao longo das 24 horas do dia, enquanto os inversores registram predominantemente durante o período operacional. Esses horários exclusivos não devem ser interpretados indistintamente como falhas de coleta.

A integração preservou todas as chaves originais dos inversores, sem duplicatas ou perda de registros, resultando em uma base de dimensões **(90.540, 37)**.

**Evidência:** [auditoria diária da integração temporal](outputs/tables/fase_03_auditoria_integracao.csv).

### 4.3. Estimativa da potência instalada por inversor

#### 4.3.1. Metodologia

A potência instalada de módulos fotovoltaicos foi estimada conforme a seção 4.4 do enunciado, utilizando a mediana da razão entre a energia teórica diária acumulada (`DAILYYIELDTHEORETICAL`, em Wh) e a irradiação diária acumulada no plano dos módulos (`SLOPEDAILYIRRADIATION`, em Wh/m²), considerando a irradiância de referência de 1.000 W/m².

A estimativa numérica em kWp foi obtida por:

```text
potencia_instalada_kwp = mediana(DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION)
```

Foram utilizadas somente leituras com irradiação acumulada superior a 500 Wh/m² e energia teórica positiva, descartando resultados não finitos. A mediana reduz a influência de eventuais valores extremos e das imprecisões dos contadores acumulados.

A estimativa foi realizada individualmente para cada inversor, utilizando 67.800 registros, distribuídos igualmente entre os 20 equipamentos (3.390 leituras por inversor). As estatísticas obtidas apresentaram variações desprezíveis dentro de cada equipamento, indicando elevada consistência da capacidade inferida a partir da telemetria.

#### 4.3.2. Capacidade instalada da usina

Foram identificados quatro grupos de potência instalada:

| Potência instalada individual (kWp) | Quantidade de inversores | Inversores (sufixos do PSKEY) | Capacidade do grupo (kWp) |
| ---: | ---: | --- | ---: |
| 155,87 | 14 | 1_1, 1_2, 2_2, 2_3, 3_1, 4_1, 4_2, 4_3, 5_1, 6_1, 7_1, 7_3, 8_1 e 9_3 | 2.182,18 |
| 141,70 | 3 | 2_1, 3_3 e 5_3 | 425,10 |
| 127,53 | 2 | 3_2 e 6_3 | 255,06 |
| 113,36 | 1 | 10_3 | 113,36 |
| **Total** | **20** | — | **2.975,70** |

A capacidade instalada total estimada foi de **2.975,70 kWp (2,9757 MWp)**. Considerando os 20 inversores de potência nominal de 125 kW, a capacidade nominal AC corresponde a 2.500 kW, resultando em uma relação DC/AC de aproximadamente 1,19.

A identificação dessas diferenças complementa os resultados do boxplot de potência ativa da Fase 1. O inversor `2093517_1_10_3`, que apresentou a menor potência média e mediana entre os equipamentos, possui também a menor capacidade instalada (113,36 kWp). Seu comportamento não deve ser interpretado isoladamente como evidência de defeito.

Por outro lado, inversores com capacidades instaladas semelhantes podem apresentar desempenhos diferentes, reforçando a necessidade de comparação por indicadores normalizados, como o Performance Ratio (PR), na Fase 4.

Os valores estimados foram associados a todos os registros dos respectivos inversores, sem arredondamento prévio nos cálculos posteriores. Nenhum registro permaneceu sem capacidade instalada.

**Evidência:** [estimativa da potência instalada por inversor](outputs/tables/fase_03_potencia_instalada_inversores.csv).

### 4.4. Criação dos atributos obrigatórios

#### 4.4.1. Atributos calculados e critérios de elegibilidade

Foram criados os cinco atributos obrigatórios do enunciado:

| Atributo | Unidade | Definição |
| --- | --- | --- |
| `potencia_instalada_kwp` | kWp | Capacidade instalada DC estimada por inversor. |
| `potencia_ativa_kw` | kW | Potência ativa original (`TOTALACTIVEPOWER`) dividida por 1.000. |
| `pr_intervalo` | Adimensional | Relação entre a potência ativa observada e a potência de referência no intervalo. |
| `baixa_performance` | Binária | Classe 1 para PR inferior a 0,70 e classe 0 para PR igual ou superior a 0,70. |
| `hora_decimal` | h | Hora da leitura acrescida dos minutos divididos por 60. |

O Performance Ratio por intervalo foi calculado pela seguinte relação:

```text
PR = potencia_ativa_kw / (potencia_instalada_kwp * SLOPETRANSIENTIRRADIATION / 1000)
```

O denominador representa a potência de referência em kW, obtida a partir da capacidade instalada e da irradiância incidente no plano dos módulos.

Conforme o enunciado, o PR foi calculado somente para irradiância igual ou superior a 200 W/m², utilizando potência disponível, finita e não negativa e capacidade instalada finita e positiva. O limite reduz a instabilidade do indicador em condições de baixa irradiância.

Registros sem condições válidas de cálculo permaneceram com PR ausente e sem classificação. Não foram atribuídos valores artificiais de PR igual a zero nem classes de desempenho normal a essas observações. As potências realmente zeradas foram preservadas quando atendidos os critérios de elegibilidade, pois podem representar eventos operacionais relevantes.

#### 4.4.2. Cobertura e estatísticas do Performance Ratio

| Situação | Quantidade | Percentual (%) |
| --- | ---: | ---: |
| Irradiância ausente ou inválida | 900 | 0,9940 |
| Irradiância abaixo do limite de 200 W/m² | 36.200 | 39,9823 |
| Irradiância elegível com demais dados inválidos | 0 | 0,0000 |
| PR calculado | 53.440 | 59,0236 |
| **Total** | **90.540** | **100,0000** |

Os 900 registros com irradiância ausente ou inválida incluem os 240 registros sem correspondência meteorológica e 660 registros associados a horários com irradiância no plano ausente após os tratamentos da Fase 2.

Embora existam quatro leituras de potência ativa ausentes na base de inversores, nenhuma delas resultou em uma exclusão adicional entre os registros que já possuíam irradiância elegível. Não foram produzidos valores infinitos ou negativos de PR.

| Estatística do PR por intervalo | Resultado |
| --- | ---: |
| Registros avaliados | 53.440 |
| Média | 0,791294 |
| Desvio padrão | 0,116242 |
| Mínimo | 0,000000 |
| Primeiro quartil (25%) | 0,790440 |
| Mediana (50%) | 0,817389 |
| Terceiro quartil (75%) | 0,836021 |
| Máximo | 1,637718 |
| Registros com PR superior a 1 | 176 |
| Percentual com PR superior a 1 | 0,3293% |

O PR médio por intervalo foi de 79,13%, com mediana de 81,74%. A média inferior à mediana e a presença de leituras de potência igual a zero em intervalos elegíveis indicam a existência de observações de desempenho reduzido. Esses resultados deverão ser relacionados aos equipamentos e às condições ambientais na Fase 4.

Os 176 valores de PR superiores a 1 foram preservados, sem clipping generalizado. O PR instantâneo pode superar 100% em determinadas condições de operação e de medição, incluindo diferenças temporais entre as grandezas, oscilações de irradiância, condições térmicas favoráveis e imprecisões instrumentais. Contudo, a origem específica dessas 176 observações não foi determinada nesta fase, e valores muito elevados, como o máximo de 1,637718, merecem cautela na interpretação.

O PR médio dos intervalos não equivale ao PR diário ou mensal da usina: a agregação energética deve considerar a energia produzida e a irradiação recebida, em vez da média simples de razões calculadas sob diferentes condições de irradiância.

**Evidências:** [cobertura do cálculo do PR](outputs/tables/fase_03_cobertura_pr.csv) e [estatísticas do PR por intervalo](outputs/tables/fase_03_estatisticas_pr.csv).

#### 4.4.3. Distribuição da variável-alvo

A variável-alvo binária `baixa_performance` foi definida conforme o limiar estabelecido no enunciado. A distribuição foi analisada exclusivamente entre os registros com PR válido.

![Distribuição da variável-alvo de baixa performance](outputs/figures/fase_03_distribuicao_baixa_performance.png)

| Classe | Descrição | Quantidade | Percentual (%) |
| ---: | --- | ---: | ---: |
| 0 | Performance normal (PR ≥ 0,70) | 49.080 | 91,8413 |
| 1 | Baixa performance (PR < 0,70) | 4.360 | 8,1587 |
| **Total classificado** | — | **53.440** | **100,0000** |

Permaneceram 37.100 registros sem classificação por não atenderem aos critérios de cálculo do PR.

A distribuição apresenta uma proporção de aproximadamente 11,26 registros de performance normal para cada registro de baixa performance. Um classificador que atribuísse exclusivamente a classe majoritária alcançaria cerca de 91,84% de acurácia, mas não identificaria nenhum intervalo de baixa performance.

Esse desbalanceamento deverá ser considerado na Fase 6, com avaliação da capacidade de identificar a classe minoritária por métricas complementares à acurácia, como precisão, recall, F1-score e matriz de confusão. A escolha de estratégias de balanceamento deverá ser realizada na etapa de modelagem sem utilizar informações do conjunto de teste.

A classe 1 indica baixo PR conforme a regra do projeto, e não um diagnóstico confirmado de defeito. Uma limitação importante do rótulo é que, em inversores com 155,87 kWp de capacidade DC e limite nominal AC de 125 kW, irradiâncias superiores a aproximadamente 1.145,64 W/m² podem reduzir o PR máximo possível para menos de 0,70 mesmo com operação no limite nominal. Este comportamento decorre do clipping de potência e não implica necessariamente anomalia.

O limiar foi preservado conforme o enunciado. A quantidade de registros efetivamente afetados por essa limitação não foi determinada nesta fase.

**Evidência:** [distribuição da variável-alvo](outputs/tables/fase_03_distribuicao_baixa_performance.csv).

### 4.5. Validação da energia diária e do PR contra o SCADA

#### 4.5.1. Metodologia de cálculo da energia

Foram utilizados dois métodos de cálculo, ambos derivados da telemetria do mesmo sistema:

- **Método do contador acumulado:** máximo diário de `TODAYYIELD` por inversor, convertido de Wh para kWh e somado entre os equipamentos.
- **Método da integração da potência:** soma das potências ativas em kW por inversor, multiplicadas pela duração do intervalo de cinco minutos (5/60 h) e agregadas por dia.

O filtro de irradiância mínima utilizado no cálculo do PR por intervalo não foi aplicado à energia diária, pois excluiria parte da produção efetivamente registrada.

Na integração da potência, foram consideradas as leituras disponíveis, preservando a distinção entre valores ausentes e valores efetivamente iguais a zero. A soma com `min_count=1` evita representar grupos totalmente ausentes como geração nula.

As estimativas foram comparadas com `DAILYYIELDOFPLANT` do resumo diário da usina, convertido de Wh para kWh. A diferença foi calculada no sentido valor estimado menos valor de referência.

#### 4.5.2. Comparação da energia diária e mensal

| Indicador | SCADA | Contador acumulado | Integração da potência |
| --- | ---: | ---: | ---: |
| Dias comparados | 31 | 31 | 31 |
| Energia mensal (kWh) | 352.762,8000 | 352.762,8000 | 351.097,1161 |
| Diferença mensal (kWh) | — | 0,0000 | -1.665,6839 |
| Diferença relativa mensal (%) | — | 0,0000 | -0,4722 |
| MAE diário (kWh) | — | 0,0000 | 53,7317 |

O método do contador acumulado reproduziu a energia registrada pelo SCADA nos 31 dias, dentro da precisão numérica apresentada. A integração das leituras de potência apresentou uma subestimação mensal de aproximadamente 1,666 MWh (0,47%).

A maior discrepância diária ocorreu em 15/10/2026, quando a energia obtida pelo contador e pelo SCADA foi de 5.374,30 kWh, enquanto a integração da potência resultou em 3.737,54 kWh, uma diferença aproximada de 1.636,76 kWh (-30,46%). Essa divergência motivou a investigação das lacunas de transmissão.

#### 4.5.3. Comparação do Performance Ratio diário

O PR diário da usina foi calculado pela razão entre a energia produzida e a energia teórica de referência, utilizando a capacidade instalada total estimada e a irradiação acumulada diária no plano dos módulos.

```text
PR_diario = energia_diaria_kwh / (potencia_instalada_total_kwp * irradiacao_diaria_kwh_m2)
```

A irradiação acumulada diária foi obtida pelo máximo de `SLOPEDAILYIRRADIATION` diretamente na base da estação meteorológica, evitando a repetição dessa grandeza para cada inversor na base integrada. A diferença absoluta máxima em relação à coluna `DAILYIRRADIATION` do SCADA foi de aproximadamente 0,0000005 kWh/m².

O PR diário foi calculado para os dois métodos de energia e comparado com `PLANTPR` do resumo diário.

| Indicador | SCADA | Contador acumulado | Integração da potência |
| --- | ---: | ---: | ---: |
| PR médio diário (%) | 79,2355 | 79,2347 | 78,4110 |
| Diferença média (p.p.) | — | -0,0007 | -0,8245 |
| MAE diário (p.p.) | — | 0,0020 | 0,8247 |

O método do contador acumulado apresentou concordância próxima à precisão de arredondamento dos indicadores do SCADA. A integração da potência apresentou maior divergência, especialmente em 15/10, quando o PR estimado foi de 57,41%, em comparação com 82,55% no SCADA, diferença de aproximadamente -25,14 pontos percentuais.

Os valores da tabela representam a média aritmética dos PRs diários, não o PR mensal ponderado pela irradiação.

A comparação confirma a consistência das unidades, da capacidade estimada e das fórmulas utilizadas, mas não constitui validação independente da precisão dos sensores. Os contadores de energia, o resumo diário e a capacidade inferida pertencem ao mesmo sistema de telemetria e podem compartilhar informações ou pressupostos de cálculo.

**Evidências:** [comparação diária de energia e PR contra o SCADA](outputs/tables/fase_03_validacao_diaria_scada.csv) e [resumo da validação contra o SCADA](outputs/tables/fase_03_resumo_validacao_scada.csv).

#### 4.5.4. Investigação da lacuna de transmissão de 15/10

A investigação foi realizada individualmente por inversor e por dia, identificando diferenças superiores a cinco minutos entre registros consecutivos. Essa estratégia evita interpretar a ausência natural de registros entre dias como falha de transmissão.

Foi identificada uma lacuna simultânea nos 20 inversores em 15/10/2026:

| Indicador | Resultado |
| --- | --- |
| Última leitura antes da lacuna | 12:55 |
| Primeira leitura após a lacuna | 14:35 |
| Horários intermediários ausentes | 13:00 a 14:30 |
| Intervalos ausentes por inversor | 19 |
| Inversores afetados | 20 |
| Total de registros ausentes | 380 |
| Energia não capturada pela integração da potência | 1.634,1103 kWh |

A energia não capturada foi estimada pela variação do contador acumulado entre as leituras anterior e posterior à lacuna, descontando a contribuição da leitura final, que já havia sido contabilizada pela integração da potência.

O valor estimado explica aproximadamente 99,84% da divergência energética daquele dia e 98,10% da divergência mensal entre os métodos. A concordância entre o contador acumulado e o SCADA, associada à variação positiva do contador durante a lacuna, fornece forte evidência de uma interrupção na disponibilidade da telemetria, e não de uma perda equivalente de geração.

A causa específica da ausência simultânea das leituras não foi determinada. A energia estimada de 1.634,11 kWh representa produção não capturada pelo método de integração da potência, não devendo ser contabilizada como perda operacional nem convertida em perda financeira nas fases posteriores.

O contador acumulado foi considerado a referência mais adequada, nesta base, para representar a energia efetivamente registrada por dia. Para análises por intervalo, as lacunas devem continuar explícitas, sem imputação indiscriminada de potência ou PR.

**Evidência:** [investigação das lacunas de transmissão](outputs/tables/fase_03_lacunas_transmissao_inversores.csv).

### 4.6. Validação final e exportação da base integrada

A base integrada foi submetida a verificações automáticas de integridade, incluindo a preservação dos registros e chaves originais, a ausência de duplicatas e chaves nulas, a ordenação temporal, a presença dos cinco atributos obrigatórios e a consistência dos indicadores calculados.

| Indicador | Resultado |
| --- | ---: |
| Registros integrados | 90.540 |
| Colunas finais | 42 |
| Inversores | 20 |
| Capacidade instalada total (kWp) | 2.975,70 |
| Registros sem correspondência meteorológica | 240 |
| Registros com PR calculado | 53.440 |
| Registros sem PR e sem classificação | 37.100 |
| Performance normal | 49.080 |
| Baixa performance | 4.360 |
| Valores ausentes (células) | 77.326 |
| Chaves nulas | 0 |
| Duplicatas por chave | 0 |
| Registros fora do período | 0 |
| Verificações finais aprovadas | 11 de 11 |

Dos 77.326 valores ausentes, 74.200 correspondem aos 37.100 registros sem PR e aos mesmos 37.100 registros sem classificação. As demais 3.126 células ausentes correspondem às ausências nas variáveis integradas e na potência ativa convertida. O total representa células, e não quantidade de linhas descartadas.

Todas as verificações finais foram aprovadas. A exportação foi realizada para `data/processed/base_integrada_5min.csv`, com 90.540 linhas e 42 colunas, preservando os registros fora dos critérios de elegibilidade do PR e os indicadores de rastreabilidade criados na Fase 2.

A seleção dos registros para cada análise ou modelo será realizada conforme os respectivos objetivos, evitando descartar informações úteis antecipadamente.

**Evidência:** [validação final da base integrada](outputs/tables/fase_03_validacao_final.csv).

### 4.7. Reprodutibilidade e limitações

A integração e a engenharia de atributos foram implementadas em [`src/fase_03_feature_engineering.py`](src/fase_03_feature_engineering.py), com os parâmetros e caminhos centralizados em [`src/config.py`](src/config.py). A execução depende das três bases processadas na Fase 2 e pode ser realizada a partir da raiz do repositório:

```bash
python src/fase_03_feature_engineering.py
```

A fase gera uma figura PNG a 300 DPI, nove tabelas de evidências em CSV e uma base integrada. Os arquivos CSV seguem o padrão de codificação UTF-8 com BOM, separador por vírgula e ponto decimal. A opção `EXIBIR_FIGURAS` controla a exibição das visualizações sem impedir sua exportação.

As limitações e cuidados metodológicos para as fases seguintes são:

- **Capacidade instalada:** a estimativa é derivada da telemetria, não de uma conferência independente dos projetos elétricos ou dos módulos instalados. As diferenças de capacidade devem ser consideradas antes de comparar a potência absoluta dos inversores.
- **Cobertura dos indicadores:** intervalos sem meteorologia, potência válida ou irradiância suficiente não permitem cálculo confiável do PR. Ausência de telemetria não equivale a ausência de geração.
- **PR superior a 1:** os valores foram preservados para análise; sua origem não foi individualmente confirmada nesta fase.
- **Limitações do alvo:** baixa performance, conforme o limiar do enunciado, não implica necessariamente defeito operacional. O clipping na potência nominal, limitações sistêmicas de geração, condições ambientais e características do equipamento precisam ser considerados no diagnóstico.
- **Validação energética:** a concordância com o SCADA demonstra consistência dos cálculos, não precisão independente das medições. A energia não capturada pela integração da potência não deve ser confundida com energia efetivamente perdida.
- **Vazamento de dados:** o próprio `pr_intervalo` e qualquer transformação que revele diretamente a variável-alvo não devem ser empregados como atributos preditivos do classificador. A potência ativa participa diretamente da definição do alvo; seu uso e o das demais variáveis da fórmula deverão ser avaliados conforme a finalidade do modelo e as informações disponíveis em produção. Irradiância e capacidade instalada, isoladamente, não configuram necessariamente vazamento.
- **Reconstruções e separação temporal:** os indicadores de rastreabilidade da Fase 2 deverão ser considerados na avaliação dos modelos, especialmente para evitar circularidade envolvendo `TODAYYIELD`, `BUSVOLTAGE` e valores reconstruídos, bem como o uso de informação futura indisponível no momento da previsão.
- **Desbalanceamento:** a classe de baixa performance representa aproximadamente 8,16% dos registros classificados. A avaliação dos modelos deverá considerar o desempenho da classe minoritária e os custos dos erros de classificação.

### 4.8. Conclusão da Fase 3

A integração temporal foi concluída com a preservação dos 90.540 registros dos inversores e correspondência meteorológica de 99,7349%. Foram criados os cinco atributos obrigatórios, estimada uma capacidade instalada total de 2.975,70 kWp e classificados 53.440 registros, dos quais 4.360 (8,16%) apresentaram baixa performance conforme o limiar definido no enunciado.

A identificação dos quatro grupos de capacidade instalada complementou a interpretação da distribuição de potência observada na Fase 1, especialmente para o inversor `2093517_1_10_3`. A comparação normalizada pelo PR será necessária para investigar o desempenho relativo dos equipamentos.

A validação demonstrou concordância entre o contador acumulado e a energia registrada pelo SCADA (352,76 MWh). A divergência observada na integração de potência foi explicada principalmente pela lacuna simultânea de transmissão em 15/10, distinguindo a indisponibilidade de telemetria de perdas efetivas de geração.

A base integrada foi validada e exportada com 42 colunas, sem duplicatas ou chaves nulas, constituindo a base de trabalho para a Fase 4. Nessa etapa serão investigadas as relações entre condições ambientais e geração, os inversores com desempenho reduzido, as causas prováveis das anomalias e as estimativas de perdas energéticas conforme os requisitos do enunciado, considerando também os eventos de limitação simultânea a 60 kW identificados nas fases anteriores.

## 5. Próximas etapas do relatório

| Fase | Estado |
| --- | --- |
| 4 — Correlação e Análise de Performance | A desenvolver |
| 5 — Modelo de Regressão | A desenvolver |
| 6 — Modelo de Classificação | A desenvolver |
| 7 — Avaliação e Recomendação de Negócio | A desenvolver |

## Referências do projeto

- Enunciado do Projeto Avaliativo — Machine Learning e Visão Computacional [T4], especialmente o dicionário de dados (seção 4), os requisitos das fases (seção 6) e as exigências de documentação (seção 7).
- Bases de telemetria e resumo diário do SCADA de outubro de 2026, disponibilizadas para o projeto.
- Código-fonte, tabelas e figuras das Fases 1, 2 e 3, referenciados ao longo deste relatório.
