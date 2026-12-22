# ☀️ Produção e Performance de uma Usina Solar Fotovoltaica

Projeto avaliativo de **Machine Learning e Visão Computacional — SCTEC/SENAI 2026**.

**Status do projeto:** Fases 1, 2 e 3 concluídas. Próxima etapa: correlação clima × geração e análise de performance.

## Sobre o Projeto

Este projeto tem como objetivo analisar a produção e a performance de uma usina solar fotovoltaica durante o mês de outubro de 2026, utilizando dados de telemetria provenientes de um sistema SCADA (*Supervisory Control and Data Acquisition*).

A proposta consiste em desenvolver um pipeline completo de Ciência de Dados, desde a exploração e preparação dos dados até a implementação de modelos de Machine Learning, buscando identificar perdas de geração, diagnosticar problemas nos inversores e detectar automaticamente períodos de baixa performance.

A análise considera uma usina composta por 20 inversores string, com potência nominal de 125 kW cada (2.500 kW AC no total) e aproximadamente 3 MWp de módulos fotovoltaicos. Na Fase 3, a potência DC instalada foi estimada em **2.975,70 kWp (2,9757 MWp)**, distribuída em quatro grupos de capacidade por inversor, com relação DC/AC de aproximadamente 1,19.

### Objetivos

- Investigar a relação entre as condições meteorológicas e a geração de energia.
- Calcular indicadores de desempenho, especialmente o *Performance Ratio* (PR).
- Identificar inversores com comportamento anormal e possíveis causas de falhas.
- Desenvolver modelos de regressão para estimar a geração esperada de um inversor saudável.
- Desenvolver modelos de classificação para detectar intervalos de baixa performance.
- Estimar as perdas energéticas e financeiras da usina.
- Avaliar os modelos considerando o impacto operacional e financeiro de seus erros.

## Bases de Dados

O projeto utiliza três arquivos CSV exportados do sistema SCADA da usina, identificada pelo PSID 2093517.

| Arquivo | Descrição |
|---|---|
| `inversores_5min_out2026.csv` | Telemetria dos 20 inversores, com leituras de potência, tensão, corrente, temperatura e energia. |
| `estacao_meteorologica_5min_out2026.csv` | Dados meteorológicos, incluindo irradiância, temperatura ambiente, temperatura dos módulos e velocidade do vento. |
| `usina_diario_out2026.csv` | Resumo diário de produção, irradiação e Performance Ratio da usina. |

**Período analisado:** 01/10/2026 a 31/10/2026.

> Os CSVs originais e as bases processadas não são versionados neste repositório, conforme orientação do projeto avaliativo. As tabelas e figuras de evidências são geradas pelos scripts. Os arquivos originais são fornecidos pelo curso na pasta do projeto no Google Drive; o link de download não foi informado no enunciado disponível.

## Tecnologias e Bibliotecas

O projeto é desenvolvido em Python, utilizando as seguintes ferramentas:

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem principal |
| Pandas | Manipulação e análise de dados |
| NumPy | Operações numéricas |
| Matplotlib | Visualização de dados |
| Seaborn | Visualização estatística |
| Scikit-learn | Modelos de Machine Learning e métricas |
| Imbalanced-learn | Técnicas de balanceamento de classes |
| Git e GitHub | Versionamento e gerenciamento do projeto |
| Antigravity IDE | Ambiente de desenvolvimento |

## Estrutura do Repositório

```text
projeto-usina-solar/
├── outputs/
│   ├── figures/                        # Gráficos gerados pelas análises
│   └── tables/                         # Tabelas e resultados exportados
├── src/
│   ├── config.py                       # Configurações gerais do projeto
│   ├── fase_01_eda.py                  # Carga e análise exploratória
│   ├── fase_02_data_prep.py            # Tratamento e limpeza dos dados
│   └── fase_03_feature_engineering.py  # Integração e engenharia de atributos
├── .gitignore
├── README.md
├── report.md
└── requirements.txt
```

O diretório `data/` é utilizado localmente e não integra a estrutura versionada.

- `data/raw/`: armazena os três CSVs originais fornecidos pelo curso.
- `data/processed/`: criado automaticamente pela Fase 2 para armazenar os três CSVs tratados e, após a Fase 3, a base integrada com os atributos calculados.

Os arquivos originais permanecem inalterados.

A estrutura será atualizada conforme a implementação
das próximas fases do projeto.

## Etapas do Desenvolvimento

A aplicação será desenvolvida em sete fases, seguindo o roteiro estabelecido no projeto avaliativo.

### Fase 1 — Carga e Análise Exploratória (EDA)
Carregamento das três bases de dados, análise estatística descritiva, identificação inicial de inconsistências e visualização das principais variáveis.

### Fase 2 — Tratamento e Limpeza (Data Prep)
Remoção de colunas sem informação útil e duplicidades, conversão de datas, tratamento de leituras inválidas e ausentes, investigação de sensores travados e outliers, validação e exportação das bases tratadas.

### Fase 3 — Integração e Feature Engineering
Integração temporal das bases de inversores e meteorologia, estimativa da potência instalada, criação dos cinco atributos obrigatórios, análise da distribuição da variável-alvo, validação dos indicadores diários contra o SCADA e exportação da base integrada.

### Fase 4 — Correlação Clima × Geração e Análise de Performance
Análise das relações entre as condições meteorológicas e a geração de energia, cálculo do PR por inversor e identificação de equipamentos com problemas.

### Fase 5 — Regressão: Modelo de Geração Esperada
Implementação e avaliação de modelos de regressão utilizando KNN e Árvore de Decisão para estimar a geração esperada dos inversores saudáveis.

### Fase 6 — Classificação: Detector de Baixa Performance
Implementação e avaliação de modelos de classificação utilizando KNN e Árvore de Decisão para identificar intervalos de baixa performance.

### Fase 7 — Avaliação e Veredito de Negócio
Avaliação dos modelos, análise das matrizes de confusão, cálculo dos custos dos erros de classificação e escolha do modelo mais adequado para utilização na usina.

## Resumo Executivo

### Fase 1 — Análise Exploratória (EDA)

A análise dos dados da usina fotovoltaica referentes a outubro
de 2026 permitiu identificar inconsistências na telemetria,
diferenças de desempenho entre inversores e comportamentos
operacionais que serão investigados nas próximas etapas.

#### Principais resultados

| Indicador | Resultado |
| --- | ---: |
| Inversores analisados | 20 |
| Potência nominal AC da usina | 2.500 kW |
| Energia total registrada no mês | 352,76 MWh |
| Energia média diária | 11,38 MWh |
| Maior produção diária (19/10) | 18,9692 MWh |
| Menor produção diária (06/10) | 3,4101 MWh |
| Cobertura temporal da estação meteorológica | 99,46% |
| Disponibilidade de potência nos horários observados | 99,18% |

#### Principais achados

- Identificação de 1.175 registros duplicados, 11 colunas
  completamente vazias e 13 colunas constantes.
- Detecção de códigos de erro na potência ativa e valores
  fisicamente impossíveis nas medições de temperatura.
- Distribuição assimétrica da irradiância e presença de
  picos extremos que necessitam de investigação.
- Concentração de 67,17% das leituras de potência zerada
  nos inversores `2093517_1_9_3` e `2093517_1_2_1`.
- Menor potência média registrada no inversor
  `2093517_1_10_3`, constituindo um indício a investigar.
- Produção energética 17,15% inferior em 25/10 em relação
  a 19/10, apesar da irradiação aproximadamente 0,69% superior.

Os resultados obtidos orientam as decisões de tratamento,
integração e análise de performance das próximas fases.
As diferenças observadas ainda não constituem diagnósticos
definitivos de falhas ou estimativas de energia perdida.

### Fase 2 — Tratamento e Limpeza (Data Prep)

A preparação dos dados tratou as inconsistências identificadas na análise
exploratória, preservando os registros originais e os eventos físicos relevantes
para a investigação de performance.

#### Principais resultados

| Indicador | Resultado |
| --- | ---: |
| Colunas removidas | 25 |
| Duplicatas exatas removidas | 1.175 |
| Valores inválidos de potência e temperatura neutralizados | 31 |
| Leituras de irradiância noturna corrigidas para zero | 5.863 |
| Sequências de valores repetidos investigadas | 1.060 |
| Valores ausentes recuperados na etapa de imputação | 2.873 de 2.926 (98,19%) |
| Potências ativas reconstruídas | 734 |
| Tensões MPPT reconstruídas | 452 |
| Picos suspeitos de irradiância neutralizados | 9 |
| Valores ausentes restantes após todos os tratamentos | 62 |

#### Principais decisões e achados

- As leituras inválidas foram neutralizadas como nulos, evitando alterações
  nas demais informações de cada registro.
- A interpolação temporal foi restrita a lacunas curtas; a potência ativa
  e a tensão MPPT foram reconstruídas com variáveis auxiliares, após validação
  das estimativas.
- Foram preservadas as sequências de potência no limite nominal e as leituras
  zeradas coerentes com possíveis eventos operacionais. Foram identificadas
  514 ocorrências de corrente e potências zeradas com irradiância no plano
  igual ou superior a 200 W/m², antes das imputações.
- A operação simultânea dos 20 inversores em 60 kW é um indício de limitação
  sistêmica de geração, a ser investigado nas próximas fases.
- Nove picos suspeitos de irradiância foram neutralizados após comparação com
  outras medições. Os valores atípicos plausíveis foram preservados.
- As ausências que não puderam ser recuperadas com justificativa suficiente
  foram mantidas como nulos; quatro colunas booleanas registram a origem dos
  valores reconstruídos, preenchidos ou neutralizados.

#### Bases tratadas

| Base | Dimensões finais | Valores ausentes |
| --- | ---: | ---: |
| Inversores | 90.540 × 27 | 22 |
| Estação meteorológica | 8.880 × 11 | 40 |
| Resumo diário da usina | 31 × 14 | 0 |

As três bases foram validadas e exportadas sem duplicatas, chaves nulas
ou registros fora do período analisado. A potência ativa disponível
permanece entre 0 e 125 kW por inversor.

As conclusões detalhadas, as regras de tratamento e as limitações estão
documentadas no relatório técnico.

### Fase 3 — Integração e Feature Engineering

A integração temporal preservou os registros dos inversores e permitiu
calcular os atributos de desempenho definidos no enunciado, incluindo o
Performance Ratio por intervalo e a variável-alvo de baixa performance.

#### Principais resultados

| Indicador | Resultado |
| --- | ---: |
| Dimensões da base integrada | 90.540 × 42 |
| Correspondência meteorológica | 99,7349% |
| Registros sem correspondência meteorológica | 240 |
| Potência instalada DC estimada | 2.975,70 kWp |
| Relação DC/AC | 1,19 |
| Atributos obrigatórios criados | 5 |
| Registros com PR calculado | 53.440 |
| PR médio por intervalo | 79,13% |
| PR mediano por intervalo | 81,74% |
| Performance normal (classe 0) | 49.080 (91,84%) |
| Baixa performance (classe 1) | 4.360 (8,16%) |
| Registros sem classificação | 37.100 |
| Validações finais aprovadas | 11 de 11 |

#### Principais decisões e achados

- A junção à esquerda (`left join`) preservou todos os registros dos
  inversores. Os 240 registros sem correspondência meteorológica concentram-se
  em 12 horários de 27/10, associados à lacuna identificada na Fase 1.
- Foram identificados quatro grupos de capacidade instalada. O inversor
  `2093517_1_10_3`, com menor potência média na EDA, também possui a menor
  capacidade DC (113,36 kWp). A potência absoluta não deve ser utilizada
  isoladamente para diagnosticar falhas.
- O PR foi calculado somente com irradiância no plano igual ou superior a
  200 W/m² e dados válidos. Os 176 valores de PR superiores a 1 (0,3293%)
  foram preservados para investigação; registros inelegíveis permaneceram
  sem PR e sem classificação.
- A variável-alvo apresenta desbalanceamento de aproximadamente 11,26
  registros de performance normal para cada registro de baixa performance.
  O baixo PR não implica necessariamente defeito: eventos como clipping
  no limite nominal podem afetar o rótulo.
- O contador acumulado reproduziu a energia mensal do SCADA (352,76 MWh).
  A integração da potência subestimou esse total em 1.665,68 kWh; uma
  lacuna simultânea de transmissão nos 20 inversores em 15/10 explica
  aproximadamente 98,10% da divergência. Trata-se de energia não capturada
  pela integração, e não de uma perda real de geração demonstrada.

A validação contra o SCADA demonstra a consistência dos cálculos, não uma
validação independente da precisão dos sensores. Os critérios de cálculo,
a investigação da lacuna e as limitações relacionadas ao rótulo e ao
vazamento de dados estão detalhados no [relatório técnico](report.md).

#### Base integrada

| Arquivo | Dimensões | Valores ausentes (células) |
| --- | ---: | ---: |
| `base_integrada_5min.csv` | 90.540 × 42 | 77.326 |

A base integrada preserva as chaves originais, sem duplicatas ou chaves
nulas, bem como os indicadores de rastreabilidade da Fase 2. A maior parte
das células ausentes corresponde ao PR e à variável-alvo dos registros
inelegíveis. Os filtros para análise e modelagem serão aplicados conforme
os objetivos de cada fase.

### Resultados das próximas fases

Os diagnósticos definitivos dos inversores, as estimativas
de perdas energéticas e financeiras, a avaliação dos modelos
de Machine Learning e a recomendação para utilização em
produção serão incorporados conforme o avanço do projeto.

### Relatório técnico

As análises detalhadas, os gráficos, as tabelas, as
justificativas metodológicas e as conclusões de cada fase
estão disponíveis no relatório técnico.

📄 **[Acessar o Relatório Técnico (report.md)](report.md)**

O relatório será atualizado ao longo do desenvolvimento, reunindo os principais resultados de cada fase e as conclusões obtidas.

## Dicionário de Dados

O dicionário abaixo reúne as variáveis SCADA preservadas nas bases tratadas
e os atributos criados nas Fases 2 e 3, com suas descrições e unidades,
conforme a seção 4 do enunciado do projeto.
Os nomes originais, inclusive as grafias `VIELD` e `REACTVE`, foram mantidos
para assegurar a rastreabilidade.

### Inversores

Base de origem: `inversores_5min_out2026.csv`.

| Variável | Descrição | Unidade |
| --- | --- | --- |
| `PSKEY` | Identificador individual do inversor. | — |
| `DEVICETIME` | Data e hora local da leitura, em intervalos de cinco minutos. | Data/hora |
| `TODAYYIELD` | Energia acumulada no dia até o instante da leitura. | Wh |
| `TOTALYIELD` | Energia acumulada desde a instalação do inversor. | Wh |
| `TOTALONGRIDRUNNINGTIME` | Tempo acumulado de conexão à rede. | h |
| `INTERNALAIRTEMPERATURE` | Temperatura interna do inversor. | °C |
| `MPPT1VOLTAGE` | Tensão DC na entrada do MPPT. | V |
| `MPPT1CURRENT` | Corrente DC na entrada do MPPT. | A |
| `TOTALDCPOWER` | Potência DC recebida dos módulos. | W |
| `ABLINEVOLTAGE`, `BCLINEVOLTAGE`, `CALINEVOLTAGE` | Tensões de linha da saída AC. | V |
| `PHASEACURRENT`, `PHASEBCURRENT`, `PHASECCURRENT` | Correntes de fase da saída AC. | A |
| `TOTALACTIVEPOWER` | Potência ativa entregue à rede. | W |
| `TOTALREACTVEPOWER` | Potência reativa. | var |
| `TOTALPOWERFACTOR` | Fator de potência. | Adimensional |
| `GRIDFREQUENCY` | Frequência da rede elétrica. | Hz |
| `TOTALAPPARENTPOWER` | Potência aparente. | VA |
| `DAILYYIELDTHEORETICAL` | Energia teórica acumulada no dia até o instante. | Wh |
| `CURRENTMONTHSYIELD` | Energia acumulada no mês. | Wh |
| `NEGATIVEVOLTAGETOGROUND` | Tensão do polo negativo em relação à terra. | V |
| `ARRAYINSULATIONRESISTANCE` | Resistência de isolamento do arranjo fotovoltaico. | kΩ |
| `BUSVOLTAGE` | Tensão do barramento DC interno. | V |

### Estação meteorológica

Base de origem: `estacao_meteorologica_5min_out2026.csv`.

| Variável | Descrição | Unidade |
| --- | --- | --- |
| `DEVICETIME` | Data e hora local da leitura meteorológica. | Data/hora |
| `TRANSIENTHORIZONTALIRRADIATION` | Irradiância instantânea horizontal (GHI). | W/m² |
| `DAILYHORIZONTALIRRADIATION` | Irradiação horizontal acumulada no dia. | Wh/m² |
| `SLOPETRANSIENTIRRADIATION` | Irradiância instantânea no plano dos módulos (POA). | W/m² |
| `SLOPEDAILYIRRADIATION` | Irradiação acumulada no dia no plano dos módulos. | Wh/m² |
| `AMBIENTTEMPERATURE` | Temperatura ambiente. | °C |
| `TEMPPVMODULE` | Temperatura na traseira do módulo de referência. | °C |
| `WINDSPEED` | Velocidade do vento. | m/s |
| `WINDSPEEDSCALE` | Intensidade do vento na escala Beaufort. | Escala de 0 a 12 |

### Resumo diário da usina

Base de origem: `usina_diario_out2026.csv`.

| Variável | Descrição | Unidade |
| --- | --- | --- |
| `DATA` | Data do resumo diário. | Data |
| `DAILYYIELDOFPLANT`, `DAILYVIELDBYINVERTER`, `DAILYLOADCONSUMPTION` | Energia diária produzida pela usina, repetida pelo SCADA nos três campos. | Wh |
| `PLANTTOTALVIELD`, `INVERTERTOTALVIELD`, `TOTALLOADCONSUMPTION` | Energia acumulada desde a instalação, ao fim do dia. | Wh |
| `DAILYIRRADIATION` | Irradiação diária no plano dos módulos. | Wh/m² |
| `DAILYVIELDTH` | Energia teórica diária da usina. | Wh |
| `PLANTPR`, `INVERTERPR` | Performance Ratio diário calculado pelo SCADA. | Razão adimensional |
| `PLANTEQUIVALENTHOURS`, `DAILYEQUIVALENTHOURSOFINVERTER` | Horas equivalentes de geração (energia ÷ potência instalada). | kWh/kWp |
| `PLANTAMBIENTTEMPERATURE` | Temperatura ambiente média no período diurno. | °C |

As datas foram convertidas para o tipo temporal e exportadas em formato ISO
(`AAAA-MM-DD HH:MM:SS`). As unidades originais foram preservadas nas bases
tratadas; conversões para visualizações não alteram essas unidades.
A relação das 25 colunas removidas e seus motivos encontra-se em
[Colunas removidas na Fase 2](outputs/tables/fase_02_colunas_removidas.csv).

### Colunas de rastreabilidade — Fase 2

Estas quatro variáveis foram efetivamente criadas durante a preparação dos dados.

| Variável | Base | Descrição | Tipo |
| --- | --- | --- | --- |
| `potencia_reconstruida` | Inversores | Indica potência ativa ausente recuperada pela variação do contador `TODAYYIELD` no intervalo anterior. | Booleano |
| `tensao_mppt_reconstruida` | Inversores | Indica tensão MPPT ausente recuperada a partir de `BUSVOLTAGE` no mesmo instante. | Booleano |
| `irradiancia_plano_preenchida` | Estação meteorológica | Indica irradiância ausente preenchida com zero na janela noturna ou por interpolação restrita; não marca os resíduos noturnos já medidos que foram corrigidos. | Booleano |
| `irradiancia_pico_suspeito` | Estação meteorológica | Indica leitura de irradiância no plano neutralizada como nulo após a investigação de um pico suspeito. | Booleano |

Nessas colunas, `True` indica a aplicação do tratamento específico, e `False`
indica que esse tratamento não foi aplicado. Na base integrada, os indicadores
da estação meteorológica permanecem ausentes quando não há correspondência
temporal, o que não equivale a `False`. Os indicadores permitem distinguir
medições observadas de valores reconstruídos ou tratados nas análises posteriores.
Na modelagem, será avaliado o risco de vazamento de dados associado às variáveis
auxiliares utilizadas na reconstrução.

### Colunas calculadas obrigatórias — Fase 3

As cinco variáveis definidas na seção 4.4 do enunciado foram implementadas
na base integrada `base_integrada_5min.csv`.

| Variável | Descrição e cálculo | Unidade |
| --- | --- | --- |
| `potencia_instalada_kwp` | Capacidade DC estimada por inversor: mediana de `DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION`, considerando irradiação acumulada superior a 500 Wh/m², energia teórica positiva e resultados finitos. | kWp |
| `potencia_ativa_kw` | Potência ativa convertida de W para kW: `TOTALACTIVEPOWER / 1000`. Valores ausentes são preservados. | kW |
| `pr_intervalo` | Performance Ratio por intervalo: `potencia_ativa_kw / (potencia_instalada_kwp * SLOPETRANSIENTIRRADIATION / 1000)`. Calculado somente com POA ≥ 200 W/m², potência finita e não negativa e capacidade finita e positiva. | Razão adimensional |
| `baixa_performance` | Variável-alvo binária: 1 quando o PR válido é inferior a 0,70; 0 quando é igual ou superior a 0,70. Registros sem PR válido permanecem sem classificação. | 0 ou 1 (ou ausente) |
| `hora_decimal` | Hora da leitura em representação numérica: hora + minuto / 60, obtida de `DEVICETIME`. | h |

A base integrada possui granularidade de cinco minutos nos horários observados,
com uma linha por combinação de `PSKEY` e `DEVICETIME`. Contém as 27 colunas
da base tratada de inversores, 10 colunas meteorológicas adicionais (a chave
temporal é compartilhada) e os cinco atributos acima, totalizando 42 colunas.
O resumo diário da usina permanece em uma base separada, utilizada para
validar os indicadores agregados.

Os atributos de desempenho não recebem valores artificiais para substituir
medições inválidas. O próprio PR e as variáveis capazes de reproduzir
diretamente o alvo deverão ser avaliados quanto ao vazamento de dados antes
da construção dos modelos de classificação.

O dicionário será atualizado conforme a implementação e a validação das próximas fases.

## Premissas Financeiras

Para estimar o impacto financeiro das perdas e avaliar os modelos, serão utilizadas as premissas fornecidas no enunciado:

| Premissa | Valor |
|---|---:|
| Valor da energia | R$ 0,50/kWh |
| Custo de um Falso Positivo | R$ 0,60 por alerta indevido |
| Custo de um Falso Negativo | Energia perdida estimada × R$ 0,50/kWh |

A escolha do modelo final considerará não apenas suas métricas estatísticas, mas também o impacto financeiro e operacional dos erros de classificação.

## Como executar o projeto

### 1. Clonar o repositório

```bash
git clone https://github.com/arturcorreaf/projeto-usina-solar.git
cd projeto-usina-solar
```

### 2. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 3. Obter as bases de dados

Obtenha os três arquivos CSV disponibilizados pelo curso
para a realização do projeto avaliativo:

- `inversores_5min_out2026.csv`
- `estacao_meteorologica_5min_out2026.csv`
- `usina_diario_out2026.csv`

Crie o diretório `data/raw/` na raiz do projeto e coloque
os três arquivos nessa pasta.

As bases de dados originais não são versionadas no GitHub,
conforme as orientações do projeto avaliativo.

### 4. Executar as etapas do projeto

Os comandos devem ser executados a partir da raiz do repositório.

| Fase | Comando |
|---|---|
| Fase 1 - Análise Exploratória | `python src/fase_01_eda.py` |
| Fase 2 - Tratamento e Limpeza | `python src/fase_02_data_prep.py` |
| Fase 3 - Integração e Feature Engineering | `python src/fase_03_feature_engineering.py` |

Execute as fases na ordem apresentada. A Fase 2 carrega os CSVs originais
de `data/raw/` e não depende dos arquivos exportados pela EDA. A Fase 3
depende das três bases tratadas geradas pela Fase 2, que devem estar
disponíveis em `data/processed/` antes de sua execução.

Os resultados são exportados automaticamente para os diretórios
`outputs/figures/` e `outputs/tables/`. Após executar as três fases em
diretórios de saída sem arquivos de outras fases, são geradas 11 figuras e
40 tabelas de evidências:

| Fase | Figuras | Tabelas | Bases processadas |
| --- | ---: | ---: | ---: |
| 1 - EDA | 7 | 22 | 0 |
| 2 - Data Prep | 3 | 9 | 3 |
| 3 - Feature Engineering | 1 | 9 | 1 |
| **Total** | **11** | **40** | **4** |

Os arquivos gerados em `data/processed/` são:

| Arquivo | Fase de origem | Dimensões |
| --- | --- | --- |
| `inversores_5min_tratados.csv` | Fase 2 | 90.540 × 27 |
| `estacao_meteorologica_5min_tratada.csv` | Fase 2 | 8.880 × 11 |
| `usina_diario_tratada.csv` | Fase 2 | 31 × 14 |
| `base_integrada_5min.csv` | Fase 3 | 90.540 × 42 |

As bases processadas constituem a entrada das análises seguintes.
Os arquivos CSV exportados utilizam UTF-8 com BOM, separador por vírgula
e ponto decimal.

Para controlar a exibição dos gráficos, configure `EXIBIR_FIGURAS` em
`src/config.py`: `True` abre as janelas e `False` executa sem exibi-las.
As figuras são exportadas em ambos os casos.

As instruções serão atualizadas conforme a implementação
das próximas fases.

## Versionamento

O desenvolvimento utiliza Git e GitHub para controle de versão.

As funcionalidades são desenvolvidas em branches específicas, evitando alterações diretamente na branch principal (`main`).

As alterações são registradas por meio de commits semânticos e integradas à `main` após a conclusão de cada etapa.



*Projeto desenvolvido para fins educacionais como parte da avaliação do Módulo 1 do curso de Machine Learning e Visão Computacional — SCTEC/SENAI 2026.*
