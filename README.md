# ☀️ Produção e Performance de uma Usina Solar Fotovoltaica

Projeto avaliativo de **Machine Learning e Visão Computacional — SCTEC/SENAI 2026**.

## Sobre o Projeto

Este projeto tem como objetivo analisar a produção e a performance de uma usina solar fotovoltaica durante o mês de outubro de 2026, utilizando dados de telemetria provenientes de um sistema SCADA (*Supervisory Control and Data Acquisition*).

A proposta consiste em desenvolver um pipeline completo de Ciência de Dados, desde a exploração e preparação dos dados até a implementação de modelos de Machine Learning, buscando identificar perdas de geração, diagnosticar problemas nos inversores e detectar automaticamente períodos de baixa performance.

A análise será realizada sobre uma usina composta por 20 inversores string, com potência nominal de 125 kW cada e aproximadamente 3 MWp de módulos fotovoltaicos.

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

> Os arquivos de dados não são versionados neste repositório, conforme orientação do projeto avaliativo. O processamento e os resultados são gerados localmente.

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
│   ├── figures/          # Gráficos gerados pelas análises
│   └── tables/           # Tabelas e resultados exportados
├── src/
│   ├── config.py         # Configurações gerais do projeto
│   └── fase_01_eda.py    # Carga e análise exploratória
├── .gitignore
├── README.md
├── report.md
└── requirements.txt
```

O diretório `data/raw/` deverá ser criado localmente para
armazenar as bases de dados fornecidas pelo curso.
Os dados originais não são versionados no GitHub.

A estrutura será atualizada conforme a implementação
das próximas fases do projeto.

## Etapas do Desenvolvimento

A aplicação será desenvolvida em sete fases, seguindo o roteiro estabelecido no projeto avaliativo.

### Fase 1 — Carga e Análise Exploratória (EDA)
Carregamento das três bases de dados, análise estatística descritiva, identificação inicial de inconsistências e visualização das principais variáveis.

### Fase 2 — Tratamento e Limpeza (Data Prep)
Identificação e tratamento de valores ausentes, duplicidades, leituras inválidas, sensores com valores travados e outliers.

### Fase 3 — Integração e Feature Engineering
Integração das tabelas de telemetria e meteorologia, criação de novas variáveis e cálculo dos indicadores necessários para as etapas seguintes.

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

O projeto utiliza variáveis provenientes das três bases SCADA, mantendo os nomes originais das colunas para facilitar a rastreabilidade dos dados.

O dicionário completo das variáveis utilizadas, incluindo suas descrições, unidades e as novas colunas calculadas durante o Feature Engineering, será atualizado conforme o desenvolvimento das fases.

Entre as principais variáveis derivadas estão:

| Variável | Descrição |
|---|---|
| `potencia_instalada_kwp` | Potência instalada estimada de cada inversor. |
| `potencia_ativa_kw` | Potência ativa convertida de W para kW. |
| `pr_intervalo` | Performance Ratio calculado para cada intervalo. |
| `baixa_performance` | Indicador binário de baixa performance (0 ou 1). |
| `hora_decimal` | Horário da leitura convertido para formato decimal. |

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

Os resultados são exportados automaticamente para os
diretórios `outputs/figures/` e `outputs/tables/`.

Para executar a análise sem abrir as janelas dos gráficos,
altere `EXIBIR_FIGURAS` para `False` no arquivo `src/config.py`.

As instruções serão atualizadas conforme a implementação
das próximas fases.

## Versionamento

O desenvolvimento utiliza Git e GitHub para controle de versão.

As funcionalidades são desenvolvidas em branches específicas, evitando alterações diretamente na branch principal (`main`).

As alterações são registradas por meio de commits semânticos e integradas à `main` após a conclusão de cada etapa.



*Projeto desenvolvido para fins educacionais como parte da avaliação do Módulo 1 do curso de Machine Learning e Visão Computacional — SCTEC/SENAI 2026.*
