# Relatório Técnico — Produção e Performance de uma Usina Solar Fotovoltaica
  
**Período analisado:** 01/10/2026 a 31/10/2026  
**Usina:** PSID 2093517  
**Status:** Em desenvolvimento

---

## 1. Resumo Executivo

Esta seção apresentará uma síntese dos principais resultados obtidos durante o projeto, com foco nas informações relevantes para a tomada de decisão da diretoria.

**Principais resultados:**

- **Performance da usina:** A preencher.
- **Inversores com problemas:** A preencher.
- **Energia perdida:** A preencher (kWh).
- **Impacto financeiro:** A preencher (R$).
- **Modelo recomendado:** A preencher.

---

## 2. Análise Exploratória (EDA)

Apresentação dos principais resultados encontrados durante a exploração das três bases de dados.

### 2.1 Características dos dados
- Dimensões das tabelas.
- Principais variáveis analisadas.
- Distribuição dos dados e estatísticas descritivas.

### 2.2 Principais descobertas
- Inconsistências identificadas.
- Valores ausentes e possíveis erros.
- Comportamentos relevantes observados nos gráficos.

### 2.3 Visualizações

Espaço destinado aos principais gráficos da análise exploratória.

---

## 3. Tratamento e Limpeza dos Dados

Registro das principais inconsistências identificadas e das decisões tomadas durante a preparação dos dados.

### 3.1 Problemas identificados
- Colunas vazias ou constantes.
- Leituras inválidas.
- Duplicidades.
- Valores ausentes.
- Sensores com leituras travadas.
- Outliers.

### 3.2 Decisões de tratamento

Documentação das técnicas utilizadas e justificativas para cada decisão de limpeza e imputação.

---

## 4. Integração e Feature Engineering

Apresentação do processo de integração das três bases e criação das novas variáveis.

### 4.1 Integração das tabelas

Descrição da estratégia de junção e dos resultados obtidos.

### 4.2 Variáveis calculadas

Documentação das variáveis criadas, incluindo:

- `potencia_instalada_kwp`
- `potencia_ativa_kw`
- `pr_intervalo`
- `baixa_performance`
- `hora_decimal`

### 4.3 Validação dos resultados

Comparação dos valores calculados de energia e Performance Ratio com os indicadores fornecidos pelo SCADA.

---

## 5. Correlação e Análise de Performance

Apresentação dos resultados da análise de correlação entre clima e geração de energia.

### 5.1 Correlação Clima × Geração

Interpretação das principais correlações identificadas e dos diferentes comportamentos observados.

### 5.2 Performance Ratio por inversor

Apresentação do mapa de calor de PR diário por inversor.

### 5.3 Ranking dos inversores

Comparação dos inversores considerando:

- Energia gerada.
- Potência instalada.
- Produtividade (kWh/kWp).
- PR mensal.
- Disponibilidade.

### 5.4 Diagnóstico de problemas

Identificação dos inversores com comportamento anormal, período de início dos problemas e possíveis causas.

Também será documentado pelo menos um evento que tenha afetado a usina como um todo.

---

## 6. Modelagem — Regressão

Apresentação dos modelos utilizados para estimar a geração esperada de um inversor saudável.

### 6.1 Modelos avaliados
- KNeighborsRegressor (KNN).
- DecisionTreeRegressor (Árvore de Decisão).

### 6.2 Comparação de desempenho

Comparação das configurações testadas utilizando:

- MAE.
- RMSE.
- R².

Os resultados serão apresentados para treino e teste, permitindo avaliar a capacidade de generalização dos modelos.

### 6.3 Energia perdida

Apresentação da estimativa de energia não gerada durante os períodos de baixa performance.

| Inversor | Energia perdida (kWh) | Perda financeira (R$) |
|---|---:|---:|
| A preencher | A preencher | A preencher |
| **Total** | **A preencher** | **A preencher** |

---

## 7. Modelagem — Classificação

Apresentação dos modelos desenvolvidos para identificar intervalos de baixa performance.

### 7.1 Modelos avaliados
- KNeighborsClassifier (KNN).
- DecisionTreeClassifier (Árvore de Decisão).

### 7.2 Comparação de desempenho

Avaliação das configurações utilizando:

- Precisão (Precision).
- Revocação (Recall).
- F1-score.

### 7.3 Análise de overfitting

Comparação entre os resultados de treino e teste para identificar o comportamento dos modelos e selecionar as configurações com melhor capacidade de generalização.

---

## 8. Avaliação Financeira e Veredito de Negócio

Análise do impacto financeiro dos erros cometidos pelos classificadores.

### 8.1 Matrizes de Confusão

Apresentação das matrizes de confusão e dos relatórios de classificação dos melhores modelos.

### 8.2 Custo dos erros

Comparação financeira dos Falsos Positivos e Falsos Negativos.

| Modelo | Custo de FP (R$) | Custo de FN (R$) | Custo total (R$) |
|---|---:|---:|---:|
| KNN | A preencher | A preencher | A preencher |
| Árvore de Decisão | A preencher | A preencher | A preencher |

### 8.3 Modelo recomendado

Justificativa da escolha do modelo mais adequado para utilização na usina, considerando o desempenho estatístico, o impacto financeiro e as limitações operacionais.

---

## 9. Considerações Finais

Síntese dos resultados obtidos durante o projeto, destacando:

- Principais problemas encontrados na usina.
- Impacto das falhas na geração de energia.
- Eficiência dos modelos desenvolvidos.
- Benefícios da utilização de Machine Learning no monitoramento da usina.
- Limitações da solução e possíveis melhorias futuras.

---

*Relatório desenvolvido como parte do projeto avaliativo do Módulo 1 — Machine Learning e Visão Computacional, SCTEC/SENAI 2026.*