import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from time import perf_counter

from config import (
    RAW_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    DATA_INICIO,
    DATA_FIM,
    QUANTIDADE_INVERSORES,
    POTENCIA_NOMINAL_INVERSOR_KW,
    POTENCIA_NOMINAL_USINA_KW,
    INTERVALO_MINUTOS,
    REGISTROS_DIARIOS_ESPERADOS,
    CODIGO_ERRO,
    TEMPERATURA_INVALIDA,
    LIMIAR_IRRADIANCIA_WM2,
    CSV_ENCODING,
    FIGURE_DPI,
    EXIBIR_FIGURAS,
)

# ==================================================
# FASE 1 - CARGA E ANÁLISE EXPLORATÓRIA (EDA)
# ==================================================
#
# Objetivo:
# Explorar as três bases de dados da usina solar,
# identificando suas características, inconsistências
# e possíveis problemas que orientarão a preparação.

# Registro do início da execução da análise exploratória.
inicio_execucao = perf_counter()

# 1.1 - Configuração dos caminhos
# Os caminhos são importados do arquivo config.py.
# As pastas de saída são criadas caso ainda não existam.

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# 1.2 - Carregamento dos arquivos CSV
# A inspeção inicial dos arquivos CSV identificou:
#
# - Separador de campos: vírgula.
# - Separador decimal: ponto.
# - Campos ausentes representados por espaços.
# - Registros organizados em ordem cronológica decrescente.
# - Linha textual adicional no final do arquivo da estação
#   meteorológica: "8969 row(s) affected".
#
# O carregamento utiliza skipinitialspace e na_values
# para reconhecer corretamente os valores ausentes.
#
# Na estação meteorológica, skipfooter=1 e engine="python"
# permitem desconsiderar a última linha, que não contém
# dados de medição.
#
# A conversão definitiva das datas e a ordenação
# cronológica serão realizadas na Fase 2.

df_inversores = pd.read_csv(
    RAW_DIR / "inversores_5min_out2026.csv",
    sep=",", # Informa que os campos são separados por vírgulas.
    decimal=".", # Define o ponto como separador decimal.
    skipinitialspace=True, # Desconsidera espaços após os separadores.
    na_values=["", " "] # Reconhece campos vazios como valores ausentes.
)

df_estacao = pd.read_csv(
    RAW_DIR / "estacao_meteorologica_5min_out2026.csv",
    sep=",",
    decimal=".",
    skipinitialspace=True,
    na_values=["", " "],
    skipfooter=1, # Desconsiderando a última linha do CSV. ("8969 row(s) affected")
    engine="python" # Permite utilizar skipfooter.
)

df_usina = pd.read_csv(
    RAW_DIR / "usina_diario_out2026.csv",
    sep=",",
    decimal=".",
    skipinitialspace=True,
    na_values=["", " "]
)

# 1.3 - Verificação do carregamento

tabelas = {
    "Inversores": df_inversores,
    "Estação Meteorológica": df_estacao,
    "Resumo Diário da Usina": df_usina
}

# Consolidação das dimensões das três bases.

dimensoes = pd.DataFrame([
    {
        "Base": nome,
        "Linhas": df.shape[0],
        "Colunas": df.shape[1]
    }
    for nome, df in tabelas.items()
])

# Exportação das dimensões para documentação.

dimensoes.to_csv(
    TABLES_DIR / "eda_dimensoes_bases.csv",
    encoding=CSV_ENCODING,
    index=False
)

for nome, df in tabelas.items():
    print(f"\n{'=' * 50}")
    print(nome)
    print("=" * 50)

    print(f"Dimensões: {df.shape}")
    print("\nPrimeiras linhas:")
    print(df.head(3))

# ==================================================
# 1.4 - ANÁLISE DESCRITIVA
# ==================================================

resultados_descritivos = []

for nome, df in tabelas.items():

    print(f"\n{'=' * 60}")
    print(f"ANÁLISE DESCRITIVA: {nome}")
    print("=" * 60)

    # Tipos de dados
    print("\n--- TIPOS DE DADOS ---")
    print(df.dtypes)

    # Quantidade e percentual de valores nulos
    print("\n--- VALORES NULOS ---")

    nulos = pd.DataFrame({
        "Quantidade": df.isnull().sum(),
        "Percentual (%)": (df.isnull().mean() * 100).round(2)
    })

    print(nulos)

    # Consolidação das características de cada coluna.
    resumo = pd.DataFrame({
        "Base": nome,
        "Coluna": df.columns,
        "Tipo": df.dtypes.astype(str).values,
        "Quantidade de nulos": df.isnull().sum().values,
        "Percentual de nulos (%)": (
            df.isnull().mean() * 100
        ).round(2).values
    })

    resultados_descritivos.append(resumo)

# União dos resultados das três bases.

df_descritivo = pd.concat(
    resultados_descritivos,
    ignore_index=True
)

# Exportação da análise descritiva.

df_descritivo.to_csv(
    TABLES_DIR / "eda_analise_descritiva.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.5 - SUMÁRIO ESTATÍSTICO
# ==================================================

resultados_estatisticos = []

for nome, df in tabelas.items():

    print(f"\n{'=' * 60}")
    print(f"SUMÁRIO ESTATÍSTICO: {nome}")
    print("=" * 60)

    estatisticas = df.describe()

    print(estatisticas.T.round(4).to_string())

    # Transposição para representar cada variável em uma linha.
    resumo = estatisticas.T.reset_index()

    resumo = resumo.rename(columns={"index": "Coluna"})

    # Identificação da base de origem.
    resumo.insert(0, "Base", nome)

    resultados_estatisticos.append(resumo)

# Consolidação das estatísticas das três bases.

df_estatisticas = pd.concat(
    resultados_estatisticos,
    ignore_index=True
)

# Exportação das estatísticas dos dados brutos.

df_estatisticas.to_csv(
    TABLES_DIR / "eda_sumario_estatistico_bruto.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.5.1 - INVESTIGAÇÃO DE CÓDIGOS DE ERRO
# ==================================================

# Verificação do código de erro conhecido em todas
# as colunas numéricas das três bases de dados.
# Nenhum registro será alterado nesta etapa.

resultados_erros = []

for nome, df in tabelas.items():

    print(f"\n--- CÓDIGOS DE ERRO: {nome} ---")

    # Seleção exclusiva das colunas numéricas.
    numericas = df.select_dtypes(include="number")

    # Contagem das ocorrências por coluna.
    ocorrencias = (numericas == CODIGO_ERRO).sum()

    # Seleção das colunas que apresentam o código.
    ocorrencias = ocorrencias[ocorrencias > 0]

    if ocorrencias.empty:
        print("Nenhuma ocorrência encontrada.")

    else:
        print(ocorrencias)

    # Armazenamento dos resultados.
    for coluna, quantidade in ocorrencias.items():

        resultados_erros.append({
            "Base": nome,
            "Coluna": coluna,
            "Codigo de erro": CODIGO_ERRO,
            "Quantidade": quantidade,
            "Percentual (%)": round(
                quantidade / len(df) * 100, 4
            )
        })

# Consolidação dos resultados.

df_codigos_erro = pd.DataFrame(
    resultados_erros,
    columns=[
        "Base",
        "Coluna",
        "Codigo de erro",
        "Quantidade",
        "Percentual (%)"
    ]
)

print("\n--- RESUMO DOS CÓDIGOS DE ERRO ---")
print(df_codigos_erro.to_string(index=False))

# Exportação dos resultados.

df_codigos_erro.to_csv(
    TABLES_DIR / "eda_codigos_erro.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.5.2 - INVESTIGAÇÃO DE TEMPERATURAS ANÔMALAS
# ==================================================

# O valor 3276.7 pode representar um código sentinela
# de 16 bits (32767) convertido para uma escala decimal.
# Essa hipótese ainda precisa ser investigada.

variaveis_temperatura = [
    ("Inversores", df_inversores, "INTERNALAIRTEMPERATURE"),
    ("Estação Meteorológica", df_estacao, "AMBIENTTEMPERATURE"),
    ("Estação Meteorológica", df_estacao, "TEMPPVMODULE")
]

resultados_temperatura = []

for nome, df, coluna in variaveis_temperatura:

    print(f"\n--- INVESTIGAÇÃO DE TEMPERATURA: {nome} ---")
    print("Variável:", coluna)

    # Identificação das ocorrências do valor suspeito.
    registros = df[df[coluna] == TEMPERATURA_INVALIDA]

    print("Ocorrências:", len(registros))

    print("\nEstatísticas originais:")
    print(df[coluna].describe())

    # Exibição dos registros suspeitos.
    print("\nRegistros suspeitos:")
    print(
        registros[
            ["PSKEY", "DEVICETIME", coluna]
        ].to_string(index=False)
    )

    # Estatísticas sem o valor suspeito.
    # A base original permanece inalterada.
    temperatura_valida = df[coluna].mask(
        df[coluna] == TEMPERATURA_INVALIDA
    )

    print("\nEstatísticas sem o valor suspeito:")
    print(temperatura_valida.describe())

    # Armazenamento dos resultados para comparação.
    resultados_temperatura.append({
        "Base": nome,
        "Coluna": coluna,
        "Ocorrencias": len(registros),
        "Media original": df[coluna].mean(),
        "Media sem valor suspeito": temperatura_valida.mean(),
        "Desvio padrao original": df[coluna].std(),
        "Desvio padrao sem valor suspeito": temperatura_valida.std(),
        "Maximo original": df[coluna].max(),
        "Maximo sem valor suspeito": temperatura_valida.max()
    })

df_temperaturas = pd.DataFrame(resultados_temperatura)

print("\n--- RESUMO DA INVESTIGAÇÃO DE TEMPERATURAS ---")
print(df_temperaturas.round(4).to_string(index=False))

df_temperaturas.to_csv(
    TABLES_DIR / "eda_temperaturas_anomalas.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.5.3 - IDENTIFICAÇÃO DE COLUNAS VAZIAS E CONSTANTES
# ==================================================

# Identificação de colunas sem informações ou sem
# variabilidade para fundamentar as decisões da Fase 2.
# Nenhuma coluna será removida nesta etapa.

resultados_colunas = []

for nome, df in tabelas.items():

    print(f"\n--- COLUNAS VAZIAS E CONSTANTES: {nome} ---")

    # Quantidade de valores distintos por coluna,
    # desconsiderando os valores ausentes.
    valores_unicos = df.nunique(dropna=True)

    # Colunas completamente vazias.
    colunas_vazias = valores_unicos[
        valores_unicos == 0
    ].index.tolist()

    # Colunas com apenas um valor distinto não nulo.
    colunas_constantes = valores_unicos[
        valores_unicos == 1
    ].index.tolist()

    print("\nColunas completamente vazias:")
    print(colunas_vazias)

    print("Quantidade:", len(colunas_vazias))

    print("\nColunas constantes:")
    print("Quantidade:", len(colunas_constantes))

    # Registro das colunas completamente vazias.
    for coluna in colunas_vazias:

        resultados_colunas.append({
            "Base": nome,
            "Coluna": coluna,
            "Classificacao": "Completamente vazia",
            "Valores unicos": 0,
            "Valor constante": None,
            "Quantidade de nulos": df[coluna].isna().sum(),
            "Percentual de nulos (%)": 100.0
        })

    # Investigação dos valores das colunas constantes.
    for coluna in colunas_constantes:

        valor_constante = df[coluna].dropna().iloc[0]

        quantidade_nulos = df[coluna].isna().sum()

        percentual_nulos = (
            df[coluna].isna().mean() * 100
        )

        if quantidade_nulos > 0:
            classificacao = "Constante com nulos"
        else:
            classificacao = "Constante sem nulos"

        print(
            f"{coluna}: {valor_constante} "
            f"| Nulos: {quantidade_nulos}"
        )

        resultados_colunas.append({
            "Base": nome,
            "Coluna": coluna,
            "Classificacao": classificacao,
            "Valores unicos": 1,
            "Valor constante": valor_constante,
            "Quantidade de nulos": quantidade_nulos,
            "Percentual de nulos (%)": round(
                percentual_nulos, 2
            )
        })

# Consolidação dos resultados das três bases.

df_colunas_sem_variabilidade = pd.DataFrame(
    resultados_colunas
)

print("\n--- RESUMO DAS COLUNAS VAZIAS E CONSTANTES ---")

print(
    df_colunas_sem_variabilidade.to_string(index=False)
)

# Exportação dos resultados para documentação.

df_colunas_sem_variabilidade.to_csv(
    TABLES_DIR / "eda_colunas_vazias_constantes.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.5.4 - SUMÁRIO ESTATÍSTICO COMPLEMENTAR
# ==================================================

# Neutralização temporária dos valores inválidos
# identificados durante a análise exploratória.
# As bases originais permanecem inalteradas.

tabelas_complementares = {
    nome: df.copy()
    for nome, df in tabelas.items()
}

# Neutralização do código de erro de potência.

tabelas_complementares["Inversores"][
    "TOTALACTIVEPOWER"
] = tabelas_complementares["Inversores"][
    "TOTALACTIVEPOWER"
].replace(CODIGO_ERRO, np.nan)

# Neutralização da temperatura interna inválida.

tabelas_complementares["Inversores"][
    "INTERNALAIRTEMPERATURE"
] = tabelas_complementares["Inversores"][
    "INTERNALAIRTEMPERATURE"
].replace(TEMPERATURA_INVALIDA, np.nan)

# Neutralização da temperatura ambiente inválida.

tabelas_complementares["Estação Meteorológica"][
    "AMBIENTTEMPERATURE"
] = tabelas_complementares["Estação Meteorológica"][
    "AMBIENTTEMPERATURE"
].replace(TEMPERATURA_INVALIDA, np.nan)

# Geração das estatísticas complementares.

resultados_complementares = []

for nome, df in tabelas_complementares.items():

    print(f"\n--- ESTATÍSTICAS COMPLEMENTARES: {nome} ---")

    estatisticas = df.describe()

    print(estatisticas.T.round(4).to_string())

    resumo = estatisticas.T.reset_index()

    resumo = resumo.rename(columns={"index": "Coluna"})

    resumo.insert(0, "Base", nome)

    resultados_complementares.append(resumo)

df_estatisticas_complementares = pd.concat(
    resultados_complementares,
    ignore_index=True
)

df_estatisticas_complementares.to_csv(
    TABLES_DIR / "eda_sumario_estatistico_complementar.csv",
    encoding=CSV_ENCODING,
    index=False
)
# ==================================================
# 1.5.5 - DIAGNÓSTICO MENSAL DE DUPLICIDADES
# ==================================================

# Identificação de duplicatas exatas e registros
# conflitantes com a mesma chave de identificação.
# Nenhum registro será removido das bases originais.

chaves_identificacao = {
    "Inversores": ["PSKEY", "DEVICETIME"],
    "Estação Meteorológica": ["PSKEY", "DEVICETIME"],
    "Resumo Diário da Usina": ["PSKEY", "DATA"]
}

resultados_duplicidades = []

for nome, df in tabelas.items():

    print(f"\n--- DIAGNÓSTICO MENSAL: {nome} ---")

    chaves = chaves_identificacao[nome]

    # Quantidade de duplicatas completamente idênticas.
    duplicatas_exatas = df.duplicated().sum()

    # Identificação de chaves repetidas.
    repeticoes = df.groupby(
        chaves, dropna=False
    ).size()

    repeticoes = repeticoes[repeticoes > 1]

    # Quantidade de registros excedentes por chave.
    registros_excedentes = (
        repeticoes - 1
    ).sum()

    # Cópia temporária sem duplicatas exatas.
    df_sem_duplicatas = df.drop_duplicates()

    # Identificação de registros que continuam
    # repetidos mesmo após remover linhas idênticas.
    registros_conflitantes = df_sem_duplicatas[
        df_sem_duplicatas.duplicated(
            subset=chaves,
            keep=False
        )
    ]

    # Quantidade de chaves distintas com conflitos.
    chaves_conflitantes = len(
        registros_conflitantes[chaves].drop_duplicates()
    )

    print("Chave de identificação:", chaves)

    print("Total de registros:", len(df))

    print("Duplicatas exatas:", duplicatas_exatas)

    print("Chaves repetidas:", len(repeticoes))

    print("Registros excedentes:", registros_excedentes)

    print("Chaves conflitantes:", chaves_conflitantes)

    print(
        "Registros envolvidos em conflitos:",
        len(registros_conflitantes)
    )

    print(
        "Registros após remover duplicatas exatas:",
        len(df_sem_duplicatas)
    )

    # Exibição de exemplos de registros conflitantes.
    if not registros_conflitantes.empty:

        print("\nExemplos de registros conflitantes:")

        print(
            registros_conflitantes.head(10).T.to_string()
        )

    # Armazenamento dos resultados.
    resultados_duplicidades.append({
        "Base": nome,
        "Total de registros": len(df),
        "Duplicatas exatas": duplicatas_exatas,
        "Chaves repetidas": len(repeticoes),
        "Registros excedentes": registros_excedentes,
        "Chaves conflitantes": chaves_conflitantes,
        "Registros envolvidos em conflitos": len(
            registros_conflitantes
        ),
        "Registros sem duplicatas exatas": len(
            df_sem_duplicatas
        ),
        "Percentual de duplicatas exatas (%)": round(
            duplicatas_exatas / len(df) * 100, 4
        )
    })

# Consolidação dos resultados.

df_duplicidades = pd.DataFrame(
    resultados_duplicidades
)

print("\n--- RESUMO MENSAL DE DUPLICIDADES ---")

print(
    df_duplicidades.set_index("Base").T.to_string()
)

# Exportação dos resultados.

df_duplicidades.to_csv(
    TABLES_DIR / "eda_diagnostico_duplicidades.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.6 - ANÁLISE VISUAL
# ==================================================

# --------------------------------------------------
# 1.6.1 - Gráfico 1: Distribuição da irradiância
# --------------------------------------------------

# Excluído os valores ausentes somente desta visualização.
# A tabela original permanece inalterada.

irradiancia_plano = (
    df_estacao["SLOPETRANSIENTIRRADIATION"].dropna()
)

# Agrupamento das leituras em faixas de irradiância.

faixas = pd.cut(
    irradiancia_plano,
    bins=[-float("inf"), 200, 400, 600, 800,
          1000, 1200, 1600, float("inf")],
    labels=[
    "< 200",
    "200 a < 400",
    "400 a < 600",
    "600 a < 800",
    "800 a < 1000",
    "1000 a < 1200",
    "1200 a < 1600",
    ">= 1600"
],
    right=False
)

distribuicao = pd.DataFrame({
    "Quantidade": faixas.value_counts(sort=False),
    "Percentual (%)": (
        faixas.value_counts(sort=False, normalize=True) * 100
    ).round(2)
})

# Verificação numérica do gráfico.

print("\n--- VERIFICAÇÃO DO GRÁFICO 1 ---")

# A distribuição inclui duplicidades e valores extremos
# presentes nos dados brutos, exceto as leituras ausentes.
# A validade física será investigada na Fase 2.
print("Leituras não nulas:", irradiancia_plano.count())

print(
    "Leituras ausentes:",
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna().sum()
)

print("\nResumo estatístico:")
print(irradiancia_plano.describe())

print("\nAssimetria:")
print(irradiancia_plano.skew())

print("\nDistribuição por faixas:")
print(distribuicao)

# Exportação dos resultados para documentação.

distribuicao.to_csv(
    TABLES_DIR / "01_distribuicao_irradiancia.csv",
    encoding=CSV_ENCODING,
    index_label="Faixa de irradiancia (W/m²)"
)

# Consolidação das estatísticas descritivas e da assimetria.

estatisticas_irradiancia = irradiancia_plano.describe()

estatisticas_irradiancia.loc["skew"] = (
    irradiancia_plano.skew()
)

estatisticas_irradiancia.to_csv(
    TABLES_DIR / "01_estatisticas_irradiancia.csv",
    encoding=CSV_ENCODING,
    header=["Valor"],
    index_label="Estatistica"
)

# Construção do histograma.

plt.figure(figsize=(10, 6))

sns.histplot(
    x=irradiancia_plano,
    bins=30,
    color="tab:blue"
)

plt.title("Distribuição da Irradiância no Plano dos Módulos")
plt.xlabel("Irradiância (W/m²)")
plt.ylabel("Frequência")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_histograma_irradiancia_plano.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

if EXIBIR_FIGURAS:
    plt.show()
plt.close()

# --------------------------------------------------
# 1.6.1.1 - Histograma complementar de irradiância
# --------------------------------------------------

# Seleção das medições com maior incidência solar.
# O limite é exploratório e não representa uma
# definição oficial de período diurno.
# A base original permanece inalterada.

irradiancia_filtrada = irradiancia_plano[
    irradiancia_plano >= LIMIAR_IRRADIANCIA_WM2
]

# Verificação numérica do gráfico complementar.

print("\n--- HISTOGRAMA COMPLEMENTAR DE IRRADIÂNCIA ---")

print(
    "Limite mínimo de irradiância:",
    LIMIAR_IRRADIANCIA_WM2,
    "W/m²"
)

print("Total de leituras disponíveis:", len(irradiancia_plano))

print("Leituras selecionadas:", len(irradiancia_filtrada))

print(
    "Leituras abaixo do limite:",
    len(irradiancia_plano) - len(irradiancia_filtrada)
)

print(
    "Percentual de leituras selecionadas:",
    round(
        len(irradiancia_filtrada) /
        len(irradiancia_plano) * 100, 2
    ),
    "%"
)

print("\nResumo estatístico:")
print(irradiancia_filtrada.describe())

print("\nAssimetria:")
print(irradiancia_filtrada.skew())

# Consolidação das estatísticas da irradiância filtrada.

estatisticas_irradiancia_filtrada = (
    irradiancia_filtrada.describe()
)

estatisticas_irradiancia_filtrada.loc["skew"] = (
    irradiancia_filtrada.skew()
)

# Exportação das estatísticas complementares.

estatisticas_irradiancia_filtrada.to_csv(
    TABLES_DIR / "01_estatisticas_irradiancia_filtrada.csv",
    encoding=CSV_ENCODING,
    header=["Valor"],
    index_label="Estatistica"
)

# Construção do histograma complementar.

plt.figure(figsize=(10, 6))

sns.histplot(
    x=irradiancia_filtrada,
    bins=30,
    color="tab:blue"
)

plt.title(
    "Distribuição da Irradiância no Plano dos Módulos\n"
    f"Irradiância ≥ {LIMIAR_IRRADIANCIA_WM2} W/m²"
)

plt.xlabel("Irradiância (W/m²)")
plt.ylabel("Frequência")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_histograma_irradiancia_filtrada.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

if EXIBIR_FIGURAS:
    plt.show()
plt.close()

# --------------------------------------------------
# 1.6.2 - Preparação e diagnóstico dos dados
# --------------------------------------------------

# Cópias criadas para as análises temporais.
# A conversão definitiva das datas será realizada na Fase 2.

estacao_visual = df_estacao.copy()
inversores_visual = df_inversores.copy()

estacao_visual["DEVICETIME"] = pd.to_datetime(
    estacao_visual["DEVICETIME"],
    format="%Y-%m-%d %H:%M:%S"
)

inversores_visual["DEVICETIME"] = pd.to_datetime(
    inversores_visual["DEVICETIME"],
    format="%Y-%m-%d %H:%M:%S"
)

estacao_visual["DATA_ANALISE"] = (
    estacao_visual["DEVICETIME"].dt.date
)

# Verificação da cobertura temporal da estação meteorológica.
# O esperado são 288 horários por dia, em intervalos de 5 minutos.

datas = pd.date_range(
    start=DATA_INICIO,
    end=DATA_FIM,
    freq="D"
)

resultados_completude = []

for data in datas:

    dia = data.date()

    registros_dia = estacao_visual[
        estacao_visual["DATA_ANALISE"] == dia
    ]

    # Horários esperados para as 24 horas do dia.
    horarios_esperados = pd.date_range(
        start=data,
        periods=REGISTROS_DIARIOS_ESPERADOS,
        freq=f"{INTERVALO_MINUTOS}min"
    )

    # Horários realmente encontrados no arquivo.
    horarios_observados = pd.DatetimeIndex(
        registros_dia["DEVICETIME"].dropna().unique()
    )

    # Identificação de horários ausentes e inesperados.
    horarios_faltantes = horarios_esperados.difference(
        horarios_observados
    )

    horarios_fora_grade = horarios_observados.difference(
        horarios_esperados
    )

    resultados_completude.append({
        "data": dia,
        "linhas_recebidas": len(registros_dia),
        "horarios_unicos": len(horarios_observados),
        "horarios_esperados": len(horarios_esperados),
        "horarios_faltantes": len(horarios_faltantes),
        "registros_excedentes": (
            len(registros_dia) - len(horarios_observados)
        ),
        "horarios_fora_grade": len(horarios_fora_grade),
        "duplicatas_exatas": registros_dia.duplicated().sum()
    })

df_completude = pd.DataFrame(resultados_completude)

# Verificação dos resultados.
print("\n--- VERIFICAÇÃO DA COMPLETUDE DA ESTAÇÃO ---")

print(df_completude.to_string(index=False))

print("\n--- RESUMO DA COBERTURA TEMPORAL ---")

print(
    "Dias sem horários ausentes:",
    (df_completude["horarios_faltantes"] == 0).sum()
)

print(
    "Total de horários ausentes:",
    df_completude["horarios_faltantes"].sum()
)

print(
    "Total de registros excedentes:",
    df_completude["registros_excedentes"].sum()
)

# Salvamento dos resultados para documentação.
df_completude.to_csv(
    TABLES_DIR / "01_completude_estacao_eda.csv",
    encoding=CSV_ENCODING,
    index=False
)

# Seleção dos dias com cobertura temporal completa.
# Consideramos completos apenas os dias com os 288 horários
# esperados e sem registros fora da grade de 5 minutos.

dias_completos = df_completude.loc[
    (df_completude["horarios_faltantes"] == 0) &
    (df_completude["horarios_fora_grade"] == 0),
    "data"
]

# Selecionamos apenas os dias completos para comparar
# a irradiação diária sem a influência de falhas de coleta.

resumo_dias = (
    estacao_visual[
        estacao_visual["DATA_ANALISE"].isin(dias_completos)
    ]
    .groupby("DATA_ANALISE")
    .agg(
        irradiacao_diaria=("SLOPEDAILYIRRADIATION", "max"),
        horarios_unicos=("DEVICETIME", "nunique")
    )
    .sort_values("irradiacao_diaria", ascending=False)
)

dia_alta = resumo_dias.index[0]
dia_baixa = resumo_dias.index[-1]

# Exportação da irradiação acumulada dos dias completos.
# Permite verificar os critérios e os resultados da
# seleção dos dias utilizados nos gráficos 2 e 3.

resumo_dias.to_csv(
    TABLES_DIR / "01_irradiacao_dias_completos.csv",
    encoding=CSV_ENCODING,
    index_label="DATA_ANALISE"
)

dias_selecionados = [dia_alta, dia_baixa]

print("\n--- CINCO DIAS COMPLETOS COM MAIOR IRRADIAÇÃO ---")
print(resumo_dias.head(5))

print("\n--- CINCO DIAS COMPLETOS COM MENOR IRRADIAÇÃO ---")
print(resumo_dias.tail(5))

print("\nDia selecionado de maior irradiação:", dia_alta)
print("Dia selecionado de menor irradiação:", dia_baixa)

# Diagnóstico de duplicidades nos dias selecionados.
# Não foram removidos os dados das tabelas originais nesta etapa.

for dia in dias_selecionados:

    estacao_dia = estacao_visual[
        estacao_visual["DATA_ANALISE"] == dia
    ]

    inversores_dia = inversores_visual[
        inversores_visual["DEVICETIME"].dt.date == dia
    ]

    repeticoes_estacao = (
        estacao_dia.groupby("DEVICETIME").size()
    )

    repeticoes_estacao = repeticoes_estacao[
        repeticoes_estacao > 1
    ]

    repeticoes_inversores = (
        inversores_dia.groupby(["PSKEY", "DEVICETIME"]).size()
    )

    repeticoes_inversores = repeticoes_inversores[
        repeticoes_inversores > 1
    ]

    print(f"\n--- DIAGNÓSTICO DE DUPLICIDADES: {dia} ---")

    print(
        "Horários repetidos na estação:",
        len(repeticoes_estacao)
    )

    print(
        "Registros excedentes na estação:",
        (repeticoes_estacao - 1).sum()
    )

    print(
        "Linhas idênticas na estação:",
        estacao_dia.duplicated().sum()
    )

    print(
        "Combinações PSKEY + horário repetidas:",
        len(repeticoes_inversores)
    )

    print(
        "Registros excedentes nos inversores:",
        (repeticoes_inversores - 1).sum()
    )

    print(
        "Linhas idênticas nos inversores:",
        inversores_dia.duplicated().sum()
    )

# Investigação do código de erro na potência ativa.
# O valor 2147483647 não representa uma medição física válida.


leituras_erro = df_inversores[
    df_inversores["TOTALACTIVEPOWER"] == CODIGO_ERRO
]

print("\n--- DIAGNÓSTICO DO CÓDIGO DE ERRO ---")
print("Total de ocorrências:", len(leituras_erro))

print(
    leituras_erro[
        ["PSKEY", "TOTALACTIVEPOWER", "DEVICETIME"]
    ].to_string(index=False)
)

# --------------------------------------------------
# Função auxiliar: preparação dos dados de
# irradiância e potência ativa por dia
# --------------------------------------------------

def preparar_dados_irradiancia_potencia(
    dia,
    estacao,
    inversores
):

    print(f"\n--- PREPARAÇÃO DOS DADOS: {dia} ---")

    # Seleção dos registros do dia analisado.
    # As bases originais permanecem inalteradas.

    estacao_dia = estacao[
        estacao["DATA_ANALISE"] == dia
    ].copy()

    inversores_dia = inversores[
        inversores["DEVICETIME"].dt.date == dia
    ].copy()

    # Verificação da existência de registros.

    if estacao_dia.empty or inversores_dia.empty:
        raise ValueError(
            f"Dados insuficientes para o dia {dia}."
        )

    # Identificação de duplicatas exatas.

    duplicatas_estacao = estacao_dia.duplicated().sum()

    duplicatas_inversores = inversores_dia.duplicated().sum()

    # Remoção temporária das duplicatas exatas.

    estacao_dia = estacao_dia.drop_duplicates().copy()

    inversores_dia = inversores_dia.drop_duplicates().copy()

    print("\nDuplicatas exatas removidas:")
    print("Estação meteorológica:", duplicatas_estacao)
    print("Inversores:", duplicatas_inversores)

    # Verificação de registros conflitantes.
    # Após remover linhas idênticas, nenhuma chave
    # de identificação deve continuar repetida.

    conflitos_estacao = estacao_dia.duplicated(
        subset=["DEVICETIME"],
        keep=False
    )

    conflitos_inversores = inversores_dia.duplicated(
        subset=["PSKEY", "DEVICETIME"],
        keep=False
    )

    if conflitos_estacao.any() or conflitos_inversores.any():
        raise ValueError(
            f"Registros conflitantes encontrados em {dia}. "
            "Investigue os dados antes da integração."
        )

    print("Registros conflitantes: nenhum")

    # Seleção das variáveis meteorológicas necessárias.
    # Realizada somente após verificar as duplicidades.

    estacao_dia = estacao_dia[
        ["DEVICETIME", "SLOPETRANSIENTIRRADIATION"]
    ].copy()

    # Identificação e neutralização temporária
    # do código de erro na potência ativa.

    erros_no_dia = (
        inversores_dia["TOTALACTIVEPOWER"] == CODIGO_ERRO
    ).sum()

    inversores_dia["TOTALACTIVEPOWER"] = (
        inversores_dia["TOTALACTIVEPOWER"]
        .replace(CODIGO_ERRO, np.nan)
    )

    print("\nCódigos de erro neutralizados:", erros_no_dia)

    # Agregação da potência ativa por horário.
    # min_count=1 preserva NaN quando todas as
    # medições de potência estão ausentes.
    #   
    # Quando apenas parte dos inversores possui medições
    # disponíveis, a soma representa uma potência parcial
    # e pode subestimar a potência total real da usina.
    #
    # Nenhuma imputação será realizada nesta fase.
    # A disponibilidade das medições é registrada
    # para orientar o tratamento na Fase 2.

    potencia_por_horario = (
        inversores_dia.groupby("DEVICETIME")
        .agg(
            potencia_total_w=(
                "TOTALACTIVEPOWER",
                lambda valores: valores.sum(min_count=1)
            ),
            quantidade_inversores=("PSKEY", "nunique"),
            potencias_validas=("TOTALACTIVEPOWER", "count")
        )
        .reset_index()
    )

    # Conversão da potência de W para kW.

    potencia_por_horario["potencia_total_kw"] = (
        potencia_por_horario["potencia_total_w"] / 1000
    )

    # Auditoria da integração temporal.

    df_auditoria = pd.merge(
        estacao_dia,
        potencia_por_horario,
        on="DEVICETIME",
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    contagem_integracao = (
        df_auditoria["_merge"].value_counts()
    )

    print("\n--- AUDITORIA DA INTEGRAÇÃO ---")

    print(
        "Horários presentes nas duas tabelas:",
        contagem_integracao.get("both", 0)
    )

    print(
        "Horários somente na estação:",
        contagem_integracao.get("left_only", 0)
    )

    print(
        "Horários somente nos inversores:",
        contagem_integracao.get("right_only", 0)
    )

    # Seleção dos horários presentes nas duas bases.

    df_integrado = (
        df_auditoria[
            df_auditoria["_merge"] == "both"
        ]
        .drop(columns="_merge")
        .sort_values("DEVICETIME")
        .reset_index(drop=True)
    )

    if df_integrado.empty:
        raise ValueError(
            f"Nenhum horário integrado para o dia {dia}."
        )
    # Restauração do tipo inteiro nas colunas de contagem.
    # O merge outer pode convertê-las temporariamente para float.

    colunas_contagem = [
        "quantidade_inversores",
        "potencias_validas"
    ]

    df_integrado[colunas_contagem] = (
        df_integrado[colunas_contagem].astype(int)
    )
    # Retorno dos dados preparados e da auditoria.

    return df_integrado, inversores_dia, df_auditoria


# --------------------------------------------------
# Função auxiliar: visualização da irradiância
# e da potência ativa total da usina
# --------------------------------------------------

def plotar_irradiancia_potencia(
    dados,
    dia,
    numero_grafico
):

    # Construção da figura e do primeiro eixo.

    fig, ax1 = plt.subplots(figsize=(13, 6))

    # Irradiância no plano dos módulos.

    linha_irradiancia, = ax1.plot(
        dados["DEVICETIME"],
        dados["SLOPETRANSIENTIRRADIATION"],
        label="Irradiância (W/m²)",
        color="tab:blue",
        linewidth=2
    )

    ax1.set_xlabel("Horário")
    ax1.set_ylabel("Irradiância (W/m²)")

    ax1.set_title(
        f"Irradiância e Potência Ativa - "
        f"{dia.strftime('%d/%m/%Y')}"
    )

    ax1.grid(alpha=0.3)

    # Criação do segundo eixo vertical.

    ax2 = ax1.twinx()

    linha_potencia, = ax2.plot(
        dados["DEVICETIME"],
        dados["potencia_total_kw"],
        label="Potência ativa total (kW)",
        color="tab:orange",
        linewidth=2
    )

    ax2.set_ylabel("Potência ativa (kW)")

    # Legenda conjunta dos dois eixos.

    ax1.legend(
        handles=[
            linha_irradiancia,
            linha_potencia
        ],
        loc="upper left"
    )

    # Formatação do eixo horizontal.

    ax1.xaxis.set_major_locator(
        mdates.HourLocator(interval=2)
    )

    ax1.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax1.tick_params(axis="x", rotation=0)

    # Padronização das escalas dos eixos verticais.

    ax1.set_ylim(0, 3000)

    ax2.set_ylim(
        0,
        POTENCIA_NOMINAL_USINA_KW
    )

    # Padronização dos intervalos das marcações.

    ax1.set_yticks(
        range(0, 3001, 500)
    )

    ax2.set_yticks(
        range(
            0,
            POTENCIA_NOMINAL_USINA_KW + 1,
            500
        )
    )

    fig.tight_layout()

    # Nome dinâmico do arquivo.

    nome_arquivo = (
        f"{numero_grafico:02d}_irradiancia_potencia_"
        f"{dia.strftime('%d-%m-%Y')}.png"
    )

    # Exportação da figura.

    fig.savefig(
        FIGURES_DIR / nome_arquivo,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    if EXIBIR_FIGURAS:
        plt.show()
    plt.close()


# --------------------------------------------------
# Função auxiliar: diagnóstico dos dados integrados
# de irradiância e potência ativa
# --------------------------------------------------

def diagnosticar_irradiancia_potencia(
    dados,
    inversores_dia,
    auditoria,
    dia,
    numero_grafico
):

    print(f"\n--- VERIFICAÇÃO DO GRÁFICO {numero_grafico} ---")

    print("Dia analisado:", dia)
    print("Registros integrados:", len(dados))

    print(
        "Inversores registrados por horário:",
        dados["quantidade_inversores"].min(),
        "a",
        dados["quantidade_inversores"].max()
    )

    print(
        "Potências válidas por horário:",
        dados["potencias_validas"].min(),
        "a",
        dados["potencias_validas"].max()
    )

    # Identificação de horários com equipamentos
    # ou medições de potência ausentes.

    horarios_inversores_incompletos = (
        dados["quantidade_inversores"] < QUANTIDADE_INVERSORES
    ).sum()

    horarios_potencias_incompletas = (
        dados["potencias_validas"] < QUANTIDADE_INVERSORES
    ).sum()

    print(
        "Horários com menos de 20 inversores:",
        horarios_inversores_incompletos
    )

    print(
        "Horários com menos de 20 potências válidas:",
        horarios_potencias_incompletas
    )

    # Resumo estatístico da potência total.

    print("\nResumo estatístico da potência total:")
    print(dados["potencia_total_kw"].describe())

    # Verificação da existência de potências válidas.

    if dados["potencia_total_kw"].notna().sum() == 0:
        raise ValueError(
            f"Nenhuma potência válida encontrada em {dia}."
        )

    # Identificação do pico de potência.

    indice_pico = dados["potencia_total_kw"].idxmax()

    pico = dados.loc[indice_pico]

    print("\n--- PICO DE POTÊNCIA ---")

    print(
        pico[
            [
                "DEVICETIME",
                "SLOPETRANSIENTIRRADIATION",
                "potencia_total_kw",
                "quantidade_inversores",
                "potencias_validas"
            ]
        ]
    )

    # Inspeção individual dos inversores no pico.

    horario_pico = pico["DEVICETIME"]

    leituras_pico = inversores_dia[
        inversores_dia["DEVICETIME"] == horario_pico
    ][["PSKEY", "TOTALACTIVEPOWER"]].sort_values(
        by="TOTALACTIVEPOWER",
        ascending=False
    )

    print("\nPotência individual dos inversores no pico:")
    print(leituras_pico.to_string(index=False))

    # Exportação dos dados utilizados no gráfico.

    prefixo = f"{numero_grafico:02d}"

    dados.to_csv(
        TABLES_DIR / f"{prefixo}_dados_grafico_irradiancia_potencia.csv",
        encoding=CSV_ENCODING,
        index=False
    )

    # Exportação da auditoria da integração temporal.

    auditoria.sort_values("DEVICETIME").to_csv(
        TABLES_DIR / f"{prefixo}_auditoria_integracao.csv",
        encoding=CSV_ENCODING,
        index=False
    )

    # Exportação das potências individuais no pico.

    leituras_pico.to_csv(
        TABLES_DIR / f"{prefixo}_potencias_individuais_pico.csv",
        encoding=CSV_ENCODING,
        index=False
    )


# --------------------------------------------------
# 1.6.3 - Gráfico 2: Irradiância x Potência
# Dia de maior irradiação
# --------------------------------------------------

df_grafico, inversores_dia, df_auditoria_alta = (
    preparar_dados_irradiancia_potencia(
        dia_alta,
        estacao_visual,
        inversores_visual
    )
)

diagnosticar_irradiancia_potencia(
    df_grafico,
    inversores_dia,
    df_auditoria_alta,
    dia_alta,
    2
)

plotar_irradiancia_potencia(
    df_grafico,
    dia_alta,
    2
)
# --------------------------------------------------
# 1.6.4 - Gráfico 3: Irradiância x Potência
# Dia de menor irradiação
# --------------------------------------------------

df_grafico_baixa, inversores_dia_baixa, df_auditoria_baixa = (
    preparar_dados_irradiancia_potencia(
        dia_baixa,
        estacao_visual,
        inversores_visual
    )
)

diagnosticar_irradiancia_potencia(
    df_grafico_baixa,
    inversores_dia_baixa,
    df_auditoria_baixa,
    dia_baixa,
    3
)

plotar_irradiancia_potencia(
    df_grafico_baixa,
    dia_baixa,
    3
)


# ============================================================
# 1.6.5 - Gráfico complementar: Comparativo de irradiância
#         e potência ativa entre os dias selecionados
# ============================================================

# Verificação dos limites da visualização comparativa.
# As escalas fixas facilitam a comparação entre os dias,
# mas não devem ocultar leituras relevantes para o EDA.

print("\n--- VERIFICAÇÃO DO GRÁFICO COMPARATIVO ---")

for dados, dia in [
    (df_grafico, dia_alta),
    (df_grafico_baixa, dia_baixa)
]:

    inicio_visivel = (
        pd.Timestamp(dia) + pd.Timedelta(hours=6)
    )

    fim_visivel = (
        pd.Timestamp(dia) + pd.Timedelta(hours=20)
    )

    fora_horario = (
        (dados["DEVICETIME"] < inicio_visivel) |
        (dados["DEVICETIME"] > fim_visivel)
    ).sum()

    fora_irradiancia = (
        (dados["SLOPETRANSIENTIRRADIATION"] < 0) |
        (dados["SLOPETRANSIENTIRRADIATION"] > 3000)
    ).sum()

    fora_potencia = (
        (dados["potencia_total_kw"] < 0) |
        (
            dados["potencia_total_kw"] >
            POTENCIA_NOMINAL_USINA_KW
        )
    ).sum()

    print(f"\nDia analisado: {dia}")

    print(
        "Primeiro horário:",
        dados["DEVICETIME"].min()
    )

    print(
        "Último horário:",
        dados["DEVICETIME"].max()
    )

    print(
        "Irradiância máxima (W/m²):",
        dados["SLOPETRANSIENTIRRADIATION"].max()
    )

    print(
        "Potência máxima (kW):",
        dados["potencia_total_kw"].max()
    )

    print("Registros fora do limite de horário:", fora_horario)
    print("Registros fora do limite de irradiância:", fora_irradiancia)
    print("Registros fora do limite de potência:", fora_potencia)

# Criação da figura com dois gráficos lado a lado
fig, (ax_alta, ax_baixa) = plt.subplots(
    1, 2, figsize=(20, 7), sharey=True
)

# Organização dos dados de cada gráfico
graficos = [
    (ax_alta, df_grafico, dia_alta, "Dia de maior irradiação"),
    (ax_baixa, df_grafico_baixa, dia_baixa, "Dia de menor irradiação")
]

# Construção dos dois gráficos
for ax1, dados, dia, titulo in graficos:

    # Eixo esquerdo: irradiância
    linha1, = ax1.plot(
        dados["DEVICETIME"],
        dados["SLOPETRANSIENTIRRADIATION"],
        color="tab:blue",
        label="Irradiância (W/m²)"
    )

    ax1.set_ylabel("Irradiância (W/m²)")

    # Eixo direito: potência ativa
    ax2 = ax1.twinx()

    linha2, = ax2.plot(
        dados["DEVICETIME"],
        dados["potencia_total_kw"],
        color="tab:orange",
        label="Potência ativa total (kW)"
    )

    ax2.set_ylabel("Potência ativa (kW)")

    # Padronização das escalas dos eixos verticais.
    # A utilização de limites iguais permite uma comparação
    # direta entre os dias de maior e menor irradiação.
    # A verificação anterior confirmou que nenhuma leitura
    # integrada ultrapassa os limites estabelecidos.

    ax1.set_ylim(0, 3000)
    ax2.set_ylim(0, POTENCIA_NOMINAL_USINA_KW)

    ax1.set_yticks(range(0, 3001, 500))
    ax2.set_yticks(
        range(0, POTENCIA_NOMINAL_USINA_KW + 1, 500)
    )

    # Padronização do intervalo de horários
    ax1.set_xlim(
        pd.Timestamp(dia) + pd.Timedelta(hours=6),
        pd.Timestamp(dia) + pd.Timedelta(hours=20)
    )

    # Formatação dos horários
    ax1.xaxis.set_major_locator(
        mdates.HourLocator(byhour=range(6, 21, 2))
    )

    ax1.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax1.tick_params(axis="x", rotation=0)

    # Título e identificação dos eixos
    ax1.set_title(
        f"{titulo}\n{dia.strftime('%d/%m/%Y')}"
    )

    ax1.set_xlabel("Horário")
    ax1.grid(True, alpha=0.3)
    ax2.grid(False)

# Título geral da figura
fig.suptitle(
    "Comparação da irradiância e potência ativa da usina",
    fontsize=16,
    fontweight="bold"
)

# Legenda única para os dois gráficos
fig.legend(
    handles=[linha1, linha2],
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.5, 0.02)
)

# Ajuste do espaçamento
fig.tight_layout(rect=[0, 0.08, 1, 0.92])

# Salvamento do gráfico comparativo
fig.savefig(
    FIGURES_DIR / "03_comparativo_irradiancia_potencia.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)


if EXIBIR_FIGURAS:
    plt.show()
plt.close()

# --------------------------------------------------
# 1.6.6 - Gráfico 4: Boxplot da potência por inversor
# --------------------------------------------------

# Cópia dos registros de todo o mês para preservar
# os dados originais.

inversores_boxplot = inversores_visual.copy()

# Verificação de duplicidades conflitantes em todo o mês.

duplicados_boxplot = inversores_boxplot[
    inversores_boxplot.duplicated(
        subset=["PSKEY", "DEVICETIME"],
        keep=False
    )
]

conflitos_boxplot = (
    duplicados_boxplot
    .groupby(["PSKEY", "DEVICETIME"])
    .nunique(dropna=False)
    .gt(1)
    .any(axis=1)
)

print("\n--- DUPLICIDADES CONFLITANTES: GRÁFICO 4 ---")
print("Combinações conflitantes:", conflitos_boxplot.sum())

# Interrompe a construção caso existam registros divergentes.

if conflitos_boxplot.any():
    raise ValueError(
        "Existem duplicidades conflitantes na base de inversores."
    )

# Remoção temporária de duplicidades exatas.

duplicatas_boxplot = inversores_boxplot.duplicated().sum()

inversores_boxplot = inversores_boxplot.drop_duplicates()

print("\n--- DUPLICIDADES EXATAS ---")
print("Registros removidos:", duplicatas_boxplot)

# Neutralização temporária do código de erro.

erros_boxplot = (
    inversores_boxplot["TOTALACTIVEPOWER"] == CODIGO_ERRO
).sum()

print("\n--- CÓDIGOS DE ERRO ---")
print("Ocorrências:", erros_boxplot)

inversores_boxplot.loc[
    inversores_boxplot["TOTALACTIVEPOWER"] == CODIGO_ERRO,
    "TOTALACTIVEPOWER"
] = float("nan")

# Conversão da potência de W para kW.

inversores_boxplot["potencia_kw"] = (
    inversores_boxplot["TOTALACTIVEPOWER"] / 1000
)

# Verificação da cobertura temporal e das leituras de potência.
# A comparação entre inversores deve considerar possíveis
# diferenças na disponibilidade dos registros.
#
# Utilizamos os horários observados no conjunto dos inversores
# como referência, evitando considerar automaticamente a
# ausência de registros noturnos como falha de coleta.

total_horarios_inversores = (
    inversores_boxplot["DEVICETIME"].nunique()
)

diagnostico_inversores = (
    inversores_boxplot
    .groupby("PSKEY")
    .agg(
        horarios_registrados=("DEVICETIME", "nunique"),
        potencias_disponiveis=("potencia_kw", "count"),
        potencias_ausentes=(
            "potencia_kw",
            lambda valores: valores.isna().sum()
        ),
        potencias_zeradas=(
            "potencia_kw",
            lambda valores: (valores == 0).sum()
        ),
        potencias_negativas=(
            "potencia_kw",
            lambda valores: (valores < 0).sum()
        ),
        potencias_acima_nominal=(
            "potencia_kw",
            lambda valores: (
                valores > POTENCIA_NOMINAL_INVERSOR_KW
            ).sum()
        )
    )
)

diagnostico_inversores["horarios_sem_registro"] = (
    total_horarios_inversores -
    diagnostico_inversores["horarios_registrados"]
)

diagnostico_inversores["disponibilidade_percentual"] = (
    diagnostico_inversores["potencias_disponiveis"]
    / total_horarios_inversores * 100
).round(2)

# Apresentação dos resultados.

print("\n--- VERIFICAÇÃO DO GRÁFICO 4 ---")

print(
    "Total de horários distintos observados:",
    total_horarios_inversores
)

print(
    "Quantidade de inversores encontrados:",
    len(diagnostico_inversores)
)

print("\n--- COBERTURA E QUALIDADE POR INVERSOR ---")

print(diagnostico_inversores.to_string())

# Exportação do diagnóstico para documentação dos resultados.

diagnostico_inversores.to_csv(
    TABLES_DIR / "04_diagnostico_potencia_inversores.csv",
    encoding=CSV_ENCODING,
    index_label="PSKEY"
)

# Estatísticas descritivas da potência por inversor.

estatisticas_inversores = (
    inversores_boxplot
    .groupby("PSKEY")["potencia_kw"]
    .describe()
)

print("\n--- ESTATÍSTICAS DE POTÊNCIA POR INVERSOR ---")

print(
    estatisticas_inversores.round(2).to_string()
)

print("\nQuantidade de inversores:")
print(inversores_boxplot["PSKEY"].nunique())

# Exportação das estatísticas para consulta posterior.

estatisticas_inversores.to_csv(
    TABLES_DIR / "04_estatisticas_potencia_inversores.csv",
    encoding=CSV_ENCODING,
    index_label="PSKEY"
)

# A comparação utiliza a potência ativa absoluta dos inversores
# com finalidade exploratória.
#
# Diferenças nas distribuições podem estar associadas à
# capacidade instalada dos módulos, às condições ambientais
# ou a problemas operacionais.
#
# A confirmação de baixa performance será realizada nas
# fases posteriores por meio do Performance Ratio (PR),
# que normaliza a geração pela potência instalada e irradiância.

# Construção do boxplot de potência por inversor.

fig, ax = plt.subplots(figsize=(16, 8))

sns.boxplot(
    data=inversores_boxplot,
    x="PSKEY",
    y="potencia_kw",
    order=sorted(
    inversores_boxplot["PSKEY"].unique(),
    key=lambda chave: tuple(map(int, chave.split("_")))
),
    color="steelblue",
    showfliers=True,
    ax=ax
)

# Linha de referência da potência nominal dos inversores.

ax.axhline(
    y=POTENCIA_NOMINAL_INVERSOR_KW,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Potência nominal ({POTENCIA_NOMINAL_INVERSOR_KW} kW)"
)

# Configuração dos títulos e eixos.

ax.set_title(
    "Distribuição da potência ativa por inversor - Outubro/2026"
)

ax.set_xlabel("Identificador do inversor")
ax.set_ylabel("Potência ativa (kW)")

ax.tick_params(axis="x", rotation=45)

ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper right")

fig.tight_layout()

# Salvamento do gráfico.

fig.savefig(
    FIGURES_DIR / "04_boxplot_potencia_inversores.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

if EXIBIR_FIGURAS:
    plt.show()
plt.close()

# --------------------------------------------------
# 1.6.7 - Gráfico 5: Série temporal da energia diária
# --------------------------------------------------

# Cópia da base diária para preservar os dados originais.

usina_grafico = df_usina.copy()


# Conversão da coluna de data e ordenação cronológica.
# Conforme o dicionário de dados, DATA utiliza DD/MM/AAAA.

usina_grafico["DATA"] = pd.to_datetime(
    usina_grafico["DATA"],
    format="%d/%m/%Y"
)

usina_grafico = usina_grafico.sort_values("DATA")


# Verificação de duplicidades e completude da base diária.
# Esperamos um registro por dia durante outubro de 2026.

duplicatas_diarias = usina_grafico.duplicated(
    subset=["DATA"]
).sum()

datas_esperadas = pd.date_range(
    start=DATA_INICIO,
    end=DATA_FIM,
    freq="D"
)

datas_faltantes = datas_esperadas.difference(
    usina_grafico["DATA"]
)

# Identificação de registros fora do período analisado.
# Evita incluir energia de outros meses no total mensal.

datas_fora_periodo = pd.DatetimeIndex(
    usina_grafico["DATA"]
).difference(datas_esperadas)

print("\n--- VERIFICAÇÃO DA BASE DIÁRIA ---")

print("Quantidade de registros:", len(usina_grafico))
print("Datas duplicadas:", duplicatas_diarias)
print("Datas faltantes:", len(datas_faltantes))
print("Datas fora do período:", len(datas_fora_periodo))
print("Primeira data:", usina_grafico["DATA"].min())
print("Última data:", usina_grafico["DATA"].max())


if len(datas_faltantes) > 0:
    print("Dias sem registros:", datas_faltantes)

if duplicatas_diarias > 0:
    raise ValueError(
        "Existem datas duplicadas na base diária."
    )

if len(datas_fora_periodo) > 0:
    raise ValueError(
        "Existem registros fora do período analisado."
    )

# Verificação da equivalência entre os três campos de energia.
# Segundo o dicionário de dados, o SCADA repete o mesmo
# valor de energia diária nessas três colunas.

print("\n--- EQUIVALÊNCIA DAS COLUNAS DE ENERGIA ---")

print(
    "DAILYYIELDOFPLANT e DAILYVIELDBYINVERTER:",
    usina_grafico["DAILYYIELDOFPLANT"].equals(
        usina_grafico["DAILYVIELDBYINVERTER"]
    )
)

print(
    "DAILYYIELDOFPLANT e DAILYLOADCONSUMPTION:",
    usina_grafico["DAILYYIELDOFPLANT"].equals(
        usina_grafico["DAILYLOADCONSUMPTION"]
    )
)


# Conversão da energia diária de Wh para MWh.
# DAILYYIELDOFPLANT representa a energia gerada pela usina
# no dia, conforme o dicionário de dados do projeto.
# A utilização de MWh facilita a interpretação dos valores.

usina_grafico["energia_mwh"] = (
    usina_grafico["DAILYYIELDOFPLANT"] / 1_000_000
)


# Estatísticas descritivas da energia diária.

print("\n--- ESTATÍSTICAS DA ENERGIA DIÁRIA ---")

print(
    usina_grafico["energia_mwh"].describe()
)


# Verificação de valores ausentes, negativos e zerados.
# Esses registros serão investigados na fase de limpeza,
# caso sejam identificados.

print("\n--- VERIFICAÇÃO DAS LEITURAS DE ENERGIA ---")

print(
    "Leituras ausentes:",
    usina_grafico["energia_mwh"].isna().sum()
)

print(
    "Leituras negativas:",
    (usina_grafico["energia_mwh"] < 0).sum()
)

print(
    "Leituras zeradas:",
    (usina_grafico["energia_mwh"] == 0).sum()
)


# Cálculo da energia total registrada e da média diária.

energia_total = usina_grafico["energia_mwh"].sum(
    min_count=1
)

energia_media = usina_grafico["energia_mwh"].mean()

print("\n--- PRODUÇÃO DE ENERGIA ---")

print(
    f"Energia total registrada: {energia_total:.2f} MWh"
)

print(
    f"Energia média diária: {energia_media:.2f} MWh"
)


# Identificação dos dias de maior e menor produção.

dia_maior_energia = usina_grafico.loc[
    usina_grafico["energia_mwh"].idxmax()
]

dia_menor_energia = usina_grafico.loc[
    usina_grafico["energia_mwh"].idxmin()
]

print("\n--- DIA DE MAIOR PRODUÇÃO ---")

print(
    dia_maior_energia[["DATA", "energia_mwh"]]
)

print("\n--- DIA DE MENOR PRODUÇÃO ---")

print(
    dia_menor_energia[["DATA", "energia_mwh"]]
)


## Comparação entre irradiação diária e energia produzida
# nos dias selecionados e nos extremos de produção.
#
# A maior disponibilidade de recurso solar não implica
# necessariamente a maior produção energética, pois
# outros fatores podem influenciar o desempenho da usina.

dias_comparacao = [
    dia_alta,
    dia_baixa,
    dia_maior_energia["DATA"].date(),
    dia_menor_energia["DATA"].date()
]

comparacao_energia = usina_grafico.loc[
    usina_grafico["DATA"].dt.date.isin(dias_comparacao),
    ["DATA", "DAILYIRRADIATION", "energia_mwh"]
].copy()

# Conversão da irradiação diária de Wh/m² para kWh/m².

comparacao_energia["irradiacao_kwh_m2"] = (
    comparacao_energia["DAILYIRRADIATION"] / 1000
)

comparacao_energia = comparacao_energia[
    ["DATA", "irradiacao_kwh_m2", "energia_mwh"]
]

print("\n--- IRRADIAÇÃO E ENERGIA NOS DIAS SELECIONADOS ---")

print(
    comparacao_energia.round({
        "irradiacao_kwh_m2": 4,
        "energia_mwh": 4
    }).to_string(index=False)
)

# Construção da série temporal de energia diária.

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    usina_grafico["DATA"],
    usina_grafico["energia_mwh"],
    color="tab:blue",
    marker="o",
    markersize=5,
    linewidth=2,
    label="Energia diária"
)


# Linha de referência da média diária de produção.

ax.axhline(
    y=energia_media,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    label=f"Média diária ({energia_media:.2f} MWh)"
)


# Destaque do dia de maior produção.

ax.scatter(
    dia_maior_energia["DATA"],
    dia_maior_energia["energia_mwh"],
    color="green",
    s=100,
    zorder=5,
    label="Maior produção"
)


# Destaque do dia de menor produção.

ax.scatter(
    dia_menor_energia["DATA"],
    dia_menor_energia["energia_mwh"],
    color="red",
    s=100,
    zorder=5,
    label="Menor produção"
)


# Configuração dos títulos e eixos.

ax.set_title(
    "Produção diária de energia da usina - Outubro/2026"
)

ax.set_xlabel("Data")
ax.set_ylabel("Energia produzida (MWh)")

# O eixo vertical inicia em zero para representar
# a magnitude da produção energética sem amplificar
# visualmente as diferenças entre os dias.

ax.set_ylim(bottom=0)

# Formatação das datas no eixo horizontal.
# Exibição das marcações a cada dois dias.

ax.xaxis.set_major_locator(
    mdates.DayLocator(interval=2)
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%d/%m")
)

ax.tick_params(axis="x", rotation=45)

ax.grid(alpha=0.3)
ax.legend(loc="best")

fig.tight_layout()


# Salvamento do gráfico.

fig.savefig(
    FIGURES_DIR / "05_serie_temporal_energia_diaria.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

if EXIBIR_FIGURAS:
    plt.show()
plt.close()


# Exportação dos dados utilizados na visualização.
# Permite consultar os resultados sem executar novamente
# todo o script de análise exploratória.

usina_grafico[["DATA", "energia_mwh"]].to_csv(
    TABLES_DIR / "05_dados_energia_diaria.csv",
    encoding=CSV_ENCODING,
    index=False
)

# ==================================================
# 1.7 - FINALIZAÇÃO DA ANÁLISE EXPLORATÓRIA
# ==================================================

# Cálculo do tempo total de execução.

tempo_execucao = perf_counter() - inicio_execucao

minutos, segundos = divmod(tempo_execucao, 60)

# Contagem dos arquivos disponíveis nos diretórios de saída.

quantidade_figuras = len(list(FIGURES_DIR.glob("*.png")))
quantidade_tabelas = len(list(TABLES_DIR.glob("*.csv")))

# Resumo da execução.

print("\n" + "=" * 60)
print("FASE 1 - ANÁLISE EXPLORATÓRIA FINALIZADA")
print("=" * 60)

print("\nExecução concluída com sucesso!")

print("Bases analisadas:", len(tabelas))
print("Figuras disponíveis no projeto:", quantidade_figuras)
print("Tabelas disponíveis no projeto:", quantidade_tabelas)

print(
    f"Tempo total de execução: "
    f"{int(minutos)} min e {segundos:.2f} s"
)

print("\nDiretórios de saída:")
print("Figuras:", FIGURES_DIR)
print("Tabelas:", TABLES_DIR)