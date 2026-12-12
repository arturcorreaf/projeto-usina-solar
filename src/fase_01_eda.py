from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# FASE 1 - CARGA E ANÁLISE EXPLORATÓRIA (EDA)
# ==================================================
# Objetivo:
# Explorar as três bases de dados da usina solar,
# identificando suas características, inconsistências
# e possíveis problemas que orientarão a preparação.

# 1.1 - Configuração dos caminhos

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 1.2 - Carregamento dos arquivos CSV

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

# ==================================================
# 1.5 - SUMÁRIO ESTATÍSTICO
# ==================================================

for nome, df in tabelas.items():

    print(f"\n{'=' * 60}")
    print(f"SUMÁRIO ESTATÍSTICO: {nome}")
    print("=" * 60)

    print(df.describe())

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
        "200 a 399",
        "400 a 599",
        "600 a 799",
        "800 a 999",
        "1000 a 1199",
        "1200 a 1599",
        "1600 ou mais"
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

print("Leituras válidas:", irradiancia_plano.count())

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
    dpi=300
)

plt.show()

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

# Seleção dos dias de maior e menor irradiação.
# Utilizado o maior valor diário acumulado no plano dos módulos.

resumo_dias = (
    estacao_visual.groupby("DATA_ANALISE")
    .agg(
        irradiacao_diaria=("SLOPEDAILYIRRADIATION", "max"),
        horarios_unicos=("DEVICETIME", "nunique")
    )
    .sort_values("irradiacao_diaria", ascending=False)
)

dia_alta = resumo_dias.index[0]
dia_baixa = resumo_dias.index[-1]

dias_selecionados = [dia_alta, dia_baixa]

print("\n--- CINCO DIAS COM MAIOR IRRADIAÇÃO ---")
print(resumo_dias.head(5))

print("\n--- CINCO DIAS COM MENOR IRRADIAÇÃO ---")
print(resumo_dias.tail(5))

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

codigo_erro = 2147483647

leituras_erro = df_inversores[
    df_inversores["TOTALACTIVEPOWER"] == codigo_erro
]

print("\n--- DIAGNÓSTICO DO CÓDIGO DE ERRO ---")
print("Total de ocorrências:", len(leituras_erro))

print(
    leituras_erro[
        ["PSKEY", "TOTALACTIVEPOWER", "DEVICETIME"]
    ].to_string(index=False)
)
# --------------------------------------------------
# 1.6.3 - Gráfico 2: Irradiância x Potência
# Dia de maior irradiação
# --------------------------------------------------

# Seleção dos registros do dia de maior irradiação.
# As cópias são utilizadas para evitar dupla contagem
# de linhas integralmente duplicadas.

estacao_dia = (
    estacao_visual[
        estacao_visual["DATA_ANALISE"] == dia_alta
    ]
    .drop_duplicates()
    [["DEVICETIME", "SLOPETRANSIENTIRRADIATION"]]
    .copy()
)

inversores_dia = (
    inversores_visual[
        inversores_visual["DEVICETIME"].dt.date == dia_alta
    ]
    .drop_duplicates()
    .copy()
)

# Identificação e neutralização temporária do código de erro.

erros_no_dia = (
    inversores_dia["TOTALACTIVEPOWER"] == codigo_erro
).sum()

print("\n--- CÓDIGOS DE ERRO NO DIA SELECIONADO ---")
print("Ocorrências:", erros_no_dia)

inversores_dia.loc[
    inversores_dia["TOTALACTIVEPOWER"] == codigo_erro,
    "TOTALACTIVEPOWER"
] = float("nan")

# Soma da potência ativa dos inversores por horário.
# A potência original está em W e será convertida para kW.
# min_count=1 evita transformar leituras totalmente ausentes em zero.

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

potencia_por_horario["potencia_total_kw"] = (
    potencia_por_horario["potencia_total_w"] / 1000
)

# Integração das tabelas pelo horário de leitura.
# A validação one_to_one garante um único registro por horário
# em cada tabela utilizada na integração.

df_grafico = pd.merge(
    estacao_dia,
    potencia_por_horario,
    on="DEVICETIME",
    how="inner",
    validate="one_to_one"
).sort_values("DEVICETIME")

# Verificação dos dados utilizados no gráfico.

print("\n--- VERIFICAÇÃO DO GRÁFICO 2 ---")

print("Dia analisado:", dia_alta)
print("Registros integrados:", len(df_grafico))

print(
    "Inversores registrados por horário:",
    df_grafico["quantidade_inversores"].min(),
    "a",
    df_grafico["quantidade_inversores"].max()
)

print(
    "Potências válidas por horário:",
    df_grafico["potencias_validas"].min(),
    "a",
    df_grafico["potencias_validas"].max()
)

print("\nResumo estatístico da potência total:")
print(df_grafico["potencia_total_kw"].describe())

# Identificação do horário de maior geração.

indice_pico = df_grafico["potencia_total_kw"].idxmax()

pico = df_grafico.loc[indice_pico]

print("\n--- PICO DE GERAÇÃO ---")

print(
    pico[
        [
            "DEVICETIME",
            "SLOPETRANSIENTIRRADIATION",
            "potencia_total_kw"
        ]
    ]
)

# Inspeção das potências individuais no horário do pico.

horario_pico = pico["DEVICETIME"]

leituras_pico = inversores_dia[
    inversores_dia["DEVICETIME"] == horario_pico
][["PSKEY", "TOTALACTIVEPOWER"]].sort_values(
    by="TOTALACTIVEPOWER",
    ascending=False
)

print("\nPotência individual dos inversores no pico:")
print(leituras_pico.to_string(index=False))

# Construção do gráfico com dois eixos verticais.
# Cada eixo representa uma grandeza e unidade diferente.

fig, ax1 = plt.subplots(figsize=(13, 6))

linha_irradiancia, = ax1.plot(
    df_grafico["DEVICETIME"],
    df_grafico["SLOPETRANSIENTIRRADIATION"],
    label="Irradiância (W/m²)",
    color="tab:blue",
    linewidth=2
)

ax1.set_xlabel("Horário")
ax1.set_ylabel("Irradiância (W/m²)")
ax1.set_title(
    f"Irradiância e Potência Ativa - {dia_alta.strftime('%d/%m/%Y')}"
)

ax1.grid(alpha=0.3)

ax2 = ax1.twinx()

linha_potencia, = ax2.plot(
    df_grafico["DEVICETIME"],
    df_grafico["potencia_total_kw"],
    label="Potência ativa total (kW)",
    color="tab:orange",
    linewidth=2
)

ax2.set_ylabel("Potência ativa (kW)")

# Legenda conjunta para os dois eixos.

ax1.legend(
    handles=[linha_irradiancia, linha_potencia],
    loc="upper left"
)

fig.autofmt_xdate()
fig.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_irradiancia_potencia_25-10-2026.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()