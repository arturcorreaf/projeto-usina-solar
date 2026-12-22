# ==================================================
# FASE 3 - INTEGRAÇÃO E FEATURE ENGINEERING
# ==================================================
#
# Objetivo:
# Integrar as bases tratadas, criar indicadores de
# desempenho e preparar os dados para as análises
# operacionais e os modelos de Machine Learning.

from time import perf_counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    CSV_ENCODING,
    DATA_INICIO,
    DATA_FIM,
    QUANTIDADE_INVERSORES,
    LIMIAR_IRRADIACAO_ACUMULADA_WHM2,
    LIMIAR_IRRADIANCIA_WM2,
    LIMIAR_PR_BAIXA_PERFORMANCE,
    FIGURE_DPI,
    EXIBIR_FIGURAS,
)

# Registro do instante inicial da execução.
inicio_execucao = perf_counter()

# Criação dos diretórios de saída, caso não existam.
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 3.1 - CARREGAMENTO E VALIDAÇÃO DAS BASES TRATADAS
# ==================================================

# As bases exportadas na Fase 2 são utilizadas para
# preservar os tratamentos anteriormente validados.
#
# Como o formato CSV não preserva os tipos temporais,
# as colunas de data são convertidas durante a leitura.

df_inversores = pd.read_csv(
    PROCESSED_DIR / "inversores_5min_tratados.csv",
    encoding=CSV_ENCODING,
    parse_dates=["DEVICETIME"]
)

df_estacao = pd.read_csv(
    PROCESSED_DIR / "estacao_meteorologica_5min_tratada.csv",
    encoding=CSV_ENCODING,
    parse_dates=["DEVICETIME"]
)

df_usina = pd.read_csv(
    PROCESSED_DIR / "usina_diario_tratada.csv",
    encoding=CSV_ENCODING,
    parse_dates=["DATA"]
)

# As chaves de identificação são verificadas antes
# da integração para evitar associações incorretas
# e multiplicação indevida dos registros.

def validar_base(df, nome, coluna_data, chaves):

    if not pd.api.types.is_datetime64_any_dtype(df[coluna_data]):
        raise ValueError(f"Tipo temporal inválido: {nome}")

    chaves_nulas = df[chaves].isna().any(axis=1).sum()
    duplicatas = df.duplicated(subset=chaves).sum()

    fora_periodo = (
        (df[coluna_data] < pd.Timestamp(DATA_INICIO)) |
        (df[coluna_data] >= pd.Timestamp(DATA_FIM) + pd.Timedelta(days=1))
    ).sum()

    print(f"\n--- VALIDAÇÃO DA BASE: {nome} ---")
    print("Dimensões:", df.shape)
    print("Primeira data:", df[coluna_data].min())
    print("Última data:", df[coluna_data].max())
    print("Chaves nulas:", chaves_nulas)
    print("Duplicatas por chave:", duplicatas)
    print("Registros fora do período:", fora_periodo)
    print("Valores ausentes:", df.isna().sum().sum())

    if chaves_nulas or duplicatas or fora_periodo:
        raise ValueError(f"Inconsistências identificadas: {nome}")


validar_base(
    df_inversores,
    "Inversores",
    "DEVICETIME",
    ["PSKEY", "DEVICETIME"]
)

validar_base(
    df_estacao,
    "Estação meteorológica",
    "DEVICETIME",
    ["DEVICETIME"]
)

validar_base(
    df_usina,
    "Resumo diário da usina",
    "DATA",
    ["DATA"]
)

# Confirmação da quantidade de equipamentos esperada.

quantidade_inversores = df_inversores["PSKEY"].nunique()

print("\n--- VALIDAÇÃO DOS EQUIPAMENTOS ---")
print("Quantidade de inversores:", quantidade_inversores)

if quantidade_inversores != QUANTIDADE_INVERSORES:
    raise ValueError("Quantidade inesperada de inversores.")

# ==================================================
# 3.2 - INTEGRAÇÃO TEMPORAL DAS BASES
# ==================================================

# A integração utiliza um left join para preservar
# todos os registros dos inversores, inclusive aqueles
# sem correspondência na estação meteorológica.
#
# A relação many_to_one garante que vários inversores
# possam compartilhar uma única leitura meteorológica
# por horário, sem multiplicação indevida de registros.

df_integrado = pd.merge(
    df_inversores,
    df_estacao,
    on="DEVICETIME",
    how="left",
    validate="many_to_one",
    indicator=True
).sort_values(
    ["DEVICETIME", "PSKEY"]
).reset_index(drop=True)

# Identificação dos registros sem correspondência.

mascara_sem_correspondencia = (
    df_integrado["_merge"] == "left_only"
)

registros_sem_correspondencia = (
    mascara_sem_correspondencia.sum()
)

registros_com_correspondencia = (
    (df_integrado["_merge"] == "both").sum()
)

percentual_correspondencia = (
    registros_com_correspondencia / len(df_integrado) * 100
)

# Auditoria dos horários distintos das duas bases.
# O outer join permite identificar horários exclusivos
# de cada tabela sem considerar a repetição por inversor.

df_auditoria_horarios = pd.merge(
    df_inversores[["DEVICETIME"]].drop_duplicates(),
    df_estacao[["DEVICETIME"]],
    on="DEVICETIME",
    how="outer",
    validate="one_to_one",
    indicator=True
)

contagem_horarios = (
    df_auditoria_horarios["_merge"].value_counts()
)

print("\n--- AUDITORIA DA INTEGRAÇÃO TEMPORAL ---")

print("Horários distintos dos inversores:",
      df_inversores["DEVICETIME"].nunique())

print("Horários distintos da estação:",
      df_estacao["DEVICETIME"].nunique())

print("Horários presentes nas duas bases:",
      contagem_horarios.get("both", 0))

print("Horários somente nos inversores:",
      contagem_horarios.get("left_only", 0))

print("Horários somente na estação:",
      contagem_horarios.get("right_only", 0))

print("\n--- COBERTURA DA INTEGRAÇÃO ---")

print("Registros antes da integração:", len(df_inversores))
print("Registros após a integração:", len(df_integrado))
print("Registros com correspondência:", registros_com_correspondencia)
print("Registros sem correspondência:", registros_sem_correspondencia)

print(
    f"Percentual de correspondência: "
    f"{percentual_correspondencia:.4f}%"
)

# Consolidação da cobertura temporal por dia.
# O diagnóstico auxilia na identificação das lacunas
# meteorológicas que afetam a integração.

df_auditoria_horarios["DATA"] = (
    df_auditoria_horarios["DEVICETIME"].dt.normalize()
)

df_cobertura_diaria = pd.crosstab(
    df_auditoria_horarios["DATA"],
    df_auditoria_horarios["_merge"]
).reindex(
    columns=["both", "left_only", "right_only"],
    fill_value=0
).rename(columns={
    "both": "horarios_correspondentes",
    "left_only": "horarios_somente_inversores",
    "right_only": "horarios_somente_estacao"
})

# Contabilização dos registros individuais de inversores
# afetados pelas lacunas meteorológicas de cada dia.

registros_sem_correspondencia_por_dia = (
    df_integrado.loc[mascara_sem_correspondencia]
    .groupby(
        df_integrado.loc[
            mascara_sem_correspondencia, "DEVICETIME"
        ].dt.normalize()
    )
    .size()
)

df_cobertura_diaria["registros_sem_correspondencia"] = (
    registros_sem_correspondencia_por_dia
    .reindex(df_cobertura_diaria.index, fill_value=0)
)

df_cobertura_diaria = df_cobertura_diaria.reset_index()

print("\n--- DIAGNÓSTICO DIÁRIO DA INTEGRAÇÃO ---")
print(df_cobertura_diaria.to_string(index=False))

# Exportação das evidências da integração temporal.

df_cobertura_diaria.to_csv(
    TABLES_DIR / "fase_03_auditoria_integracao.csv",
    index=False,
    encoding=CSV_ENCODING,
    date_format="%Y-%m-%d"
)

# A coluna auxiliar do merge é removida após a auditoria.

df_integrado = df_integrado.drop(columns="_merge")

# Validação da integridade da base integrada.

duplicatas_integracao = df_integrado.duplicated(
    subset=["PSKEY", "DEVICETIME"]
).sum()

print("\n--- VALIDAÇÃO DA BASE INTEGRADA ---")

print("Dimensões:", df_integrado.shape)
print("Duplicatas por chave:", duplicatas_integracao)

print(
    "Registros preservados:",
    len(df_integrado) == len(df_inversores)
)

if (
    len(df_integrado) != len(df_inversores)
    or duplicatas_integracao > 0
):
    raise ValueError("Inconsistências na integração das bases.")

# ==================================================
# 3.3 - ESTIMATIVA DA POTÊNCIA INSTALADA POR INVERSOR
# ==================================================

# Conforme a seção 4.4 do enunciado, a potência
# instalada é estimada pela razão entre a energia
# teórica acumulada e a irradiação acumulada no plano.
#
# São consideradas somente leituras com irradiação
# acumulada superior ao limite de 500 Wh/m².
# A mediana reduz a influência de valores extremos
# e de imprecisões nos contadores acumulados.

mascara_estimativa = (
    (
        df_integrado["SLOPEDAILYIRRADIATION"]
        > LIMIAR_IRRADIACAO_ACUMULADA_WHM2
    ) &
    (df_integrado["DAILYYIELDTHEORETICAL"] > 0)
)

df_estimativa_potencia = df_integrado.loc[
    mascara_estimativa,
    [
        "PSKEY",
        "DAILYYIELDTHEORETICAL",
        "SLOPEDAILYIRRADIATION"
    ]
].copy()

# Cálculo da potência instalada estimada por leitura.

df_estimativa_potencia["potencia_estimada_kwp"] = (
    df_estimativa_potencia["DAILYYIELDTHEORETICAL"] /
    df_estimativa_potencia["SLOPEDAILYIRRADIATION"]
)

# Exclusão de eventuais resultados não finitos.

df_estimativa_potencia["potencia_estimada_kwp"] = (
    df_estimativa_potencia["potencia_estimada_kwp"]
    .replace([float("inf"), -float("inf")], float("nan"))
)

df_estimativa_potencia = df_estimativa_potencia.dropna(
    subset=["potencia_estimada_kwp"]
)

# Consolidação das estimativas por inversor.
# A mediana é utilizada como capacidade instalada,
# enquanto as demais estatísticas permitem avaliar
# a consistência das estimativas individuais.

df_potencia_instalada = (
    df_estimativa_potencia.groupby("PSKEY")
    .agg(
        quantidade_leituras=("potencia_estimada_kwp", "count"),
        potencia_instalada_kwp=("potencia_estimada_kwp", "median"),
        minimo_kwp=("potencia_estimada_kwp", "min"),
        maximo_kwp=("potencia_estimada_kwp", "max"),
        desvio_padrao_kwp=("potencia_estimada_kwp", "std")
    )
    .reset_index()
)

# Validação das estimativas de potência instalada.

if (
    len(df_potencia_instalada) != QUANTIDADE_INVERSORES
    or df_potencia_instalada["potencia_instalada_kwp"].isna().any()
    or (df_potencia_instalada["potencia_instalada_kwp"] <= 0).any()
):
    raise ValueError("Estimativas de potência instalada inválidas.")

# Associação da capacidade instalada às leituras
# de cada equipamento, preservando todos os registros.
# Os valores não são arredondados antes dos cálculos de PR.

df_integrado["potencia_instalada_kwp"] = (
    df_integrado["PSKEY"].map(
        df_potencia_instalada.set_index("PSKEY")[
            "potencia_instalada_kwp"
        ]
    )
)

# Cálculo da capacidade instalada total da usina.

potencia_instalada_total_kwp = (
    df_potencia_instalada["potencia_instalada_kwp"].sum()
)

print("\n--- ESTIMATIVA DA POTÊNCIA INSTALADA ---")

print(
    "Leituras utilizadas na estimativa:",
    len(df_estimativa_potencia)
)

print(
    df_potencia_instalada.round(4).to_string(index=False)
)

print("\n--- CAPACIDADE INSTALADA DA USINA ---")

print("Inversores com estimativas:", len(df_potencia_instalada))

print(
    f"Potência instalada total: "
    f"{potencia_instalada_total_kwp:.2f} kWp"
)

print(
    f"Potência instalada total: "
    f"{potencia_instalada_total_kwp / 1000:.4f} MWp"
)

print(
    "Valores ausentes de potência instalada:",
    df_integrado["potencia_instalada_kwp"].isna().sum()
)

print("Dimensões da base integrada:", df_integrado.shape)

# Exportação das estimativas para documentação e
# utilização nas análises de desempenho posteriores.

df_potencia_instalada.to_csv(
    TABLES_DIR / "fase_03_potencia_instalada_inversores.csv",
    index=False,
    encoding=CSV_ENCODING
)

# ==================================================
# 3.4 - CRIAÇÃO DOS ATRIBUTOS OBRIGATÓRIOS
# ==================================================

# Conversão da potência ativa de W para kW,
# mantendo a unidade original na coluna do SCADA.

df_integrado["potencia_ativa_kw"] = (
    df_integrado["TOTALACTIVEPOWER"] / 1000
)

# Representação numérica do horário da leitura.

df_integrado["hora_decimal"] = (
    df_integrado["DEVICETIME"].dt.hour +
    df_integrado["DEVICETIME"].dt.minute / 60
)

# O PR é calculado somente nos intervalos com
# irradiância igual ou superior a 200 W/m².
#
# São exigidas medições válidas de potência e
# irradiância, além de capacidade instalada positiva.
# Valores ausentes ou denominadores inválidos não
# devem produzir indicadores artificiais de desempenho.

irradiancia = df_integrado["SLOPETRANSIENTIRRADIATION"]
potencia = df_integrado["potencia_ativa_kw"]
capacidade = df_integrado["potencia_instalada_kwp"]

irradiancia_valida = (
    np.isfinite(irradiancia) &
    (irradiancia >= 0)
)

mascara_janela_diurna = (
    irradiancia_valida &
    (irradiancia >= LIMIAR_IRRADIANCIA_WM2)
)

mascara_pr_valido = (
    mascara_janela_diurna &
    np.isfinite(potencia) &
    (potencia >= 0) &
    np.isfinite(capacidade) &
    (capacidade > 0)
)

# Potência de referência em kW, considerando
# a capacidade instalada e a irradiância disponível.

denominador_pr = (
    capacidade * irradiancia / 1000
)

# O denominador é utilizado somente quando válido,
# evitando divisões por zero e resultados infinitos.

df_integrado["pr_intervalo"] = (
    potencia.where(mascara_pr_valido) /
    denominador_pr.where(mascara_pr_valido)
)

# Criação da variável-alvo binária:
# 1 = baixa performance (PR inferior a 0,70).
# 0 = performance normal (PR igual ou superior a 0,70).
#
# Registros sem PR válido permanecem sem classificação,
# evitando classificá-los incorretamente como normais.

df_integrado["baixa_performance"] = pd.Series(
    pd.NA,
    index=df_integrado.index,
    dtype="Int8"
)

mascara_pr_calculado = df_integrado["pr_intervalo"].notna()

df_integrado.loc[
    mascara_pr_calculado,
    "baixa_performance"
] = (
    df_integrado.loc[
        mascara_pr_calculado,
        "pr_intervalo"
    ] < LIMIAR_PR_BAIXA_PERFORMANCE
).astype("int8")

# Auditoria da cobertura do cálculo do PR.
# As categorias são mutuamente exclusivas.

df_cobertura_pr = pd.DataFrame({
    "Situacao": [
        "Irradiância ausente ou inválida",
        "Irradiância abaixo do limite",
        "Janela diurna com demais dados inválidos",
        "PR calculado"
    ],
    "Quantidade": [
        (~irradiancia_valida).sum(),
        (irradiancia_valida & ~mascara_janela_diurna).sum(),
        (mascara_janela_diurna & ~mascara_pr_valido).sum(),
        mascara_pr_calculado.sum()
    ]
})

df_cobertura_pr["Percentual (%)"] = (
    df_cobertura_pr["Quantidade"] / len(df_integrado) * 100
).round(4)

print("\n--- COBERTURA DO CÁLCULO DO PR ---")
print(df_cobertura_pr.to_string(index=False))

# Valores de PR superiores a 1 não são limitados
# automaticamente, pois devem ser avaliados considerando
# as condições físicas e a precisão das medições.

print("\n--- ESTATÍSTICAS DO PERFORMANCE RATIO ---")
print(df_integrado["pr_intervalo"].describe())

print(
    "\nValores de PR superiores a 1:",
    (df_integrado["pr_intervalo"] > 1).sum()
)

print("\n--- VALIDAÇÃO DOS ATRIBUTOS CRIADOS ---")

print(
    "Valores infinitos de PR:",
    np.isinf(df_integrado["pr_intervalo"]).sum()
)

print(
    "Registros classificados:",
    df_integrado["baixa_performance"].notna().sum()
)

print(
    "Registros sem classificação:",
    df_integrado["baixa_performance"].isna().sum()
)

print("Dimensões da base integrada:", df_integrado.shape)

# Validação da consistência dos indicadores.

if (
    np.isinf(df_integrado["pr_intervalo"]).any()
    or (df_integrado["pr_intervalo"] < 0).any()
    or df_cobertura_pr["Quantidade"].sum() != len(df_integrado)
    or not df_integrado["pr_intervalo"].notna().equals(
        df_integrado["baixa_performance"].notna()
    )
):
    raise ValueError("Inconsistências nos atributos calculados.")

# Exportação do diagnóstico de cobertura do PR.

df_cobertura_pr.to_csv(
    TABLES_DIR / "fase_03_cobertura_pr.csv",
    index=False,
    encoding=CSV_ENCODING
)

# ==================================================
# 3.5 - DISTRIBUIÇÃO DA VARIÁVEL-ALVO
# ==================================================

# São considerados somente os registros classificados.
# Intervalos sem PR válido não pertencem a nenhuma
# das duas classes e não devem afetar seus percentuais.

contagem_classes = (
    df_integrado["baixa_performance"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

total_classificados = contagem_classes.sum()

if total_classificados == 0:
    raise ValueError("Nenhum registro classificado disponível.")

# Consolidação da distribuição absoluta e percentual.

df_distribuicao_alvo = pd.DataFrame({
    "Classe": [0, 1],
    "Descricao": [
        "Performance normal",
        "Baixa performance"
    ],
    "Quantidade": contagem_classes.to_numpy(dtype=int)
})

df_distribuicao_alvo["Percentual (%)"] = (
    df_distribuicao_alvo["Quantidade"] /
    total_classificados * 100
)

print("\n--- DISTRIBUIÇÃO DA VARIÁVEL-ALVO ---")

print(
    df_distribuicao_alvo.round(4).to_string(index=False)
)

print("\nTotal de registros classificados:", total_classificados)

print(
    "Registros sem classificação:",
    df_integrado["baixa_performance"].isna().sum()
)

# Verificação da consistência da distribuição.

if total_classificados != df_integrado["pr_intervalo"].notna().sum():
    raise ValueError("Inconsistência na distribuição das classes.")

# Construção do gráfico de barras.
# A visualização permite identificar o desbalanceamento
# que deverá ser considerado na etapa de classificação.

sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(9, 6))

barras = ax.bar(
    ["Performance normal (0)", "Baixa performance (1)"],
    df_distribuicao_alvo["Quantidade"],
    color=["tab:blue", "tab:orange"],
    width=0.55
)

# Apresentação das quantidades e dos percentuais
# acima de cada barra.

rotulos = [
    f"{quantidade:,}\n({percentual:.2f}%)".replace(",", ".")
    for quantidade, percentual in zip(
        df_distribuicao_alvo["Quantidade"],
        df_distribuicao_alvo["Percentual (%)"]
    )
]

ax.bar_label(
    barras,
    labels=rotulos,
    padding=5,
    fontsize=11
)

ax.set_title("Distribuição da Variável-Alvo")
ax.set_xlabel("Classe")
ax.set_ylabel("Quantidade de registros")

ax.set_ylim(
    0,
    df_distribuicao_alvo["Quantidade"].max() * 1.18
)

ax.grid(axis="y", alpha=0.3)
ax.grid(axis="x", visible=False)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "fase_03_distribuicao_baixa_performance.png",
    dpi=FIGURE_DPI,
    bbox_inches="tight"
)

if EXIBIR_FIGURAS:
    plt.show()

plt.close(fig)

# Exportação da distribuição para documentação e
# utilização nas futuras avaliações de classificação.

df_distribuicao_alvo.to_csv(
    TABLES_DIR / "fase_03_distribuicao_baixa_performance.csv",
    index=False,
    encoding=CSV_ENCODING
)