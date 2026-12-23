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
    INTERVALO_MINUTOS,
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

# Consolidação das estatísticas do Performance Ratio.
# A exportação permite consultar os indicadores e
# referenciá-los diretamente na documentação do projeto.

estatisticas_pr = df_integrado["pr_intervalo"].describe()

quantidade_pr_superior_um = (
    df_integrado["pr_intervalo"] > 1
).sum()

percentual_pr_superior_um = (
    quantidade_pr_superior_um / estatisticas_pr["count"] * 100
)

print("\n--- ESTATÍSTICAS DO PERFORMANCE RATIO ---")
print(estatisticas_pr)

print(
    "\nValores de PR superiores a 1:",
    quantidade_pr_superior_um
)

print(
    f"Percentual de PR superior a 1: "
    f"{percentual_pr_superior_um:.4f}%"
)

df_estatisticas_pr = pd.DataFrame({
    "Indicador": [
        "Registros com PR calculado",
        "Média",
        "Desvio padrão",
        "Mínimo",
        "Primeiro quartil (25%)",
        "Mediana (50%)",
        "Terceiro quartil (75%)",
        "Máximo",
        "Registros com PR superior a 1",
        "Percentual de PR superior a 1 (%)"
    ],
    "Valor": [
        estatisticas_pr["count"],
        estatisticas_pr["mean"],
        estatisticas_pr["std"],
        estatisticas_pr["min"],
        estatisticas_pr["25%"],
        estatisticas_pr["50%"],
        estatisticas_pr["75%"],
        estatisticas_pr["max"],
        quantidade_pr_superior_um,
        percentual_pr_superior_um
    ]
})

# Exportação das estatísticas para documentação.

df_estatisticas_pr.to_csv(
    TABLES_DIR / "fase_03_estatisticas_pr.csv",
    index=False,
    encoding=CSV_ENCODING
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

# ==================================================
# 3.6 - VALIDAÇÃO DA ENERGIA DIÁRIA E DO PR
# ==================================================

# A validação utiliza todos os registros dos inversores,
# incluindo aqueles fora da janela de irradiância
# utilizada para calcular o PR por intervalo.
#
# O filtro de 200 W/m² não é aplicado à energia diária,
# pois excluiria parte da produção efetivamente registrada.

df_validacao_energia = df_integrado[
    [
        "PSKEY",
        "DEVICETIME",
        "TODAYYIELD",
        "potencia_ativa_kw"
    ]
].copy()

df_validacao_energia["DATA"] = (
    df_validacao_energia["DEVICETIME"].dt.normalize()
)

intervalo_horas = INTERVALO_MINUTOS / 60

# --------------------------------------------------
# 3.6.1 - Cálculo da energia diária por inversor
# --------------------------------------------------

# Método A: o TODAYYIELD representa a energia acumulada
# desde o início do dia. O maior valor diário é utilizado
# como estimativa da energia produzida pelo inversor.
#
# Método B: a potência de cada leitura é multiplicada
# pela duração do intervalo de coleta.
# A soma com min_count=1 evita representar grupos
# completamente ausentes como geração igual a zero.

df_energia_inversor_diaria = (
    df_validacao_energia.groupby(["DATA", "PSKEY"])
    .agg(
        energia_contador_wh=("TODAYYIELD", "max"),
        soma_potencia_kw=(
            "potencia_ativa_kw",
            lambda valores: valores.sum(min_count=1)
        ),
        leituras_registradas=("DEVICETIME", "size"),
        potencias_disponiveis=("potencia_ativa_kw", "count")
    )
    .reset_index()
)

df_energia_inversor_diaria["energia_contador_kwh"] = (
    df_energia_inversor_diaria["energia_contador_wh"] / 1000
)

df_energia_inversor_diaria["energia_potencia_kwh"] = (
    df_energia_inversor_diaria["soma_potencia_kw"] *
    intervalo_horas
)

# --------------------------------------------------
# 3.6.2 - Consolidação da energia diária da usina
# --------------------------------------------------

# A energia total diária é obtida pela soma das
# estimativas individuais dos inversores.
#
# A cobertura das medições é mantida para identificar
# possíveis subestimativas causadas por dados ausentes.

df_energia_usina_diaria = (
    df_energia_inversor_diaria.groupby("DATA")
    .agg(
        energia_contador_kwh=(
            "energia_contador_kwh",
            lambda valores: valores.sum(min_count=1)
        ),
        energia_potencia_kwh=(
            "energia_potencia_kwh",
            lambda valores: valores.sum(min_count=1)
        ),
        inversores_registrados=("PSKEY", "nunique"),
        inversores_com_contador=("energia_contador_kwh", "count"),
        inversores_com_potencia=("energia_potencia_kwh", "count"),
        leituras_registradas=("leituras_registradas", "sum"),
        potencias_disponiveis=("potencias_disponiveis", "sum")
    )
    .reset_index()
)

df_energia_usina_diaria["potencias_ausentes"] = (
    df_energia_usina_diaria["leituras_registradas"] -
    df_energia_usina_diaria["potencias_disponiveis"]
)

# --------------------------------------------------
# 3.6.3 - Obtenção da irradiação diária
# --------------------------------------------------

# A irradiação diária é obtida diretamente da estação
# meteorológica, evitando contabilizar a mesma medição
# várias vezes na base integrada.
#
# O maior valor diário do contador acumulado representa
# a estimativa da irradiação recebida durante o dia.

df_irradiacao_diaria = (
    df_estacao.assign(
        DATA=df_estacao["DEVICETIME"].dt.normalize()
    )
    .groupby("DATA")
    .agg(
        irradiacao_estacao_wh_m2=(
            "SLOPEDAILYIRRADIATION",
            "max"
        )
    )
    .reset_index()
)

df_irradiacao_diaria["irradiacao_estacao_kwh_m2"] = (
    df_irradiacao_diaria["irradiacao_estacao_wh_m2"] / 1000
)

# --------------------------------------------------
# 3.6.4 - Integração com o resumo diário do SCADA
# --------------------------------------------------

# O resumo diário é utilizado como referência.
# O left join preserva todos os dias do SCADA,
# inclusive aqueles com possíveis estimativas ausentes.

df_validacao_scada = df_usina[
    [
        "DATA",
        "DAILYYIELDOFPLANT",
        "DAILYIRRADIATION",
        "PLANTPR"
    ]
].merge(
    df_energia_usina_diaria,
    on="DATA",
    how="left",
    validate="one_to_one"
).merge(
    df_irradiacao_diaria,
    on="DATA",
    how="left",
    validate="one_to_one"
).sort_values("DATA").reset_index(drop=True)

# Padronização das unidades para comparação.

df_validacao_scada["energia_scada_kwh"] = (
    df_validacao_scada["DAILYYIELDOFPLANT"] / 1000
)

df_validacao_scada["irradiacao_scada_kwh_m2"] = (
    df_validacao_scada["DAILYIRRADIATION"] / 1000
)

df_validacao_scada["pr_scada"] = (
    df_validacao_scada["PLANTPR"]
)

# --------------------------------------------------
# 3.6.5 - Cálculo do Performance Ratio diário
# --------------------------------------------------

# O PR diário é calculado pela razão entre a energia
# produzida e a energia teórica de referência.
#
# A energia teórica considera a capacidade instalada
# total e a irradiação acumulada no plano dos módulos.
# Não é utilizada a média aritmética dos PRs por intervalo,
# pois os intervalos possuem diferentes irradiâncias.

df_validacao_scada["energia_teorica_kwh"] = (
    potencia_instalada_total_kwp *
    df_validacao_scada["irradiacao_estacao_kwh_m2"]
)

denominador_pr_diario = (
    df_validacao_scada["energia_teorica_kwh"]
)

denominador_pr_diario = denominador_pr_diario.where(
    np.isfinite(denominador_pr_diario) &
    (denominador_pr_diario > 0)
)

df_validacao_scada["pr_contador"] = (
    df_validacao_scada["energia_contador_kwh"] /
    denominador_pr_diario
)

df_validacao_scada["pr_potencia"] = (
    df_validacao_scada["energia_potencia_kwh"] /
    denominador_pr_diario
)

# --------------------------------------------------
# 3.6.6 - Comparação dos resultados
# --------------------------------------------------

# As diferenças são calculadas no sentido:
# estimativa - referência SCADA.
#
# Para energia, o erro relativo é expresso em percentual.
# Para o PR, a diferença é expressa em pontos percentuais.

energia_scada_valida = (
    df_validacao_scada["energia_scada_kwh"].where(
        df_validacao_scada["energia_scada_kwh"] > 0
    )
)

for metodo in ["contador", "potencia"]:

    diferenca_energia = (
        df_validacao_scada[f"energia_{metodo}_kwh"] -
        df_validacao_scada["energia_scada_kwh"]
    )

    df_validacao_scada[f"diferenca_{metodo}_kwh"] = (
        diferenca_energia
    )

    df_validacao_scada[f"erro_{metodo}_percentual"] = (
        diferenca_energia / energia_scada_valida * 100
    )

    df_validacao_scada[f"diferenca_pr_{metodo}_pp"] = (
        (
            df_validacao_scada[f"pr_{metodo}"] -
            df_validacao_scada["pr_scada"]
        ) * 100
    )

df_validacao_scada["diferenca_irradiacao_kwh_m2"] = (
    df_validacao_scada["irradiacao_estacao_kwh_m2"] -
    df_validacao_scada["irradiacao_scada_kwh_m2"]
)

# Apresentação da comparação diária de energia.

print("\n--- COMPARAÇÃO DIÁRIA DE ENERGIA (kWh) ---")

print(
    df_validacao_scada[
        [
            "DATA",
            "energia_scada_kwh",
            "energia_contador_kwh",
            "energia_potencia_kwh",
            "erro_contador_percentual",
            "erro_potencia_percentual"
        ]
    ].to_string(
        index=False,
        float_format=lambda valor: f"{valor:.2f}"
    )
)

# Apresentação da comparação diária de PR.

print("\n--- COMPARAÇÃO DO PR DIÁRIO ---")

print(
    df_validacao_scada[
        [
            "DATA",
            "pr_scada",
            "pr_contador",
            "pr_potencia",
            "diferenca_pr_contador_pp",
            "diferenca_pr_potencia_pp"
        ]
    ].to_string(
        index=False,
        float_format=lambda valor: f"{valor:.4f}"
    )
)

# Consolidação das métricas de comparação.
# São utilizados somente pares com valores disponíveis,
# evitando comparar períodos diferentes.
#
# As diferenças e os erros de energia são expressos
# em kWh, enquanto os erros de PR são expressos
# em pontos percentuais (p.p.).

resultados_validacao_scada = []

for metodo in ["contador", "potencia"]:

    energia_comparacao = df_validacao_scada[
        [
            f"energia_{metodo}_kwh",
            "energia_scada_kwh"
        ]
    ].dropna()

    erro_energia = (
        energia_comparacao[f"energia_{metodo}_kwh"] -
        energia_comparacao["energia_scada_kwh"]
    )

    resultados_validacao_scada.append({
        "Indicador": "Energia mensal",
        "Metodo": metodo,
        "Unidade": "kWh",
        "Unidade do erro": "kWh",
        "Dias comparados": len(energia_comparacao),
        "SCADA": energia_comparacao["energia_scada_kwh"].sum(
            min_count=1
        ),
        "Calculado": energia_comparacao[
            f"energia_{metodo}_kwh"
        ].sum(min_count=1),
        "Diferenca": erro_energia.sum(min_count=1),
        "MAE diario": erro_energia.abs().mean()
    })

    pr_comparacao = df_validacao_scada[
        [
            f"pr_{metodo}",
            "pr_scada"
        ]
    ].dropna()

    erro_pr_pp = (
        pr_comparacao[f"pr_{metodo}"] -
        pr_comparacao["pr_scada"]
    ) * 100

    resultados_validacao_scada.append({
        "Indicador": "PR médio diário",
        "Metodo": metodo,
        "Unidade": "%",
        "Unidade do erro": "p.p.",
        "Dias comparados": len(pr_comparacao),
        "SCADA": pr_comparacao["pr_scada"].mean() * 100,
        "Calculado": pr_comparacao[f"pr_{metodo}"].mean() * 100,
        "Diferenca": erro_pr_pp.mean(),
        "MAE diario": erro_pr_pp.abs().mean()
    })

df_resumo_validacao_scada = pd.DataFrame(
    resultados_validacao_scada
)

print("\n--- RESUMO DA VALIDAÇÃO CONTRA O SCADA ---")

print(
    df_resumo_validacao_scada.round(4).to_string(index=False)
)

# Diagnóstico da cobertura das estimativas.

print("\n--- COBERTURA DA VALIDAÇÃO DIÁRIA ---")

print("Dias comparados:", len(df_validacao_scada))

print(
    "Dias com os 20 inversores registrados:",
    (
        df_validacao_scada["inversores_registrados"] ==
        QUANTIDADE_INVERSORES
    ).sum()
)

print(
    "Potências ausentes:",
    df_validacao_scada["potencias_ausentes"].sum()
)

print(
    "Diferença máxima absoluta de irradiação (kWh/m²):",
    df_validacao_scada["diferenca_irradiacao_kwh_m2"]
    .abs().max()
)

# Exportação das evidências para documentação.

df_validacao_scada.to_csv(
    TABLES_DIR / "fase_03_validacao_diaria_scada.csv",
    index=False,
    encoding=CSV_ENCODING,
    date_format="%Y-%m-%d"
)

df_resumo_validacao_scada.to_csv(
    TABLES_DIR / "fase_03_resumo_validacao_scada.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 3.6.7 - Investigação das lacunas de transmissão
# --------------------------------------------------

# A identificação de intervalos superiores a cinco
# minutos dentro do mesmo dia permite investigar
# divergências entre o contador acumulado de energia
# e a integração das leituras de potência.

df_lacunas = df_validacao_energia.sort_values(
    ["PSKEY", "DEVICETIME"]
).copy()

grupos_diarios = df_lacunas.groupby(["PSKEY", "DATA"])

df_lacunas["horario_anterior"] = (
    grupos_diarios["DEVICETIME"].shift()
)

df_lacunas["contador_anterior"] = (
    grupos_diarios["TODAYYIELD"].shift()
)

df_lacunas["intervalo_minutos"] = (
    (
        df_lacunas["DEVICETIME"] -
        df_lacunas["horario_anterior"]
    ).dt.total_seconds() / 60
)

# Identificação de lacunas internas na transmissão.

df_lacunas = df_lacunas.loc[
    df_lacunas["intervalo_minutos"] > INTERVALO_MINUTOS
].copy()

df_lacunas["intervalos_ausentes"] = (
    df_lacunas["intervalo_minutos"] / INTERVALO_MINUTOS - 1
).astype(int)

# A variação do contador entre as leituras permite
# verificar se houve geração durante a lacuna.

df_lacunas["energia_acumulada_kwh"] = (
    (
        df_lacunas["TODAYYIELD"] -
        df_lacunas["contador_anterior"]
    ) / 1000
)

# Desconsideração de eventuais diferenças negativas
# do contador, que não representam geração válida.

df_lacunas["energia_acumulada_kwh"] = (
    df_lacunas["energia_acumulada_kwh"].where(
        df_lacunas["energia_acumulada_kwh"] >= 0
    )
)

# Estimativa da energia não representada pela integração.
# A energia associada à leitura final do intervalo
# é descontada, pois já foi contabilizada na soma.

df_lacunas["energia_nao_capturada_kwh"] = (
    df_lacunas["energia_acumulada_kwh"] -
    df_lacunas["potencia_ativa_kw"] * intervalo_horas
)

# Consolidação das lacunas simultâneas entre equipamentos.

df_resumo_lacunas = (
    df_lacunas.groupby(
        ["DATA", "horario_anterior", "DEVICETIME"]
    )
    .agg(
        inversores_afetados=("PSKEY", "nunique"),
        intervalos_ausentes_por_inversor=(
            "intervalos_ausentes", "max"
        ),
        energia_nao_capturada_kwh=(
            "energia_nao_capturada_kwh",
            lambda valores: valores.sum(min_count=1)
        )
    )
    .reset_index()
    .rename(columns={
        "horario_anterior": "ultima_leitura_antes_lacuna",
        "DEVICETIME": "primeira_leitura_apos_lacuna"
    })
)

print("\n--- INVESTIGAÇÃO DAS LACUNAS DE TRANSMISSÃO ---")

print(
    df_resumo_lacunas.to_string(
        index=False,
        float_format=lambda valor: f"{valor:.4f}"
    )
)

# Exportação das evidências utilizadas para explicar
# as divergências na validação contra o SCADA.

df_resumo_lacunas.to_csv(
    TABLES_DIR / "fase_03_lacunas_transmissao_inversores.csv",
    index=False,
    encoding=CSV_ENCODING
)

# ==================================================
# 3.7 - VALIDAÇÃO FINAL E EXPORTAÇÃO DA BASE INTEGRADA
# ==================================================

# Reutilização da função de validação desenvolvida
# na seção 3.1 para verificar a integridade da base.

validar_base(
    df_integrado,
    "Base integrada",
    "DEVICETIME",
    ["PSKEY", "DEVICETIME"]
)

# Verificação da preservação das chaves originais.
# A comparação garante que nenhum registro tenha sido
# perdido, substituído ou multiplicado na integração.

chaves = ["DEVICETIME", "PSKEY"]

chaves_preservadas = (
    df_integrado[chaves]
    .sort_values(chaves)
    .reset_index(drop=True)
    .equals(
        df_inversores[chaves]
        .sort_values(chaves)
        .reset_index(drop=True)
    )
)

# Verificação dos cinco atributos obrigatórios.

atributos_obrigatorios = [
    "potencia_instalada_kwp",
    "potencia_ativa_kw",
    "pr_intervalo",
    "baixa_performance",
    "hora_decimal"
]

atributos_presentes = all(
    atributo in df_integrado.columns
    for atributo in atributos_obrigatorios
)

# A potência instalada deve ser positiva, finita
# e constante para cada inversor.

capacidade_valida = (
    np.isfinite(df_integrado["potencia_instalada_kwp"]).all()
    and (df_integrado["potencia_instalada_kwp"] > 0).all()
    and df_integrado.groupby("PSKEY")[
        "potencia_instalada_kwp"
    ].nunique().eq(1).all()
)

# O PR deve existir somente nos intervalos elegíveis.
# Valores superiores a 1 são preservados para análise.

pr_calculado = df_integrado["pr_intervalo"].notna()

pr_valido = (
    not np.isinf(df_integrado["pr_intervalo"]).any()
    and not (df_integrado["pr_intervalo"] < 0).any()
    and pr_calculado.equals(mascara_pr_valido)
)

# A variável-alvo deve apresentar valores binários
# somente nos registros que possuem PR calculado.

alvo_valido = (
    df_integrado["baixa_performance"].dropna().isin([0, 1]).all()
    and df_integrado["baixa_performance"].notna().equals(
        pr_calculado
    )
    and (
        df_integrado.loc[
            pr_calculado, "baixa_performance"
        ].astype("int8")
        ==
        (
            df_integrado.loc[
                pr_calculado, "pr_intervalo"
            ] < LIMIAR_PR_BAIXA_PERFORMANCE
        ).astype("int8")
    ).all()
)

# Consolidação das validações finais.

verificacoes_finais = {
    "Registros preservados": (
        len(df_integrado) == len(df_inversores)
    ),
    "Chaves originais preservadas": chaves_preservadas,
    "Chaves nulas inexistentes": (
        not df_integrado[chaves].isna().any().any()
    ),
    "Duplicatas inexistentes": (
        not df_integrado.duplicated(subset=chaves).any()
    ),
    "Ordem cronológica preservada": (
        df_integrado["DEVICETIME"].is_monotonic_increasing
    ),
    "Quantidade correta de inversores": (
        df_integrado["PSKEY"].nunique() == QUANTIDADE_INVERSORES
    ),
    "Atributos obrigatórios presentes": atributos_presentes,
    "Capacidade instalada válida": capacidade_valida,
    "Performance Ratio válido": pr_valido,
    "Variável-alvo consistente": alvo_valido,
    "Hora decimal válida": (
        df_integrado["hora_decimal"]
        .between(0, 24, inclusive="left")
        .all()
    )
}

print("\n--- VALIDAÇÃO FINAL DA BASE INTEGRADA ---")

for verificacao, resultado in verificacoes_finais.items():
    print(f"{verificacao}: {resultado}")

# A exportação é interrompida caso alguma verificação
# de consistência não seja atendida.

if not all(verificacoes_finais.values()):

    falhas = [
        verificacao
        for verificacao, resultado in verificacoes_finais.items()
        if not resultado
    ]

    raise ValueError(f"Falhas na validação final: {falhas}")

# Registro das dimensões e da cobertura dos indicadores.

df_validacao_final = pd.DataFrame([{
    "Registros": len(df_integrado),
    "Colunas": df_integrado.shape[1],
    "Inversores": df_integrado["PSKEY"].nunique(),
    "Capacidade instalada (kWp)": potencia_instalada_total_kwp,
    "Registros sem meteorologia": registros_sem_correspondencia,
    "PR calculado": pr_calculado.sum(),
    "PR ausente": (~pr_calculado).sum(),
    "Performance normal": (
        df_integrado["baixa_performance"] == 0
    ).sum(),
    "Baixa performance": (
        df_integrado["baixa_performance"] == 1
    ).sum(),
    "Registros sem classificação": (
        df_integrado["baixa_performance"].isna().sum()
    ),
    "Valores ausentes": df_integrado.isna().sum().sum(),
    **verificacoes_finais
}])

print("\n--- RESUMO FINAL DA BASE INTEGRADA ---")

print(
    df_validacao_final.T.to_string(header=False)
)

# Exportação das evidências da validação final.

df_validacao_final.to_csv(
    TABLES_DIR / "fase_03_validacao_final.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 3.7.1 - Exportação da base integrada
# --------------------------------------------------

# A base completa é exportada sem excluir registros
# com PR ausente ou sem classificação.
#
# Os filtros específicos serão aplicados nas próximas
# fases, de acordo com o objetivo de cada análise.

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

arquivo_integrado = (
    PROCESSED_DIR / "base_integrada_5min.csv"
)

df_integrado.to_csv(
    arquivo_integrado,
    index=False,
    encoding=CSV_ENCODING,
    date_format="%Y-%m-%d %H:%M:%S"
)

print("\n--- EXPORTAÇÃO DA BASE INTEGRADA ---")
print("Arquivo exportado:", arquivo_integrado.name)
print("Dimensões:", df_integrado.shape)

# ==================================================
# FINALIZAÇÃO DA FASE 3
# ==================================================

# Cálculo do tempo total de execução.

tempo_total = perf_counter() - inicio_execucao
minutos, segundos = divmod(tempo_total, 60)

# Contagem dos arquivos disponíveis no projeto,
# incluindo aqueles gerados pelas fases anteriores.

total_figuras = len(list(FIGURES_DIR.glob("*.png")))
total_tabelas = len(list(TABLES_DIR.glob("*.csv")))
total_bases_processadas = len(
    list(PROCESSED_DIR.glob("*.csv"))
)

print("\n" + "=" * 60)
print("FASE 3 - INTEGRAÇÃO E FEATURE ENGINEERING FINALIZADA")
print("=" * 60)

print("\nExecução concluída com sucesso!")
print("Bases carregadas:", 3)
print("Registros integrados:", len(df_integrado))
print("Atributos obrigatórios criados:", len(atributos_obrigatorios))

print("Figuras disponíveis no projeto:", total_figuras)
print("Tabelas disponíveis no projeto:", total_tabelas)
print("Bases processadas disponíveis:", total_bases_processadas)

print(
    f"Tempo total de execução: "
    f"{int(minutos)} min e {segundos:.2f} s"
)

print("\nDiretórios de saída:")
print("Figuras:", FIGURES_DIR)
print("Tabelas:", TABLES_DIR)
print("Dados processados:", PROCESSED_DIR)