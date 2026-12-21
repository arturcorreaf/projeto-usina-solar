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
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    CSV_ENCODING,
    DATA_INICIO,
    DATA_FIM,
    QUANTIDADE_INVERSORES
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