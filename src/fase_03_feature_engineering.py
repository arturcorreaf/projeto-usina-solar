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