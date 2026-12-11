from pathlib import Path

import pandas as pd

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