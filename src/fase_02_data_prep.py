# ==================================================
# FASE 2 - TRATAMENTO E LIMPEZA DOS DADOS (DATA PREP)
# ==================================================
#
# Objetivo:
# Tratar as inconsistências identificadas durante a EDA,
# garantindo a qualidade dos dados para as etapas de
# integração, análise de performance e Machine Learning.

import pandas as pd

from config import (
    RAW_DIR,
    PROCESSED_DIR,
    CODIGO_ERRO,
    TEMPERATURA_INVALIDA,
    INTERVALO_MINUTOS,
    LIMIAR_IRRADIANCIA_WM2
)

# ==================================================
# 2.1 - CARREGAMENTO DAS BASES DE DADOS
# ==================================================

# Reutilização das configurações de leitura identificadas
# e validadas durante a análise exploratória.

opcoes_csv = {
    "sep": ",",
    "decimal": ".",
    "skipinitialspace": True,
    "na_values": ["", " "]
}

df_inversores = pd.read_csv(
    RAW_DIR / "inversores_5min_out2026.csv",
    **opcoes_csv # Desempacota as configurações de leitura como argumentos da função.
)

# Desconsidera a linha textual de encerramento
# identificada no arquivo da estação meteorológica.

df_estacao = pd.read_csv(
    RAW_DIR / "estacao_meteorologica_5min_out2026.csv",
    skipfooter=1,
    engine="python",
    **opcoes_csv
)

df_usina = pd.read_csv(
    RAW_DIR / "usina_diario_out2026.csv",
    **opcoes_csv
)

# Verificação das dimensões iniciais das bases.

print("\n--- CARREGAMENTO DAS BASES ---")

print("Inversores:", df_inversores.shape)
print("Estação meteorológica:", df_estacao.shape)
print("Resumo diário da usina:", df_usina.shape)

# ==================================================
# 2.2 - REMOÇÃO DE COLUNAS SEM INFORMAÇÃO
# ==================================================

# Colunas completamente vazias não fornecem informação.
# Colunas constantes não permitem distinguir observações
# e não contribuem para a análise de variabilidade.
#
# Os identificadores constantes serão removidos, pois
# o projeto analisa uma única usina e estação meteorológica.
# O PSKEY dos inversores será preservado por identificar
# individualmente cada equipamento.


def remover_colunas_sem_informacao(df, nome):

    colunas_vazias = df.columns[
        df.isna().all()
    ].tolist()

    colunas_constantes = df.columns[
        (df.nunique(dropna=False) == 1) &
        (~df.isna().all())
    ].tolist()

    colunas_removidas = (
        colunas_vazias + colunas_constantes
    )

    print(f"\n--- REMOÇÃO DE COLUNAS: {nome} ---")

    print("Colunas vazias:", colunas_vazias)
    print("Colunas constantes:", colunas_constantes)
    print("Total de colunas removidas:", len(colunas_removidas))

    df = df.drop(columns=colunas_removidas)

    print("Dimensões após remoção:", df.shape)

    return df


df_inversores = remover_colunas_sem_informacao(
    df_inversores, "Inversores"
)

df_estacao = remover_colunas_sem_informacao(
    df_estacao, "Estação meteorológica"
)

df_usina = remover_colunas_sem_informacao(
    df_usina, "Resumo diário da usina"
)

# --------------------------------------------------
# 2.2.2 - Tratamento da coluna PRADIATIONH
# --------------------------------------------------

# A variável apresenta variabilidade, mas não possui
# definição conhecida no dicionário de dados do projeto.
# Como não é necessária para os cálculos previstos e
# não podemos justificar sua interpretação física,
# será removida da base tratada e preservada no CSV original.

df_usina = df_usina.drop(columns=["PRADIATIONH"])

print("\n--- TRATAMENTO DA COLUNA PRADIATIONH ---")
print("Coluna removida da base diária.")
print("Dimensões após remoção:", df_usina.shape)

# ==================================================
# 2.3 - CONVERSÃO DAS DATAS E ORDENAÇÃO CRONOLÓGICA
# ==================================================

# Conversão explícita dos formatos identificados na EDA.
# O parâmetro errors="raise" interrompe a execução caso
# seja encontrada uma data com formato incompatível.

df_inversores["DEVICETIME"] = pd.to_datetime(
    df_inversores["DEVICETIME"],
    format="%Y-%m-%d %H:%M:%S",
    errors="raise"
)

df_estacao["DEVICETIME"] = pd.to_datetime(
    df_estacao["DEVICETIME"],
    format="%Y-%m-%d %H:%M:%S",
    errors="raise"
)

df_usina["DATA"] = pd.to_datetime(
    df_usina["DATA"],
    format="%d/%m/%Y",
    errors="raise"
)

# Ordenação cronológica crescente.
# Nos inversores, utilizamos PSKEY como critério secundário
# para organizar os equipamentos dentro de cada horário.
# O índice é redefinido após a ordenação.

df_inversores = df_inversores.sort_values(
    ["DEVICETIME", "PSKEY"]
).reset_index(drop=True)

df_estacao = df_estacao.sort_values(
    "DEVICETIME"
).reset_index(drop=True)

df_usina = df_usina.sort_values(
    "DATA"
).reset_index(drop=True)

# Validação da conversão e da ordenação das datas.

bases_temporais = [
    ("Inversores", df_inversores, "DEVICETIME"),
    ("Estação meteorológica", df_estacao, "DEVICETIME"),
    ("Resumo diário da usina", df_usina, "DATA")
]

for nome, df, coluna in bases_temporais:

    print(f"\n--- VALIDAÇÃO TEMPORAL: {nome} ---")

    print("Tipo da coluna:", df[coluna].dtype)
    print("Primeira data:", df[coluna].min())
    print("Última data:", df[coluna].max())
    print("Datas ausentes:", df[coluna].isna().sum())

    print(
        "Ordem cronológica crescente:",
        df[coluna].is_monotonic_increasing
    )

    print("Dimensões:", df.shape)

# ==================================================
# 2.4 - REMOÇÃO DE DUPLICIDADES
# ==================================================

# A EDA identificou apenas duplicatas exatas,
# sem registros conflitantes para a mesma chave.
#
# A remoção evita que medições repetidas distorçam
# as estatísticas e os cálculos de geração energética.
#
# Após a remoção, é verificado a unicidade das chaves
# para garantir a integridade das bases.


def remover_duplicidades(df, nome, chaves):

    registros_antes = len(df)

    df = df.drop_duplicates().reset_index(drop=True)

    registros_depois = len(df)

    duplicatas_removidas = registros_antes - registros_depois

    chaves_repetidas = df.duplicated(
        subset=chaves
    ).sum()

    print(f"\n--- REMOÇÃO DE DUPLICIDADES: {nome} ---")

    print("Registros antes:", registros_antes)
    print("Duplicatas removidas:", duplicatas_removidas)
    print("Registros depois:", registros_depois)
    print("Chaves de identificação:", chaves)
    print("Registros excedentes por chave:", chaves_repetidas)
    print("Dimensões finais:", df.shape)

    # Registros com a mesma chave e valores diferentes
    # exigem investigação antes de serem removidos.

    if chaves_repetidas > 0:
        raise ValueError(
            f"Foram encontrados registros conflitantes em {nome}."
        )

    return df


df_inversores = remover_duplicidades(
    df_inversores,
    "Inversores",
    ["PSKEY", "DEVICETIME"]
)

df_estacao = remover_duplicidades(
    df_estacao,
    "Estação meteorológica",
    ["DEVICETIME"]
)

df_usina = remover_duplicidades(
    df_usina,
    "Resumo diário da usina",
    ["DATA"]
)

# ==================================================
# 2.5 - TRATAMENTO DE LEITURAS INVÁLIDAS
# ==================================================

# --------------------------------------------------
# 2.5.1 - Códigos de erro e valores impossíveis
# --------------------------------------------------

# O valor 2147483647 corresponde ao maior número inteiro
# sinalizado de 32 bits e é incompatível com a potência
# nominal dos inversores.
#
# A temperatura de 3276.7 °C é fisicamente incompatível
# com a operação da usina e pode representar um código
# sentinela de 16 bits escalonado.
#
# Essas ocorrências são substituídas por NaN, preservando
# as demais informações presentes em cada registro.
# O tratamento dos nulos será realizado posteriormente.


def neutralizar_valor_invalido(df, coluna, valor_invalido):

    nulos_antes = df[coluna].isna().sum()

    mascara = df[coluna] == valor_invalido

    ocorrencias = mascara.sum()

    df[coluna] = df[coluna].mask(mascara)

    nulos_depois = df[coluna].isna().sum()

    print(f"\nVariável: {coluna}")
    print("Valor inválido:", valor_invalido)
    print("Ocorrências neutralizadas:", ocorrencias)
    print("Nulos antes:", nulos_antes)
    print("Nulos depois:", nulos_depois)

    print(
        "Ocorrências restantes:",
        (df[coluna] == valor_invalido).sum()
    )


print("\n--- TRATAMENTO DE VALORES INVÁLIDOS ---")

neutralizar_valor_invalido(
    df_inversores,
    "TOTALACTIVEPOWER",
    CODIGO_ERRO
)

neutralizar_valor_invalido(
    df_inversores,
    "INTERNALAIRTEMPERATURE",
    TEMPERATURA_INVALIDA
)

neutralizar_valor_invalido(
    df_estacao,
    "AMBIENTTEMPERATURE",
    TEMPERATURA_INVALIDA
)

# --------------------------------------------------
# 2.5.2 - Investigação da irradiância noturna
# --------------------------------------------------

# Utilizamos uma janela noturna conservadora para investigar
# possíveis desvios residuais nas medições de irradiância,
# evitando os períodos de transição entre dia e noite.

horas = df_estacao["DEVICETIME"].dt.hour

mascara_noturna = (
    (horas >= 21) |
    (horas < 5)
)

colunas_irradiancia = [
    "TRANSIENTHORIZONTALIRRADIATION",
    "SLOPETRANSIENTIRRADIATION"
]

irradiancia_noturna = df_estacao.loc[
    mascara_noturna,
    colunas_irradiancia
]

print("\n--- DIAGNÓSTICO DA IRRADIÂNCIA NOTURNA ---")

print("Quantidade de registros:", len(irradiancia_noturna))

print("\nEstatísticas das leituras noturnas:")
print(irradiancia_noturna.describe().T.round(4).to_string())

print("\nLeituras positivas:")
print((irradiancia_noturna > 0).sum())

print("\nLeituras negativas:")
print((irradiancia_noturna < 0).sum())

print("\nLeituras superiores a 10 W/m²:")
print((irradiancia_noturna > 10).sum())

# Correção do desvio residual dos sensores na janela noturna.
# As leituras apresentaram valores positivos de baixa magnitude,
# incompatíveis com irradiância solar significativa à noite.
#
# Substituímos apenas os valores não nulos por zero.
# As medições fora da janela analisada serão preservadas.

print("\n--- TRATAMENTO DA IRRADIÂNCIA NOTURNA ---")

for coluna in colunas_irradiancia:

    mascara_correcao = (
        mascara_noturna &
        df_estacao[coluna].notna() &
        (df_estacao[coluna] != 0)
    )

    quantidade_corrigida = mascara_correcao.sum()

    df_estacao.loc[mascara_correcao, coluna] = 0.0

    print(f"\nVariável: {coluna}")
    print("Leituras corrigidas:", quantidade_corrigida)

    print(
        "Leituras positivas restantes na janela noturna:",
        (df_estacao.loc[mascara_noturna, coluna] > 0).sum()
    )

    print(
        "Leituras ausentes na janela noturna:",
        df_estacao.loc[mascara_noturna, coluna].isna().sum()
    )

# --------------------------------------------------
# 2.5.3 - Investigação de sensores travados
# --------------------------------------------------

# Sequências prolongadas de valores idênticos podem
# indicar falhas de sensores ou condições operacionais reais.
#
# São utilizadas 12 leituras consecutivas como critério
# exploratório, sem modificar os dados automaticamente.

MIN_LEITURAS_REPETIDAS = 12


def investigar_repeticoes(df, coluna, ignorar_noite=False):

    dados = df[["DEVICETIME", coluna]].copy()

    # Desconsidera os zeros introduzidos pela correção noturna.

    if ignorar_noite:

        horas = dados["DEVICETIME"].dt.hour

        dados.loc[
            (horas >= 21) | (horas < 5),
            coluna
        ] = float("nan")

    valores = dados[coluna]

    # Uma sequência continua somente quando o valor
    # é idêntico ao anterior e o intervalo é de 5 minutos.

    continuidade = (
        valores.notna() &
        valores.shift().notna() &
        valores.eq(valores.shift()) &
        dados["DEVICETIME"].diff().eq(
            pd.Timedelta(minutes=INTERVALO_MINUTOS)
        )
    )

    grupos = (~continuidade).cumsum()

    sequencias = dados.groupby(grupos).agg(
        inicio=("DEVICETIME", "first"),
        fim=("DEVICETIME", "last"),
        valor=(coluna, "first"),
        leituras=(coluna, "count")
    )

    return sequencias[
        sequencias["leituras"] >= MIN_LEITURAS_REPETIDAS
    ].copy()

variaveis_estacao = [
    "TRANSIENTHORIZONTALIRRADIATION",
    "SLOPETRANSIENTIRRADIATION",
    "AMBIENTTEMPERATURE",
    "TEMPPVMODULE",
    "WINDSPEED"
]

resultados_repeticoes = []

for coluna in variaveis_estacao:

    sequencias = investigar_repeticoes(
        df_estacao,
        coluna,
        ignorar_noite=coluna in colunas_irradiancia
    )

    sequencias["equipamento"] = "Estacao meteorologica"
    sequencias["variavel"] = coluna

    resultados_repeticoes.append(sequencias)

variaveis_inversores = [
    "INTERNALAIRTEMPERATURE",
    "MPPT1VOLTAGE",
    "MPPT1CURRENT",
    "TOTALDCPOWER",
    "TOTALACTIVEPOWER",
    "ARRAYINSULATIONRESISTANCE",
    "BUSVOLTAGE"
]

for pskey, dados_inversor in df_inversores.groupby("PSKEY"):

    for coluna in variaveis_inversores:

        sequencias = investigar_repeticoes(
            dados_inversor,
            coluna
        )

        sequencias["equipamento"] = pskey
        sequencias["variavel"] = coluna

        resultados_repeticoes.append(sequencias)
    
df_repeticoes = pd.concat(
    resultados_repeticoes,
    ignore_index=True
)

print("\n--- DIAGNÓSTICO DE SENSORES TRAVADOS ---")

print("Total de sequências repetidas:", len(df_repeticoes))

print("\nQuantidade de sequências por variável:")

print(
    df_repeticoes.groupby("variavel").size()
)

print("\n20 maiores sequências identificadas:")

print(
    df_repeticoes.sort_values(
        "leituras",
        ascending=False
    ).head(20).to_string(index=False)
)

# Verificação da variabilidade da resistência de isolamento.
# Permite identificar se os valores permanecem constantes
# durante todo o mês ou variam entre diferentes períodos.

print("\n--- VARIABILIDADE DA RESISTÊNCIA DE ISOLAMENTO ---")

print(
    df_inversores.groupby("PSKEY")[
        "ARRAYINSULATIONRESISTANCE"
    ].agg(["nunique", "min", "max"]).to_string()
)


# Identificação dos valores mais frequentes nas
# sequências repetidas de potência.

print("\n--- SEQUÊNCIAS REPETIDAS DE POTÊNCIA ---")

repeticoes_potencia = df_repeticoes[
    df_repeticoes["variavel"].isin([
        "TOTALACTIVEPOWER",
        "TOTALDCPOWER"
    ])
]

resumo_repeticoes_potencia = (
    repeticoes_potencia.groupby(["variavel", "valor"])
    .agg(
        sequencias=("leituras", "size"),
        maior_sequencia=("leituras", "max")
    )
    .sort_values("sequencias", ascending=False)
)

print(resumo_repeticoes_potencia.head(20).to_string())


# Investigação das sequências de tensão e corrente.

print("\n--- SEQUÊNCIAS REPETIDAS DE TENSÃO E CORRENTE ---")

repeticoes_eletricas = df_repeticoes[
    df_repeticoes["variavel"].isin([
        "MPPT1CURRENT",
        "MPPT1VOLTAGE",
        "BUSVOLTAGE"
    ])
]

print(
    repeticoes_eletricas.sort_values(
        "leituras",
        ascending=False
    ).to_string(index=False)
)

# Cruzamento exploratório para verificar a coerência das
# sequências repetidas com outras grandezas físicas.
#
# A integração definitiva será realizada na Fase 3.
# Nenhuma base original será modificada neste diagnóstico.

diagnostico_repeticoes = df_inversores[
    [
        "PSKEY",
        "DEVICETIME",
        "MPPT1CURRENT",
        "TOTALDCPOWER",
        "TOTALACTIVEPOWER"
    ]
].merge(
    df_estacao[
        ["DEVICETIME", "SLOPETRANSIENTIRRADIATION"]
    ],
    on="DEVICETIME",
    how="left",
    validate="many_to_one"
)

# Verificação da coerência entre corrente e potência zeradas.

corrente_zero = diagnostico_repeticoes[
    "MPPT1CURRENT"
] == 0

potencia_zero = (
    (diagnostico_repeticoes["TOTALACTIVEPOWER"] == 0) &
    (diagnostico_repeticoes["TOTALDCPOWER"] == 0)
)

irradiancia_suficiente = (
    diagnostico_repeticoes["SLOPETRANSIENTIRRADIATION"]
    >= LIMIAR_IRRADIANCIA_WM2
)

print("\n--- COERÊNCIA DAS LEITURAS ZERADAS ---")

print("Leituras de corrente zerada:", corrente_zero.sum())

print(
    "Corrente e potências simultaneamente zeradas:",
    (corrente_zero & potencia_zero).sum()
)

print(
    "Corrente e potências zeradas com irradiância >= 200 W/m²:",
    (
        corrente_zero &
        potencia_zero &
        irradiancia_suficiente
    ).sum()
)

# Investigação da concentração simultânea de medições
# de potência ativa exatamente iguais a 60 kW.

limitacao_60kw = diagnostico_repeticoes[
    diagnostico_repeticoes["TOTALACTIVEPOWER"] == 60000
]

simultaneidade_60kw = (
    limitacao_60kw.groupby("DEVICETIME")["PSKEY"]
    .nunique()
    .sort_values(ascending=False)
)

print("\n--- SIMULTANEIDADE DA POTÊNCIA DE 60 kW ---")

print(
    simultaneidade_60kw.head(10).to_string()
)