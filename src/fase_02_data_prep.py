# ==================================================
# FASE 2 - TRATAMENTO E LIMPEZA DOS DADOS (DATA PREP)
# ==================================================
#
# Objetivo:
# Tratar as inconsistências identificadas durante a EDA,
# garantindo a qualidade dos dados para as etapas de
# integração, análise de performance e Machine Learning.

from time import perf_counter
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import (
    RAW_DIR,
    PROCESSED_DIR,
    CODIGO_ERRO,
    TEMPERATURA_INVALIDA,
    INTERVALO_MINUTOS,
    LIMIAR_IRRADIANCIA_WM2,
    POTENCIA_NOMINAL_INVERSOR_KW,
    FIGURES_DIR,
    TABLES_DIR,
    FIGURE_DPI,
    EXIBIR_FIGURAS,
    CSV_ENCODING,
    HORA_INICIO_NOTURNO,
    HORA_FIM_NOTURNO,
    LIMIAR_BAIXA_IRRADIANCIA_WM2,
    MIN_LEITURAS_REPETIDAS,
    LIMITE_INTERPOLACAO_TEMPERATURA,
    LIMITE_INTERPOLACAO_VENTO,
    POTENCIA_ESTIMADA_ARREDONDADA_W,
    FATOR_IQR,
    LIMIAR_PICO_IRRADIANCIA_WM2,
    FATOR_DISCREPANCIA_PICO,
    DATA_INICIO,
    DATA_FIM,
    QUANTIDADE_INVERSORES,
)

# Registro do instante inicial da execução.
inicio_execucao = perf_counter()

# Os diretórios são criados antes das primeiras exportações.
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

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
    **opcoes_csv  # Desempacotamento das opções como argumentos da função.
)

# Desconsideração da linha textual de encerramento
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

# --------------------------------------------------
# 2.2.1 - Remoção de colunas vazias e constantes
# --------------------------------------------------

# Colunas completamente vazias não fornecem informação.
# Colunas constantes não permitem distinguir observações
# e não contribuem para a análise de variabilidade.
#
# Os identificadores constantes serão removidos, pois
# o projeto analisa uma única usina e estação meteorológica.
# O PSKEY dos inversores será preservado por identificar
# individualmente cada equipamento.


# Lista de evidências preenchida durante a remoção das colunas.
resultados_colunas_removidas = []


def remover_colunas_sem_informacao(df, nome, resultados):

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

    # Registro das colunas e dos critérios antes da remoção.
    for coluna in colunas_vazias:
        resultados.append({
            "Base": nome,
            "Coluna": coluna,
            "Classificação": "Completamente vazia",
            "Justificativa": "Ausência de informação em todos os registros"
        })

    for coluna in colunas_constantes:
        resultados.append({
            "Base": nome,
            "Coluna": coluna,
            "Classificação": "Constante sem nulos",
            "Justificativa": "Sem variabilidade neste conjunto de dados"
        })

    df = df.drop(columns=colunas_removidas)

    print("Dimensões após remoção:", df.shape)

    return df


df_inversores = remover_colunas_sem_informacao(
    df_inversores, "Inversores", resultados_colunas_removidas
)

df_estacao = remover_colunas_sem_informacao(
    df_estacao, "Estação meteorológica", resultados_colunas_removidas
)

df_usina = remover_colunas_sem_informacao(
    df_usina, "Resumo diário da usina", resultados_colunas_removidas
)

# --------------------------------------------------
# 2.2.2 - Tratamento da coluna PRADIATIONH
# --------------------------------------------------

# A variável apresenta variabilidade, mas não possui
# definição conhecida no dicionário de dados do projeto.
# Como não é necessária para os cálculos previstos e
# sua interpretação física não pôde ser justificada,
# a coluna foi removida da base tratada e
# preservada no CSV original.

resultados_colunas_removidas.append({
    "Base": "Resumo diário da usina",
    "Coluna": "PRADIATIONH",
    "Classificação": "Sem definição documentada",
    "Justificativa": "Interpretação física não estabelecida; não necessária aos cálculos previstos"
})

df_usina = df_usina.drop(columns=["PRADIATIONH"])

print("\n--- TRATAMENTO DA COLUNA PRADIATIONH ---")
print("Coluna removida da base diária.")
print("Dimensões após remoção:", df_usina.shape)

# Exportação da relação de colunas efetivamente removidas.
df_colunas_removidas = pd.DataFrame(resultados_colunas_removidas)

df_colunas_removidas.to_csv(
    TABLES_DIR / "fase_02_colunas_removidas.csv",
    index=False,
    encoding=CSV_ENCODING
)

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
# Nos inversores, foi utilizado PSKEY como critério secundário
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

    if df[coluna].isna().any():
        raise ValueError(f"Datas ausentes em {nome}.")

    if not df[coluna].is_monotonic_increasing:
        raise ValueError(f"Ordem cronológica inválida em {nome}.")

# ==================================================
# 2.4 - REMOÇÃO DE DUPLICIDADES
# ==================================================

# A EDA identificou apenas duplicatas exatas,
# sem registros conflitantes para a mesma chave.
#
# A remoção evita que medições repetidas distorçam
# as estatísticas e os cálculos de geração energética.
#
# Após a remoção, é verificada a unicidade das chaves
# para garantir a integridade das bases.


def remover_duplicidades(df, nome, chaves):

    if df[chaves].isna().any().any():
        raise ValueError(f"Chaves de identificação ausentes em {nome}.")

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

# Armazenamento da quantidade de registros após a remoção
# de duplicidades para validação ao final da preparação.

registros_apos_deduplicacao = {
    "Inversores": len(df_inversores),
    "Estação meteorológica": len(df_estacao),
    "Resumo diário da usina": len(df_usina)
}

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

# Foi adotada uma janela noturna conservadora para investigar
# possíveis desvios residuais nas medições de irradiância,
# evitando os períodos de transição entre dia e noite.

horas = df_estacao["DEVICETIME"].dt.hour

mascara_noturna = (
    (horas >= HORA_INICIO_NOTURNO) |
    (horas < HORA_FIM_NOTURNO)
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

print(f"\nLeituras superiores a {LIMIAR_BAIXA_IRRADIANCIA_WM2} W/m²:")
print((irradiancia_noturna > LIMIAR_BAIXA_IRRADIANCIA_WM2).sum())

# Valores de magnitude elevada não devem ser corrigidos
# automaticamente como um simples desvio residual noturno.
if (irradiancia_noturna.abs() > LIMIAR_BAIXA_IRRADIANCIA_WM2).any().any():
    raise ValueError(
        "Irradiância inesperada na janela noturna. "
        "Investigue as leituras antes da correção."
    )

# Correção do desvio residual dos sensores na janela noturna.
# Na base analisada, foram identificadas apenas leituras
# positivas de baixa magnitude.
#
# Após a validação do limite de magnitude, são corrigidas
# para zero as leituras não nulas e diferentes de zero,
# sejam elas positivas ou negativas.
#
# As medições fora da janela analisada são preservadas.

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
# Foram utilizadas 12 leituras consecutivas como critério
# exploratório, sem modificar os dados automaticamente.

def investigar_repeticoes(df, coluna, ignorar_noite=False):

    dados = df[["DEVICETIME", coluna]].copy()

    # Exclusão da janela noturna deste diagnóstico,
    # evitando sequências produzidas pela correção.

    if ignorar_noite:

        horas = dados["DEVICETIME"].dt.hour

        dados.loc[
            (horas >= HORA_INICIO_NOTURNO) | (horas < HORA_FIM_NOTURNO),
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

    sequencias["equipamento"] = "Estação meteorológica"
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

# O detalhamento completo das sequências é exportado,
# mantendo no terminal somente o resumo por variável.
df_repeticoes.sort_values(
    "leituras", ascending=False
).to_csv(
    TABLES_DIR / "fase_02_diagnostico_sensores_travados.csv",
    index=False,
    encoding=CSV_ENCODING
)

print("Maior sequência (leituras):", df_repeticoes["leituras"].max())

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
    repeticoes_eletricas.groupby("variavel")["leituras"]
    .agg(sequencias="size", maior_sequencia="max")
    .to_string()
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

# Consolidação dos indicadores calculados para o terminal
# e para a tabela de evidências, antes das imputações.
df_coerencia_leituras_zeradas = pd.DataFrame({
    "Indicador": [
        "Leituras de corrente zerada",
        "Corrente e potências simultaneamente zeradas",
        f"Corrente e potências zeradas com irradiância >= {LIMIAR_IRRADIANCIA_WM2} W/m²"
    ],
    "Quantidade": [
        corrente_zero.sum(),
        (corrente_zero & potencia_zero).sum(),
        (corrente_zero & potencia_zero & irradiancia_suficiente).sum()
    ]
})

print("\n--- COERÊNCIA DAS LEITURAS ZERADAS ---")

for indicador, quantidade in df_coerencia_leituras_zeradas.itertuples(index=False, name=None):
    print(f"{indicador}: {quantidade}")

df_coerencia_leituras_zeradas.to_csv(
    TABLES_DIR / "fase_02_coerencia_leituras_zeradas.csv",
    index=False,
    encoding=CSV_ENCODING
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

# Decisão sobre as sequências de valores repetidos:
#
# Foram identificadas 1060 sequências com pelo menos
# 12 leituras consecutivas iguais.
#
# A resistência de isolamento permaneceu constante em
# 19 dos 20 inversores. Entretanto, não existem evidências
# suficientes para confirmar falha de medição.
#
# As sequências de potência ativa em 125 kW são compatíveis
# com a limitação pela potência nominal dos inversores
# (clipping).
#
# A operação simultânea dos 20 inversores em 60 kW
# indica uma possível limitação sistêmica da geração.
#
# Das 803 leituras de corrente zerada, 798 apresentaram
# também potência ativa e DC zeradas. Em 514 dessas
# ocorrências, a irradiância era igual ou superior a 200 W/m².
#
# A coerência entre as variáveis sugere eventos operacionais
# que deverão ser investigados nas próximas fases.
#
# Portanto, nenhuma leitura será removida ou substituída
# exclusivamente por apresentar valores repetidos.
# A remoção poderia ocultar eventos reais de perda de geração.

# ==================================================
# 2.6 - TRATAMENTO DOS VALORES AUSENTES
# ==================================================

# --------------------------------------------------
# 2.6.1 - Diagnóstico dos valores ausentes
# --------------------------------------------------

# O diagnóstico é realizado novamente após a remoção
# de duplicidades e a neutralização dos valores inválidos.
# São exibidas somente as colunas com valores ausentes,
# permitindo definir uma estratégia para cada variável.

tabelas = {
    "Inversores": df_inversores,
    "Estação meteorológica": df_estacao,
    "Resumo diário da usina": df_usina
}

# Armazenamento da quantidade inicial de valores ausentes
# para comparação com os resultados após os tratamentos.

nulos_iniciais = {
    nome: df.isna().sum()
    for nome, df in tabelas.items()
}

for nome, df in tabelas.items():

    resumo_nulos = pd.DataFrame({
        "Quantidade": df.isna().sum(),
        "Percentual (%)": (
            df.isna().mean() * 100
        ).round(4)
    })

    resumo_nulos = resumo_nulos[
        resumo_nulos["Quantidade"] > 0
    ].sort_values("Quantidade", ascending=False)

    print(f"\n--- VALORES AUSENTES: {nome} ---")

    if resumo_nulos.empty:
        print("Nenhum valor ausente encontrado.")
    else:
        print(resumo_nulos)
        print("\nTotal de valores ausentes:",
              resumo_nulos["Quantidade"].sum())

    print(
        "Registros com pelo menos um valor ausente:",
        df.isna().any(axis=1).sum()
    )

# --------------------------------------------------
# 2.6.2 - Preenchimento da irradiância noturna
# --------------------------------------------------

# A janela noturna adotada e validada apresenta apenas
# desvios residuais de baixa magnitude. Por esse motivo,
# as leituras ausentes de irradiância nessa janela
# são preenchidas com zero.

mascara_nulos_noturnos = (
    mascara_noturna &
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna()
)

quantidade_preenchida = mascara_nulos_noturnos.sum()

df_estacao.loc[
    mascara_nulos_noturnos,
    "SLOPETRANSIENTIRRADIATION"
] = 0.0

print("\n--- PREENCHIMENTO DA IRRADIÂNCIA NOTURNA ---")

print("Valores preenchidos:", quantidade_preenchida)

print(
    "Valores ausentes restantes:",
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna().sum()
)

# --------------------------------------------------
# 2.6.3 - Interpolação temporal
# --------------------------------------------------

# A interpolação linear é adequada para variáveis
# que apresentam continuidade temporal, como temperaturas.
#
# O preenchimento é realizado separadamente por equipamento
# e por segmentos contínuos de 5 minutos, evitando estimativas
# através de interrupções na coleta.
#
# São preenchidas somente lacunas curtas, delimitadas
# por leituras válidas antes e depois.


def interpolar_lacunas(df, coluna, limite):

    nulos_antes = df[coluna].isna().sum()

    # Cada inversor é tratado individualmente.
    # A estação meteorológica possui um único equipamento.
    grupos = (
        df.groupby("PSKEY")
        if "PSKEY" in df.columns
        else [(None, df)]
    )

    for _, grupo in grupos:

        grupo = grupo.sort_values("DEVICETIME")

        # Identificação de interrupções na coleta.
        segmentos = (
            grupo["DEVICETIME"].diff()
            .ne(pd.Timedelta(minutes=INTERVALO_MINUTOS))
            .cumsum()
        )

        for _, segmento in grupo.groupby(segmentos):

            valores = segmento[coluna]

            ausentes = valores.isna()

            # Identificação do tamanho de cada sequência
            # consecutiva de valores ausentes.
            sequencias = ausentes.ne(ausentes.shift()).cumsum()

            tamanho_lacunas = (
                ausentes.groupby(sequencias).transform("sum")
            )

            # Seleção de lacunas dentro do limite.
            mascara = ausentes & (tamanho_lacunas <= limite)

            interpolados = valores.interpolate(
                method="linear",
                limit_area="inside"
            )

            df.loc[valores.index[mascara], coluna] = (
                interpolados.loc[mascara]
            )

    nulos_depois = df[coluna].isna().sum()

    print(f"\nVariável: {coluna}")
    print("Nulos antes:", nulos_antes)
    print("Valores preenchidos:", nulos_antes - nulos_depois)
    print("Nulos restantes:", nulos_depois)


print("\n--- INTERPOLAÇÃO TEMPORAL ---")

# Temperaturas apresentam continuidade temporal.
# Foram permitidas até três leituras consecutivas ausentes,
# equivalentes a 15 minutos de medições faltantes.

interpolar_lacunas(
    df_inversores,
    "INTERNALAIRTEMPERATURE",
    limite=LIMITE_INTERPOLACAO_TEMPERATURA
)

interpolar_lacunas(
    df_estacao,
    "TEMPPVMODULE",
    limite=LIMITE_INTERPOLACAO_TEMPERATURA
)

interpolar_lacunas(
    df_estacao,
    "AMBIENTTEMPERATURE",
    limite=LIMITE_INTERPOLACAO_TEMPERATURA
)

# A velocidade do vento apresenta variações mais rápidas.
# Por isso, foi adotado um limite mais conservador,
# preenchendo somente leituras ausentes isoladas.

interpolar_lacunas(
    df_estacao,
    "WINDSPEED",
    limite=LIMITE_INTERPOLACAO_VENTO
)

# --------------------------------------------------
# 2.6.4 - Reconstrução da potência ativa
# --------------------------------------------------

# A potência pode ser estimada pela diferença entre
# leituras consecutivas da energia diária acumulada.
#
# Antes do preenchimento, foi avaliada a correspondência
# entre a potência estimada e a potência registrada.
#
# A reconstrução respeita o equipamento, o dia e
# o intervalo de 5 minutos entre as medições.

df_diagnostico_potencia = df_inversores[
    ["PSKEY", "DEVICETIME", "TODAYYIELD", "TOTALACTIVEPOWER"]
].copy()

df_diagnostico_potencia = (
    df_diagnostico_potencia
    .sort_values(["PSKEY", "DEVICETIME"])
)

df_diagnostico_potencia["DATA_ANALISE"] = (
    df_diagnostico_potencia["DEVICETIME"].dt.date
)

grupos = df_diagnostico_potencia.groupby(
    ["PSKEY", "DATA_ANALISE"]
)

intervalo_horas = INTERVALO_MINUTOS / 60

# Estimativa utilizando a leitura anterior de energia.

energia_anterior = grupos["TODAYYIELD"].shift(1)

intervalo_anterior = (
    df_diagnostico_potencia["DEVICETIME"] -
    grupos["DEVICETIME"].shift(1)
)

df_diagnostico_potencia["potencia_estimada_anterior"] = (
    (
        df_diagnostico_potencia["TODAYYIELD"] -
        energia_anterior
    ) / intervalo_horas
).where(
    intervalo_anterior ==
    pd.Timedelta(minutes=INTERVALO_MINUTOS)
)

# Estimativa utilizando a leitura seguinte de energia.

energia_seguinte = grupos["TODAYYIELD"].shift(-1)

intervalo_seguinte = (
    grupos["DEVICETIME"].shift(-1) -
    df_diagnostico_potencia["DEVICETIME"]
)

df_diagnostico_potencia["potencia_estimada_seguinte"] = (
    (
        energia_seguinte -
        df_diagnostico_potencia["TODAYYIELD"]
    ) / intervalo_horas
).where(
    intervalo_seguinte ==
    pd.Timedelta(minutes=INTERVALO_MINUTOS)
)

# Foram comparadas as duas estratégias nos mesmos registros,
# utilizando somente horários com potência conhecida
# e ambas as estimativas disponíveis.

comparacao = df_diagnostico_potencia.dropna(
    subset=[
        "TOTALACTIVEPOWER",
        "potencia_estimada_anterior",
        "potencia_estimada_seguinte"
    ]
)

# Registro das métricas das estratégias de reconstrução,
# calculadas apenas nos registros com medições disponíveis.
resultados_reconstrucoes = []


def calcular_metricas_reconstrucao(medido, estimado, variavel, estrategia, unidade):
    erro = estimado - medido
    erro_absoluto = erro.abs()

    return {
        "Variável": variavel,
        "Estratégia": estrategia,
        "Unidade": unidade,
        "Registros avaliados": len(medido),
        "Erro absoluto médio": erro_absoluto.mean(),
        "Erro absoluto mediano": erro_absoluto.median(),
        "Erro médio": erro.mean(),
        "Correlação": medido.corr(estimado),
        "Percentil 95 do erro absoluto": erro_absoluto.quantile(0.95),
        "Percentil 99 do erro absoluto": erro_absoluto.quantile(0.99),
        "Erro absoluto máximo": erro_absoluto.max()
    }


print("\n--- VALIDAÇÃO DA RECONSTRUÇÃO DA POTÊNCIA ---")
print("Registros utilizados na comparação:", len(comparacao))

for coluna in [
    "potencia_estimada_anterior",
    "potencia_estimada_seguinte"
]:

    metricas = calcular_metricas_reconstrucao(
        comparacao["TOTALACTIVEPOWER"],
        comparacao[coluna],
        "TOTALACTIVEPOWER",
        coluna,
        "W"
    )

    resultados_reconstrucoes.append(metricas)

    print(f"\nEstratégia: {coluna}")
    print("Erro absoluto médio (W):",
          round(metricas["Erro absoluto médio"], 2))
    print("Erro absoluto mediano (W):",
          round(metricas["Erro absoluto mediano"], 2))
    print("Erro médio (W):",
          round(metricas["Erro médio"], 2))
    print("Correlação:",
          round(metricas["Correlação"], 4))

# A estratégia baseada na leitura anterior apresentou
# erro absoluto médio de 384,44 W e correlação de 0,9999,
# considerando 88531 registros avaliados.
#
# Por apresentar menor erro e utilizar somente a energia
# atual e anterior, foi selecionada para a reconstrução.
#
# As estimativas são limitadas à faixa operacional, com
# tratamento específico do arredondamento observado.

potencia_nominal_w = POTENCIA_NOMINAL_INVERSOR_KW * 1000

potencia_estimada = (
    df_diagnostico_potencia["potencia_estimada_anterior"]
    .reindex(df_inversores.index)
)

nulos_antes = df_inversores["TOTALACTIVEPOWER"].isna()

# Investigação das estimativas acima da potência nominal.
# O arredondamento da energia acumulada pode produzir
# pequenas diferenças na potência reconstruída.

print("\n--- ESTIMATIVAS ACIMA DA POTÊNCIA NOMINAL ---")

print(
    potencia_estimada[
        nulos_antes & (potencia_estimada > potencia_nominal_w)
    ].value_counts().sort_index()
)

# Verificação do mesmo comportamento em registros
# cuja potência original era conhecida.

print("\nEstimativas nos registros originalmente em 125 kW:")

print(
    potencia_estimada[
        (~nulos_antes) &
        (df_inversores["TOTALACTIVEPOWER"] == potencia_nominal_w)
    ].value_counts().sort_index()
)

# A validação identificou estimativas de 126000 W
# em 839 registros cuja potência medida era de 125000 W.
#
# Esse comportamento é compatível com o arredondamento
# da energia acumulada. Por isso, aceitamos também essa
# estimativa específica, limitando-a à potência nominal.

mascara_reconstrucao = (
    nulos_antes &
    potencia_estimada.notna() &
    (
        potencia_estimada.between(0, potencia_nominal_w) |
        (potencia_estimada == POTENCIA_ESTIMADA_ARREDONDADA_W)
    )
)

# Identificação dos registros reconstruídos para
# garantir a rastreabilidade dos dados preparados.

df_inversores["potencia_reconstruida"] = mascara_reconstrucao

# Preenchimento somente das leituras ausentes.

df_inversores.loc[
    mascara_reconstrucao,
    "TOTALACTIVEPOWER"
] = potencia_estimada.loc[mascara_reconstrucao].clip(
    upper=potencia_nominal_w
)


# Verificação dos resultados da reconstrução.

print("\n--- RECONSTRUÇÃO DA POTÊNCIA ATIVA ---")

print("Nulos antes:", nulos_antes.sum())

print(
    "Valores reconstruídos:",
    mascara_reconstrucao.sum()
)

print(
    "Nulos restantes:",
    df_inversores["TOTALACTIVEPOWER"].isna().sum()
)

print(
    "Estimativas indisponíveis:",
    (nulos_antes & potencia_estimada.isna()).sum()
)

print(
    "Estimativas negativas:",
    (nulos_antes & (potencia_estimada < 0)).sum()
)

print(
    "Estimativas acima da potência nominal:",
    (nulos_antes & (potencia_estimada > potencia_nominal_w)).sum()
)

print("\nEstatísticas das potências reconstruídas (W):")

print(
    df_inversores.loc[
        mascara_reconstrucao,
        "TOTALACTIVEPOWER"
    ].describe().round(2)
)

print(
    "Estimativas limitadas à potência nominal:",
    (
        mascara_reconstrucao &
        (potencia_estimada > potencia_nominal_w)
    ).sum()
)

# --------------------------------------------------
# 2.6.5 - Tratamento da tensão MPPT
# --------------------------------------------------

# A análise exploratória identificou estatísticas
# semelhantes entre MPPT1VOLTAGE e BUSVOLTAGE.
#
# Foi avaliada a relação entre as duas variáveis antes
# de utilizar a tensão do barramento DC como possível
# estimativa das leituras ausentes de tensão MPPT.

comparacao_tensao = df_inversores[
    ["MPPT1VOLTAGE", "BUSVOLTAGE"]
].dropna()

erro_tensao = (
    comparacao_tensao["BUSVOLTAGE"] -
    comparacao_tensao["MPPT1VOLTAGE"]
)

metricas_tensao = calcular_metricas_reconstrucao(
    comparacao_tensao["MPPT1VOLTAGE"],
    comparacao_tensao["BUSVOLTAGE"],
    "MPPT1VOLTAGE",
    "BUSVOLTAGE",
    "V"
)

resultados_reconstrucoes.append(metricas_tensao)

print("\n--- VALIDAÇÃO DA RECONSTRUÇÃO DA TENSÃO MPPT ---")

print("Registros avaliados:", len(comparacao_tensao))

print("Correlação:", round(metricas_tensao["Correlação"], 4))

print(
    "Erro absoluto médio (V):",
    round(metricas_tensao["Erro absoluto médio"], 4)
)

print(
    "Erro absoluto mediano (V):",
    round(metricas_tensao["Erro absoluto mediano"], 4)
)

print(
    "Erro médio (V):",
    round(metricas_tensao["Erro médio"], 4)
)

print("\nDistribuição do erro absoluto (V):")

print(
    erro_tensao.abs().describe(
        percentiles=[0.5, 0.95, 0.99]
    ).round(4)
)

# Verificação de divergências em condições de tensão zero.

print(
    "\nMPPT zerada com barramento positivo:",
    (
        (comparacao_tensao["MPPT1VOLTAGE"] == 0) &
        (comparacao_tensao["BUSVOLTAGE"] > 0)
    ).sum()
)

print(
    "Barramento zerado com MPPT positiva:",
    (
        (comparacao_tensao["BUSVOLTAGE"] == 0) &
        (comparacao_tensao["MPPT1VOLTAGE"] > 0)
    ).sum()
)

# Exportação das métricas de validação de ambas as estratégias
# de potência e da reconstrução da tensão MPPT.
df_validacao_reconstrucoes = pd.DataFrame(resultados_reconstrucoes)

df_validacao_reconstrucoes.to_csv(
    TABLES_DIR / "fase_02_validacao_reconstrucoes.csv",
    index=False,
    encoding=CSV_ENCODING
)

# Verificação da disponibilidade da variável auxiliar
# nos registros com tensão MPPT ausente.

mppt_ausente = df_inversores[
    df_inversores["MPPT1VOLTAGE"].isna()
]

print("\n--- POSSIBILIDADE DE RECONSTRUÇÃO ---")

print("Tensões MPPT ausentes:", len(mppt_ausente))

print(
    "Valores de BUSVOLTAGE disponíveis:",
    mppt_ausente["BUSVOLTAGE"].count()
)

print(
    "Valores de BUSVOLTAGE zerados:",
    (mppt_ausente["BUSVOLTAGE"] == 0).sum()
)

# A validação em 90088 registros apresentou correlação
# de 0,9999 e erro absoluto médio de apenas 0,1988 V.
#
# Assim, a tensão do barramento DC será utilizada
# como estimativa das leituras ausentes de tensão MPPT.
#
# Somente os valores ausentes serão preenchidos,
# preservando inclusive as leituras zeradas originais,
# que podem representar eventos operacionais reais.

nulos_mppt_antes = df_inversores["MPPT1VOLTAGE"].isna().sum()

mascara_mppt = (
    df_inversores["MPPT1VOLTAGE"].isna() &
    df_inversores["BUSVOLTAGE"].notna() &
    (df_inversores["BUSVOLTAGE"] >= 0)
)

# Identificação das leituras reconstruídas.

df_inversores["tensao_mppt_reconstruida"] = mascara_mppt

# Preenchimento a partir da tensão do barramento DC.

df_inversores.loc[
    mascara_mppt,
    "MPPT1VOLTAGE"
] = df_inversores.loc[
    mascara_mppt,
    "BUSVOLTAGE"
]

print("\n--- RECONSTRUÇÃO DA TENSÃO MPPT ---")

print("Nulos antes:", nulos_mppt_antes)

print("Valores reconstruídos:", mascara_mppt.sum())

print(
    "Nulos restantes:",
    df_inversores["MPPT1VOLTAGE"].isna().sum()
)

# --------------------------------------------------
# 2.6.6 - Tratamento da irradiância diurna
# --------------------------------------------------

# A irradiância no plano dos módulos será utilizada
# diretamente no cálculo do Performance Ratio.
#
# Antes do preenchimento, foi avaliada
# a irradiância horizontal disponível nos horários
# em que a irradiância no plano está ausente.

irradiancia_ausente = df_estacao.loc[
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna(),
    ["DEVICETIME", "TRANSIENTHORIZONTALIRRADIATION"]
].copy()

print("\n--- DIAGNÓSTICO DA IRRADIÂNCIA AUSENTE ---")

print("Total de valores ausentes:", len(irradiancia_ausente))

print("\nEstatísticas da irradiância horizontal correspondente:")

print(
    irradiancia_ausente[
        "TRANSIENTHORIZONTALIRRADIATION"
    ].describe().round(4)
)

print(
    f"\nLeituras horizontais abaixo de {LIMIAR_BAIXA_IRRADIANCIA_WM2} W/m²:",
    (
        irradiancia_ausente["TRANSIENTHORIZONTALIRRADIATION"] < LIMIAR_BAIXA_IRRADIANCIA_WM2
    ).sum()
)

print(
    f"Leituras horizontais iguais ou superiores a {LIMIAR_IRRADIANCIA_WM2} W/m²:",
    (
        irradiancia_ausente["TRANSIENTHORIZONTALIRRADIATION"] >= LIMIAR_IRRADIANCIA_WM2
    ).sum()
)

# As leituras ausentes em condições de baixa irradiância
# podem ser interpoladas quando delimitadas por medições
# válidas igualmente baixas.
#
# Foi adotado um limite conservador de 10 W/m² e exigida
# continuidade temporal de 5 minutos nos dois lados.
#
# Em condições de maior irradiância, os nulos são preservados
# para evitar distorções no cálculo do Performance Ratio.

coluna_irradiancia = "SLOPETRANSIENTIRRADIATION"

irradiancia_anterior = df_estacao[coluna_irradiancia].shift(1)
irradiancia_seguinte = df_estacao[coluna_irradiancia].shift(-1)

intervalo_anterior = (
    df_estacao["DEVICETIME"] -
    df_estacao["DEVICETIME"].shift(1)
)

intervalo_seguinte = (
    df_estacao["DEVICETIME"].shift(-1) -
    df_estacao["DEVICETIME"]
)

intervalo_esperado = pd.Timedelta(minutes=INTERVALO_MINUTOS)

nulos_irradiancia_antes = (
    df_estacao[coluna_irradiancia].isna().sum()
)

# Seleção de lacunas isoladas em condições de baixa irradiância.

mascara_irradiancia = (
    df_estacao[coluna_irradiancia].isna() &
    df_estacao["TRANSIENTHORIZONTALIRRADIATION"].between(0, LIMIAR_BAIXA_IRRADIANCIA_WM2) &
    irradiancia_anterior.between(0, LIMIAR_BAIXA_IRRADIANCIA_WM2) &
    irradiancia_seguinte.between(0, LIMIAR_BAIXA_IRRADIANCIA_WM2) &
    (intervalo_anterior == intervalo_esperado) &
    (intervalo_seguinte == intervalo_esperado)
)

# Identificação das leituras preenchidas, incluindo
# o preenchimento noturno realizado anteriormente.

df_estacao["irradiancia_plano_preenchida"] = (
    mascara_nulos_noturnos | mascara_irradiancia
)

# Interpolação linear entre as duas leituras vizinhas.

df_estacao.loc[
    mascara_irradiancia,
    coluna_irradiancia
] = (
    (
        irradiancia_anterior +
        irradiancia_seguinte
    ) / 2
).loc[mascara_irradiancia]

# Verificação dos resultados.

print("\n--- TRATAMENTO DA IRRADIÂNCIA DIURNA ---")

print("Nulos antes:", nulos_irradiancia_antes)

print(
    "Valores interpolados:",
    mascara_irradiancia.sum()
)

print(
    "Nulos restantes:",
    df_estacao[coluna_irradiancia].isna().sum()
)

# Registro das lacunas fora da janela noturna, incluindo
# a decisão aplicada e o valor interpolado, quando disponível.
irradiancia_ausente["interpolada"] = mascara_irradiancia.loc[
    irradiancia_ausente.index
]
irradiancia_ausente[coluna_irradiancia] = df_estacao.loc[
    irradiancia_ausente.index, coluna_irradiancia
]

irradiancia_ausente.to_csv(
    TABLES_DIR / "fase_02_diagnostico_irradiancia_ausente.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 2.6.7 - Decisão sobre os valores ausentes remanescentes
# --------------------------------------------------

# Após a aplicação das técnicas de preenchimento,
# permaneceram alguns valores ausentes cuja recuperação
# não apresentou evidências suficientes de confiabilidade.
#
# Esses registros serão preservados nas bases
# preparadas, evitando a perda de outras medições válidas.
#
# A exclusão será realizada seletivamente nas próximas
# fases, considerando as variáveis necessárias para
# cada análise ou modelo de Machine Learning.
#
# Essa estratégia evita imputações artificiais que
# poderiam mascarar falhas operacionais ou distorcer
# os indicadores de desempenho da usina.

# --------------------------------------------------
# 2.6.8 - Validação final dos valores ausentes
# --------------------------------------------------

resultados_tratamento = []

for nome, df in tabelas.items():

    nulos_finais = df.isna().sum()

    for coluna, quantidade in nulos_iniciais[nome].items():

        if quantidade > 0:

            restantes = nulos_finais[coluna]
            preenchidos = quantidade - restantes

            resultados_tratamento.append({
                "Base": nome,
                "Variável": coluna,
                "Nulos iniciais": quantidade,
                "Preenchidos": preenchidos,
                "Nulos restantes": restantes,
                "Recuperação (%)": round(
                    preenchidos / quantidade * 100, 2
                )
            })

df_resumo_tratamento = pd.DataFrame(resultados_tratamento)

print("\n--- RESUMO FINAL DO TRATAMENTO DOS VALORES AUSENTES ---")

print(df_resumo_tratamento.to_string(index=False))

total_inicial = df_resumo_tratamento["Nulos iniciais"].sum()
total_preenchido = df_resumo_tratamento["Preenchidos"].sum()
total_restante = df_resumo_tratamento["Nulos restantes"].sum()

# Validação independente, incluindo colunas que não
# apresentavam valores ausentes no diagnóstico inicial.
total_nulos_real = sum(df.isna().sum().sum() for df in tabelas.values())
if total_nulos_real != total_restante:
    raise ValueError(
        "Divergência entre os nulos reais e o resumo do tratamento."
    )

df_resumo_tratamento.to_csv(
    TABLES_DIR / "fase_02_resumo_tratamento_nulos.csv",
    index=False,
    encoding=CSV_ENCODING
)

print("\n--- BALANÇO GERAL ---")

print("Total inicial de valores ausentes:", total_inicial)
print("Total de valores preenchidos:", total_preenchido)
print("Total de valores ausentes restantes:", total_restante)

print(
    "Percentual de recuperação:",
    round(total_preenchido / total_inicial * 100, 2),
    "%"
)

print("\n--- DIMENSÕES APÓS O TRATAMENTO ---")

for nome, df in tabelas.items():

    print(f"\n{nome}")
    print("Dimensões:", df.shape)

    print(
        "Registros com valores ausentes:",
        df.isna().any(axis=1).sum()
    )

# ==================================================
# 2.7 - IDENTIFICAÇÃO E TRATAMENTO DE OUTLIERS
# ==================================================

# --------------------------------------------------
# 2.7.1 - Identificação de outliers por boxplots e IQR
# --------------------------------------------------

# O intervalo interquartil (IQR) é utilizado para
# identificar valores estatisticamente atípicos.
#
# Os limites de 1,5 vezes o IQR não representam
# necessariamente limites físicos de operação.
#
# Nenhuma leitura será removida automaticamente.
# Os resultados serão avaliados considerando as
# características físicas e operacionais da usina.

sns.set_theme(style="whitegrid")

series_inversores = {
    "Potência ativa (kW)": df_inversores["TOTALACTIVEPOWER"] / 1000,
    "Potência DC (kW)": df_inversores["TOTALDCPOWER"] / 1000,
    "Temperatura interna (°C)": (
        df_inversores["INTERNALAIRTEMPERATURE"]
    ),
    "Tensão MPPT (V)": df_inversores["MPPT1VOLTAGE"],
    "Corrente MPPT (A)": df_inversores["MPPT1CURRENT"],
    "Resistência de isolamento (kΩ)": (
        df_inversores["ARRAYINSULATIONRESISTANCE"]
    )
}

series_estacao = {
    "Irradiância horizontal (W/m²)": (
        df_estacao["TRANSIENTHORIZONTALIRRADIATION"]
    ),
    "Irradiância no plano (W/m²)": (
        df_estacao["SLOPETRANSIENTIRRADIATION"]
    ),
    "Temperatura ambiente (°C)": df_estacao["AMBIENTTEMPERATURE"],
    "Temperatura dos módulos (°C)": df_estacao["TEMPPVMODULE"],
    "Velocidade do vento (m/s)": df_estacao["WINDSPEED"]
}

series_usina = {
    "Energia diária (MWh)": df_usina["DAILYYIELDOFPLANT"] / 1_000_000,
    "Performance Ratio (%)": df_usina["PLANTPR"] * 100
}

resultados_outliers = []


def analisar_outliers(variaveis, nome_base, nome_arquivo):

    quantidade = len(variaveis)

    n_colunas = min(3, quantidade)
    n_linhas = (quantidade + n_colunas - 1) // n_colunas

    fig, eixos = plt.subplots(
        n_linhas,
        n_colunas,
        figsize=(5 * n_colunas, 3.5 * n_linhas),
        squeeze=False
    )

    eixos = eixos.flatten()

    for indice, (nome, serie) in enumerate(variaveis.items()):

        valores = serie.dropna()

        # Cálculo dos limites estatísticos pelo método IQR.

        q1 = valores.quantile(0.25)
        q3 = valores.quantile(0.75)

        iqr = q3 - q1

        limite_inferior = q1 - FATOR_IQR * iqr
        limite_superior = q3 + FATOR_IQR * iqr

        outliers_inferiores = (valores < limite_inferior).sum()
        outliers_superiores = (valores > limite_superior).sum()

        total_outliers = outliers_inferiores + outliers_superiores

        resultados_outliers.append({
            "Base": nome_base,
            "Variável": nome,
            "Leituras válidas": len(valores),
            "Mínimo": valores.min(),
            "Máximo": valores.max(),
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Limite inferior": limite_inferior,
            "Limite superior": limite_superior,
            "Outliers inferiores": outliers_inferiores,
            "Outliers superiores": outliers_superiores,
            "Total de outliers": total_outliers,
            "Percentual (%)": total_outliers / len(valores) * 100
        })

        # Construção do boxplot individual.

        sns.boxplot(
            x=valores,
            ax=eixos[indice],
            color="tab:blue",
            whis=FATOR_IQR
        )

        eixos[indice].set_title(nome)
        eixos[indice].set_xlabel("")

    # Ocultação dos espaços sem gráficos.

    for eixo in eixos[quantidade:]:
        eixo.set_visible(False)

    fig.suptitle(
        f"Identificação de Outliers - {nome_base}",
        fontsize=15
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig.savefig(
        FIGURES_DIR / nome_arquivo,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    if EXIBIR_FIGURAS:
        plt.show()

    plt.close(fig)


# Construção dos boxplots das três bases.

analisar_outliers(
    series_inversores,
    "Inversores",
    "fase_02_boxplots_outliers_inversores.png"
)

analisar_outliers(
    series_estacao,
    "Estação Meteorológica",
    "fase_02_boxplots_outliers_estacao.png"
)

analisar_outliers(
    series_usina,
    "Resumo Diário da Usina",
    "fase_02_boxplots_outliers_usina.png"
)


# Consolidação dos resultados estatísticos.

df_outliers = pd.DataFrame(resultados_outliers)

print("\n--- IDENTIFICAÇÃO DE OUTLIERS PELO MÉTODO IQR ---")

print(
    df_outliers[
        [
            "Variável",
            "Mínimo",
            "Máximo",
            "Limite inferior",
            "Limite superior",
            "Outliers inferiores",
            "Outliers superiores",
            "Percentual (%)"
        ]
    ].round(2).to_string(index=False)
)

# Exportação dos resultados para documentação.

df_outliers.to_csv(
    TABLES_DIR / "fase_02_diagnostico_outliers.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 2.7.2 - Investigação dos picos de irradiância
# --------------------------------------------------

# A EDA identificou uma descontinuidade na distribuição
# da irradiância no plano, com poucos valores extremos
# acima de 1600 W/m².
#
# A investigação é realizada por meio da comparação
# com outras medições e com o comportamento temporal.
#
# O limite adotado é exploratório e não determina
# automaticamente a ocorrência de erros de medição.

df_irradiancia = df_estacao[
    [
        "DEVICETIME",
        "TRANSIENTHORIZONTALIRRADIATION",
        "SLOPETRANSIENTIRRADIATION",
        "SLOPEDAILYIRRADIATION"
    ]
].copy().sort_values("DEVICETIME")

intervalo_esperado = pd.Timedelta(minutes=INTERVALO_MINUTOS)

# Identificação de leituras vizinhas temporalmente válidas.

anterior_valido = (
    df_irradiancia["DEVICETIME"].diff() == intervalo_esperado
)

seguinte_valido = (
    df_irradiancia["DEVICETIME"].shift(-1) -
    df_irradiancia["DEVICETIME"]
) == intervalo_esperado

df_irradiancia["irradiancia_anterior"] = (
    df_irradiancia["SLOPETRANSIENTIRRADIATION"]
    .shift(1)
    .where(anterior_valido)
)

df_irradiancia["irradiancia_seguinte"] = (
    df_irradiancia["SLOPETRANSIENTIRRADIATION"]
    .shift(-1)
    .where(seguinte_valido)
)

# Estimativa da irradiância média do intervalo a partir
# da variação da irradiação acumulada, em Wh/m².
# O agrupamento por dia evita diferenças entre contadores
# diários reiniciados à meia-noite.

irradiacao_intervalo = (
    df_irradiancia.groupby(
        df_irradiancia["DEVICETIME"].dt.date
    )["SLOPEDAILYIRRADIATION"].diff()
)

df_irradiancia["irradiancia_media_intervalo"] = (
    irradiacao_intervalo / (INTERVALO_MINUTOS / 60)
).where(
    anterior_valido & (irradiacao_intervalo >= 0)
)

# Potência ativa total registrada por horário.
# A quantidade de medições disponíveis permite avaliar
# a cobertura antes de interpretar a potência agregada.

potencia_usina = (
    df_inversores.groupby("DEVICETIME")
    .agg(
        potencia_total_kw=(
            "TOTALACTIVEPOWER",
            lambda valores: valores.sum(min_count=1) / 1000
        ),
        potencias_validas=("TOTALACTIVEPOWER", "count"),
        potencias_reconstruidas=("potencia_reconstruida", "sum")
    )
    .reset_index()
)

# Seleção dos picos extremos observados na estação.

df_picos_irradiancia = df_irradiancia.loc[
    df_irradiancia["SLOPETRANSIENTIRRADIATION"]
    >= LIMIAR_PICO_IRRADIANCIA_WM2
].copy()

# Cruzamento exploratório com a potência da usina.
# Nenhuma tabela original é modificada.

df_picos_irradiancia = df_picos_irradiancia.merge(
    potencia_usina,
    on="DEVICETIME",
    how="left",
    validate="one_to_one"
)

df_picos_irradiancia["razao_plano_horizontal"] = (
    df_picos_irradiancia["SLOPETRANSIENTIRRADIATION"] /
    df_picos_irradiancia["TRANSIENTHORIZONTALIRRADIATION"]
).where(
    df_picos_irradiancia["TRANSIENTHORIZONTALIRRADIATION"] > 0
)

print("\n--- INVESTIGAÇÃO DOS PICOS DE IRRADIÂNCIA ---")

print(
    "Limite exploratório (W/m²):",
    LIMIAR_PICO_IRRADIANCIA_WM2
)

print("Quantidade de picos:", len(df_picos_irradiancia))

# Nomes reduzidos para facilitar a visualização no terminal.

resumo_picos = df_picos_irradiancia[
    [
        "DEVICETIME",
        "TRANSIENTHORIZONTALIRRADIATION",
        "SLOPETRANSIENTIRRADIATION",
        "irradiancia_anterior",
        "irradiancia_seguinte",
        "irradiancia_media_intervalo",
        "razao_plano_horizontal",
        "potencia_total_kw",
        "potencias_validas",
        "potencias_reconstruidas"
    ]
].rename(columns={
    "TRANSIENTHORIZONTALIRRADIATION": "Horizontal",
    "SLOPETRANSIENTIRRADIATION": "Plano",
    "irradiancia_anterior": "Anterior",
    "irradiancia_seguinte": "Seguinte",
    "irradiancia_media_intervalo": "Media intervalo",
    "razao_plano_horizontal": "Razao P/H",
    "potencia_total_kw": "Potencia kW",
    "potencias_validas": "Leituras válidas",
    "potencias_reconstruidas": "Reconstruídas"
})

print("\nComparação das medições nos horários dos picos:")

print(
    resumo_picos.to_string(
        index=False,
        float_format=lambda valor: f"{valor:.2f}"
    )
)

# Exportação das evidências utilizadas na tomada de decisão.

df_picos_irradiancia.to_csv(
    TABLES_DIR / "fase_02_investigacao_picos_irradiancia.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 2.7.3 - Decisões de tratamento dos outliers
# --------------------------------------------------

# Os picos extremos apresentaram discrepâncias em relação
# às leituras vizinhas, à irradiância horizontal e à
# irradiância média estimada pelo contador acumulado.
#
# Foi adotado um critério conservador de identificação
# de medições suspeitas, baseado na combinação dessas
# evidências, sem considerar todo pico como erro.
#
# As leituras suspeitas são substituídas por NaN para
# evitar distorções no cálculo do Performance Ratio.
# As demais informações dos registros são preservadas.

colunas_referencia = [
    "TRANSIENTHORIZONTALIRRADIATION",
    "irradiancia_anterior",
    "irradiancia_seguinte",
    "irradiancia_media_intervalo"
]

referencias_validas = (
    df_picos_irradiancia[colunas_referencia].notna().all(axis=1)
)

referencia_maxima = (
    df_picos_irradiancia[colunas_referencia].max(axis=1)
)

picos_suspeitos = df_picos_irradiancia.loc[
    referencias_validas &
    (
        df_picos_irradiancia["SLOPETRANSIENTIRRADIATION"] >
        FATOR_DISCREPANCIA_PICO * referencia_maxima
    )
]

# Identificação dos horários com medições suspeitas.

mascara_picos = df_estacao["DEVICETIME"].isin(
    picos_suspeitos["DEVICETIME"]
)

# Preservação da rastreabilidade do tratamento.

df_estacao["irradiancia_pico_suspeito"] = mascara_picos

nulos_antes_picos = (
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna().sum()
)

# Neutralização somente das leituras suspeitas.

df_estacao.loc[
    mascara_picos,
    "SLOPETRANSIENTIRRADIATION"
] = float("nan")

print("\n--- TRATAMENTO DOS PICOS DE IRRADIÂNCIA ---")

print("Picos investigados:", len(df_picos_irradiancia))
print("Picos suspeitos neutralizados:", mascara_picos.sum())
print("Nulos antes:", nulos_antes_picos)

print(
    "Nulos depois:",
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna().sum()
)

print(
    "Irradiância máxima após o tratamento:",
    df_estacao["SLOPETRANSIENTIRRADIATION"].max()
)

# Decisão sobre os demais valores atípicos:
#
# Foram preservados os valores elevados de temperatura,
# velocidade do vento e tensão MPPT, pois não foram
# identificadas evidências suficientes de erro de medição.
#
# As leituras baixas de resistência de isolamento e de
# Performance Ratio foram mantidas por representarem
# possíveis indicadores de problemas operacionais.
#
# As sequências de potência em 125 kW são compatíveis
# com o clipping físico dos inversores.
#
# As sequências simultâneas de potência em 60 kW sugerem
# uma possível limitação sistêmica da geração.
#
# As potências zeradas em condições de irradiância
# significativa foram preservadas, pois podem representar
# eventos reais de interrupção da geração.
#
# Não foi aplicado clipping estatístico generalizado
# aos limites do IQR, pois isso poderia distorcer
# medições válidas e ocultar problemas operacionais.
#
# Na decisão de tratamento dos outliers, foi considerada
# a sensibilidade do KNN a valores extremos, que podem
# influenciar as distâncias euclidianas, e a maior
# robustez da Árvore de Decisão.
#
# Os eventos operacionais plausíveis foram preservados,
# pois sua exclusão poderia ocultar problemas reais
# de desempenho da usina.

# ==================================================
# 2.8 - VALIDAÇÃO FINAL E EXPORTAÇÃO DAS BASES
# ==================================================

# --------------------------------------------------
# 2.8.1 - Validação final das bases tratadas
# --------------------------------------------------

# As verificações garantem a integridade temporal,
# a unicidade das chaves e a preservação dos registros
# durante os tratamentos realizados.

bases_finais = [
    (
        "Inversores",
        df_inversores,
        ["PSKEY", "DEVICETIME"],
        "DEVICETIME"
    ),
    (
        "Estação meteorológica",
        df_estacao,
        ["DEVICETIME"],
        "DEVICETIME"
    ),
    (
        "Resumo diário da usina",
        df_usina,
        ["DATA"],
        "DATA"
    )
]

inicio_periodo = pd.Timestamp(DATA_INICIO)

fim_periodo = (
    pd.Timestamp(DATA_FIM) + pd.Timedelta(days=1)
)

resultados_validacao = []

for nome, df, chaves, coluna_data in bases_finais:

    chaves_nulas = df[chaves].isna().any(axis=1).sum()
    duplicatas = df.duplicated(subset=chaves).sum()

    ordenacao_correta = df[coluna_data].is_monotonic_increasing

    registros_fora_periodo = (
        ~df[coluna_data].between(
            inicio_periodo,
            fim_periodo,
            inclusive="left"
        )
    ).sum()

    registros_preservados = (
        len(df) == registros_apos_deduplicacao[nome]
    )

    if (
        chaves_nulas > 0 or
        duplicatas > 0 or
        not ordenacao_correta or
        registros_fora_periodo > 0 or
        not registros_preservados
    ):
        raise ValueError(
            f"Falha na validação final da base: {nome}."
        )

    resultados_validacao.append({
        "Base": nome,
        "Registros": len(df),
        "Colunas": df.shape[1],
        "Chaves nulas": chaves_nulas,
        "Duplicatas": duplicatas,
        "Fora do período": registros_fora_periodo,
        "Ordem cronológica": ordenacao_correta,
        "Registros preservados": registros_preservados,
        "Valores ausentes": df.isna().sum().sum()
    })


# Validação da quantidade de equipamentos.

quantidade_inversores = df_inversores["PSKEY"].nunique()

if quantidade_inversores != QUANTIDADE_INVERSORES:
    raise ValueError("Quantidade inesperada de inversores.")


# Verificação dos códigos de erro anteriormente tratados.

ocorrencias_invalidas = (
    (df_inversores["TOTALACTIVEPOWER"] == CODIGO_ERRO).sum() +
    (
        df_inversores["INTERNALAIRTEMPERATURE"] ==
        TEMPERATURA_INVALIDA
    ).sum() +
    (
        df_estacao["AMBIENTTEMPERATURE"] ==
        TEMPERATURA_INVALIDA
    ).sum()
)

if ocorrencias_invalidas > 0:
    raise ValueError("Foram encontrados valores inválidos remanescentes.")


# Verificação dos limites da potência ativa.
# Os valores ausentes são desconsiderados nesta verificação.

potencias_validas = df_inversores["TOTALACTIVEPOWER"].dropna()

potencias_fora_limite = (
    ~potencias_validas.between(
        0,
        POTENCIA_NOMINAL_INVERSOR_KW * 1000
    )
).sum()

if potencias_fora_limite > 0:
    raise ValueError("Foram encontradas potências fora dos limites.")


# Consolidação dos resultados da validação.

df_validacao_final = pd.DataFrame(resultados_validacao)

print("\n--- VALIDAÇÃO FINAL DAS BASES ---")
print(df_validacao_final.to_string(index=False))

print("\nQuantidade de inversores:", quantidade_inversores)
print("Códigos de erro restantes:", ocorrencias_invalidas)
print("Potências fora dos limites:", potencias_fora_limite)

print(
    "Total de valores ausentes:",
    df_validacao_final["Valores ausentes"].sum()
)

df_validacao_final.to_csv(
    TABLES_DIR / "fase_02_validacao_final.csv",
    index=False,
    encoding=CSV_ENCODING
)

# --------------------------------------------------
# 2.8.2 - Exportação das bases tratadas
# --------------------------------------------------

# As bases tratadas são exportadas separadamente para
# preservar suas granularidades originais.
# A integração será realizada na Fase 3.
#
# Os arquivos originais permanecem inalterados.

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

arquivos_processados = {
    "inversores_5min_tratados.csv": df_inversores,
    "estacao_meteorologica_5min_tratada.csv": df_estacao,
    "usina_diario_tratada.csv": df_usina
}

print("\n--- EXPORTAÇÃO DAS BASES TRATADAS ---")

for nome_arquivo, df in arquivos_processados.items():

    caminho = PROCESSED_DIR / nome_arquivo

    df.to_csv(
        caminho,
        index=False,
        encoding=CSV_ENCODING,
        date_format="%Y-%m-%d %H:%M:%S"
    )

    print(f"Arquivo exportado: {nome_arquivo}")
    print(f"Dimensões: {df.shape}")


# ==================================================
# ENCERRAMENTO DA FASE 2
# ==================================================

# Cálculo do tempo total de execução.

tempo_total = perf_counter() - inicio_execucao
minutos, segundos = divmod(tempo_total, 60)

# Contagem dos arquivos disponíveis nos diretórios
# de saída, incluindo as fases anteriores.

total_figuras = len(list(FIGURES_DIR.glob("*.png")))
total_tabelas = len(list(TABLES_DIR.glob("*.csv")))

print("\n" + "=" * 60)
print("FASE 2 - PREPARAÇÃO DOS DADOS FINALIZADA")
print("=" * 60)

print("\nExecução concluída com sucesso!")
print("Bases tratadas:", len(bases_finais))
print("Bases exportadas:", len(arquivos_processados))
print("Figuras disponíveis no projeto:", total_figuras)
print("Tabelas disponíveis no projeto:", total_tabelas)

print(
    f"Tempo total de execução: "
    f"{int(minutos)} min e {segundos:.2f} s"
)

print("\nDiretórios de saída:")
print("Figuras:", FIGURES_DIR)
print("Tabelas:", TABLES_DIR)
print("Dados processados:", PROCESSED_DIR)