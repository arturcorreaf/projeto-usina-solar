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
    LIMIAR_IRRADIANCIA_WM2,
    POTENCIA_NOMINAL_INVERSOR_KW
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

# Durante a janela noturna validada anteriormente,
# não há incidência de radiação solar.
# Portanto, os valores ausentes de irradiância nessa
# janela podem ser preenchidos com zero.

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


def interpolar_lacunas(df, coluna, limite=3):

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

            # Seleciona somente lacunas dentro do limite.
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
# Permitimos até três leituras consecutivas ausentes,
# equivalentes a 15 minutos de medições faltantes.

interpolar_lacunas(
    df_inversores,
    "INTERNALAIRTEMPERATURE",
    limite=3
)

interpolar_lacunas(
    df_estacao,
    "TEMPPVMODULE",
    limite=3
)

interpolar_lacunas(
    df_estacao,
    "AMBIENTTEMPERATURE",
    limite=3
)

# A velocidade do vento apresenta variações mais rápidas.
# Por isso, adotamos um limite mais conservador,
# preenchendo somente leituras ausentes isoladas.

interpolar_lacunas(
    df_estacao,
    "WINDSPEED",
    limite=1
)

# --------------------------------------------------
# 2.6.4 - Reconstrução da potência ativa
# --------------------------------------------------

# A potência pode ser estimada pela diferença entre
# leituras consecutivas da energia diária acumulada.
#
# Antes do preenchimento, avaliamos a correspondência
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

# Comparamos as duas estratégias nos mesmos registros,
# utilizando somente horários com potência conhecida
# e ambas as estimativas disponíveis.

comparacao = df_diagnostico_potencia.dropna(
    subset=[
        "TOTALACTIVEPOWER",
        "potencia_estimada_anterior",
        "potencia_estimada_seguinte"
    ]
)

print("\n--- VALIDAÇÃO DA RECONSTRUÇÃO DA POTÊNCIA ---")
print("Registros utilizados na comparação:", len(comparacao))

for coluna in [
    "potencia_estimada_anterior",
    "potencia_estimada_seguinte"
]:

    erro = (
        comparacao[coluna] -
        comparacao["TOTALACTIVEPOWER"]
    )

    print(f"\nEstratégia: {coluna}")

    print("Erro absoluto médio (W):",
          round(erro.abs().mean(), 2))

    print("Erro absoluto mediano (W):",
          round(erro.abs().median(), 2))

    print("Erro médio (W):",
          round(erro.mean(), 2))

    print("Correlação:",
          round(
              comparacao[coluna].corr(
                  comparacao["TOTALACTIVEPOWER"]
              ), 4
          ))

# A estratégia baseada na leitura anterior apresentou
# erro absoluto médio de 384,44 W e correlação de 0,9999,
# considerando 88531 registros avaliados.
#
# Por apresentar menor erro e utilizar somente a energia
# atual e anterior, foi selecionada para a reconstrução.
#
# Somente estimativas fisicamente compatíveis com a
# potência nominal dos inversores serão utilizadas.

potencia_nominal_w = POTENCIA_NOMINAL_INVERSOR_KW * 1000

potencia_estimada = (
    df_diagnostico_potencia["potencia_estimada_anterior"]
    .reindex(df_inversores.index)
)

nulos_antes = df_inversores["TOTALACTIVEPOWER"].isna()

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
        (potencia_estimada == 126000)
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

# --------------------------------------------------
# 2.6.5 - Tratamento da tensão MPPT
# --------------------------------------------------

# A análise exploratória identificou estatísticas
# semelhantes entre MPPT1VOLTAGE e BUSVOLTAGE.
#
# Avaliamos a relação entre as duas variáveis antes
# de utilizar a tensão do barramento DC como possível
# estimativa das leituras ausentes de tensão MPPT.

comparacao_tensao = df_inversores[
    ["MPPT1VOLTAGE", "BUSVOLTAGE"]
].dropna()

erro_tensao = (
    comparacao_tensao["BUSVOLTAGE"] -
    comparacao_tensao["MPPT1VOLTAGE"]
)

print("\n--- VALIDAÇÃO DA RECONSTRUÇÃO DA TENSÃO MPPT ---")

print("Registros avaliados:", len(comparacao_tensao))

print(
    "Correlação:",
    round(
        comparacao_tensao["MPPT1VOLTAGE"].corr(
            comparacao_tensao["BUSVOLTAGE"]
        ), 4
    )
)

print(
    "Erro absoluto médio (V):",
    round(erro_tensao.abs().mean(), 4)
)

print(
    "Erro absoluto mediano (V):",
    round(erro_tensao.abs().median(), 4)
)

print(
    "Erro médio (V):",
    round(erro_tensao.mean(), 4)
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
# Antes de realizar qualquer preenchimento, avaliamos
# a irradiância horizontal disponível nos horários
# em que a irradiância no plano está ausente.

irradiancia_ausente = df_estacao.loc[
    df_estacao["SLOPETRANSIENTIRRADIATION"].isna(),
    ["DEVICETIME", "TRANSIENTHORIZONTALIRRADIATION"]
].copy()

print("\n--- DIAGNÓSTICO DA IRRADIÂNCIA AUSENTE ---")

print("Total de valores ausentes:", len(irradiancia_ausente))

print("\nRegistros com irradiância no plano ausente:")
print(irradiancia_ausente.to_string(index=False))

print("\nEstatísticas da irradiância horizontal correspondente:")

print(
    irradiancia_ausente[
        "TRANSIENTHORIZONTALIRRADIATION"
    ].describe().round(4)
)

print(
    "\nLeituras horizontais abaixo de 10 W/m²:",
    (
        irradiancia_ausente["TRANSIENTHORIZONTALIRRADIATION"] < 10
    ).sum()
)

print(
    "Leituras horizontais iguais ou superiores a 200 W/m²:",
    (
        irradiancia_ausente["TRANSIENTHORIZONTALIRRADIATION"] >= 200
    ).sum()
)

# As leituras ausentes em condições de baixa irradiância
# podem ser interpoladas quando delimitadas por medições
# válidas igualmente baixas.
#
# Foi adotado um limite conservador de 10 W/m² e exigimos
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
    df_estacao["TRANSIENTHORIZONTALIRRADIATION"].between(0, 10) &
    irradiancia_anterior.between(0, 10) &
    irradiancia_seguinte.between(0, 10) &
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

print("\nLeituras interpoladas:")

print(
    df_estacao.loc[
        mascara_irradiancia,
        [
            "DEVICETIME",
            "TRANSIENTHORIZONTALIRRADIATION",
            coluna_irradiancia
        ]
    ].to_string(index=False)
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

tabelas_finais = {
    "Inversores": df_inversores,
    "Estação meteorológica": df_estacao,
    "Resumo diário da usina": df_usina
}

resultados_tratamento = []

for nome, df in tabelas_finais.items():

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

for nome, df in tabelas_finais.items():

    print(f"\n{nome}")
    print("Dimensões:", df.shape)

    print(
        "Registros com valores ausentes:",
        df.isna().any(axis=1).sum()
    )