from pathlib import Path

# ==================================================
# CONFIGURAÇÕES GERAIS DO PROJETO
# ==================================================

# Caminhos dos diretórios
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

FIGURES_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

# Período de análise
DATA_INICIO = "2026-10-01"
DATA_FIM = "2026-10-31"

# Características da usina
QUANTIDADE_INVERSORES = 20
POTENCIA_NOMINAL_INVERSOR_KW = 125

POTENCIA_NOMINAL_USINA_KW = (
    QUANTIDADE_INVERSORES * POTENCIA_NOMINAL_INVERSOR_KW
)

# Características da coleta de dados
INTERVALO_MINUTOS = 5
REGISTROS_DIARIOS_ESPERADOS = 24 * 60 // INTERVALO_MINUTOS

# Valores inválidos identificados na telemetria
CODIGO_ERRO = 2147483647

# Temperatura fisicamente impossível.
# Provável código sentinela de 16 bits escalonado.
TEMPERATURA_INVALIDA = 3276.7

# Limite exploratório para análise de períodos
# com maior incidência de irradiância solar.
LIMIAR_IRRADIANCIA_WM2 = 200

# Limite mínimo de irradiação acumulada para estimar
# a potência instalada dos inversores, conforme o enunciado.
LIMIAR_IRRADIACAO_ACUMULADA_WHM2 = 500

# Limite de Performance Ratio para classificação
# de baixa performance, conforme o enunciado.
LIMIAR_PR_BAIXA_PERFORMANCE = 0.70

# Critérios metodológicos de preparação e qualidade dos dados.
# A janela noturna é conservadora; não corresponde a um
# cálculo astronômico exato de nascer e pôr do sol.
HORA_INICIO_NOTURNO = 21
HORA_FIM_NOTURNO = 5
LIMIAR_BAIXA_IRRADIANCIA_WM2 = 10

MIN_LEITURAS_REPETIDAS = 12
LIMITE_INTERPOLACAO_TEMPERATURA = 3
LIMITE_INTERPOLACAO_VENTO = 1

# Limite exploratório para investigação de picos extremos.
# Baseado na descontinuidade observada durante a EDA,
# não representa um limite físico de irradiância.

LIMIAR_PICO_IRRADIANCIA_WM2 = 1600

# Fator exploratório de discrepância entre picos extremos
# e as medições auxiliares de irradiância.

FATOR_DISCREPANCIA_PICO = 1.8

# Estimativa específica observada em outubro de 2026
# em registros cuja potência medida era de 125 kW.
POTENCIA_ESTIMADA_ARREDONDADA_W = 126_000

# Fator convencional do método do intervalo interquartil.
FATOR_IQR = 1.5

# Configurações de exportação dos resultados.

# UTF-8 com BOM facilita o reconhecimento dos caracteres
# acentuados em programas como o Microsoft Excel.
CSV_ENCODING = "utf-8-sig"

# Resolução das figuras exportadas, adequada para
# documentação e apresentação dos resultados.
FIGURE_DPI = 300

# Permite executar a análise com ou sem exibição
# interativa das figuras.
EXIBIR_FIGURAS = False
