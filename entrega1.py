# =============================================================================
# ANÁLISE EXPLORATÓRIA DE ATIVOS - Núcleo Quant · LMF · UFU · 2026.1
# =============================================================================
# Instale apenas estas duas bibliotecas (matplotlib normalmente já vem):
#   pip install yfinance pandas matplotlib

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Estilo visual mais bonito (já vem com o matplotlib)
plt.style.use("dark_background")

# =============================================================================
# PASSO 1 — COLETA E TRATAMENTO DE DADOS
# =============================================================================

print("=" * 60)
print("PASSO 1 — Coleta e Tratamento de Dados")
print("=" * 60)

inicio = "2020-01-01"
fim    = "2024-01-01"

tickers_b3 = ["MGLU3.SA", "WEGE3.SA", "BOVA11.SA"]

# Baixa os ativos da B3
df_b3 = yf.download(
    tickers=tickers_b3,
    start=inicio,
    end=fim,
    auto_adjust=True
)["Close"]

print("\n✅ Ativos da B3 baixados!")

# Baixa o Dólar separadamente (calendário forex ≠ calendário B3)
df_dolar_raw = yf.download(
    tickers="USDBRL=X",
    start=inicio,
    end=fim,
    auto_adjust=True
)["Close"]

# Remove o fuso horário para poder fazer o join
df_dolar_raw.index = df_dolar_raw.index.tz_localize(None)
df_dolar_raw.columns = ["USDBRL=X"]

print("✅ Dólar baixado!")

# Une os DataFrames mantendo apenas dias de pregão da B3
df = df_b3.join(df_dolar_raw, how="left")

# Trata dados faltantes
df = df.ffill()
df_clean = df.dropna()

print(f"✅ Dados tratados! Total de {len(df_clean)} dias úteis.")
print("\nPrimeiras linhas:")
print(df_clean.head())


# =============================================================================
# PASSO 2 — NORMALIZAÇÃO E RETORNOS
# =============================================================================

print("\n" + "=" * 60)
print("PASSO 2 — Normalização e Retornos")
print("=" * 60)

# Normaliza para Base 100 (todos partem do mesmo ponto)
df_norm = (df_clean / df_clean.iloc[0]) * 100

# Calcula retornos diários percentuais
df_retornos = df_clean.pct_change().dropna()

print("✅ Normalização e retornos calculados!")

# --- Gráfico 1: Preços Normalizados ---
cores = {
    "MGLU3.SA":  "#E74C3C",
    "WEGE3.SA":  "#2ECC71",
    "BOVA11.SA": "#3498DB",
    "USDBRL=X":  "#F39C12",
}

fig, ax = plt.subplots(figsize=(12, 6))

for ativo in df_norm.columns:
    ax.plot(df_norm.index, df_norm[ativo], label=ativo,
            color=cores[ativo], linewidth=2)

ax.axhline(y=100, color="white", linestyle="--", linewidth=0.8, alpha=0.4)
ax.set_title("Evolução dos Ativos — Base 100 (jan/2020 a jan/2024)", fontsize=14)
ax.set_xlabel("Data")
ax.set_ylabel("Preço Normalizado (Base 100)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# =============================================================================
# PASSO 3 — ANÁLISE DE VOLATILIDADE
# =============================================================================

print("\n" + "=" * 60)
print("PASSO 3 — Análise de Volatilidade")
print("=" * 60)

DIAS_UTEIS = 252
vol_anual = df_retornos.std() * (DIAS_UTEIS ** 0.5)

print("\n✅ Volatilidade Anualizada:")
for ativo, vol in vol_anual.sort_values(ascending=False).items():
    print(f"   {ativo:12s}: {vol:.2%}")

print(f"\n🔺 Maior volatilidade: {vol_anual.idxmax()} ({vol_anual.max():.2%})")
print(f"🔻 Menor volatilidade: {vol_anual.idxmin()} ({vol_anual.min():.2%})")

# --- Gráfico 2: Histograma MGLU3 vs WEGE3 ---
fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(df_retornos["MGLU3.SA"], bins=80, alpha=0.6,
        color="#E74C3C", label="MGLU3.SA")
ax.hist(df_retornos["WEGE3.SA"], bins=80, alpha=0.6,
        color="#2ECC71", label="WEGE3.SA")

ax.set_title("Distribuição dos Retornos Diários — MGLU3 vs WEGE3", fontsize=14)
ax.set_xlabel("Retorno Diário")
ax.set_ylabel("Frequência")
ax.legend()
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

plt.tight_layout()
plt.show()


# =============================================================================
# PASSO 4 — CORRELAÇÃO E DIVERSIFICAÇÃO
# =============================================================================

print("\n" + "=" * 60)
print("PASSO 4 — Correlação e Diversificação")
print("=" * 60)

corr = df_retornos.corr()

print("\n✅ Matriz de Correlação:")
print(corr.round(2))

# --- Gráfico 3: Heatmap de Correlação ---
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax)

ativos = corr.columns.tolist()
ax.set_xticks(range(len(ativos)))
ax.set_yticks(range(len(ativos)))
ax.set_xticklabels(ativos, rotation=30, ha="right")
ax.set_yticklabels(ativos)

for i in range(len(ativos)):
    for j in range(len(ativos)):
        valor = corr.iloc[i, j]
        cor_texto = "black" if abs(valor) < 0.5 else "white"
        ax.text(j, i, f"{valor:.2f}", ha="center", va="center",
                color=cor_texto, fontsize=11)

ax.set_title("Matriz de Correlação dos Retornos Diários", fontsize=14)
plt.tight_layout()
plt.show()

corr_dolar_bova = corr.loc["USDBRL=X", "BOVA11.SA"]
print(f"""
Correlação Dólar × Ibovespa: {corr_dolar_bova:.2f}

Interpretação:
  - Esperamos correlação NEGATIVA (dólar sobe quando a bolsa cai).
  - Isso faz o Dólar funcionar como hedge natural da carteira.
""")


# =============================================================================
# PASSO 5 — MÉDIAS MÓVEIS E ANÁLISE DE TENDÊNCIA
# =============================================================================

print("\n" + "=" * 60)
print("PASSO 5 — Médias Móveis e Análise de Tendência")
print("=" * 60)

wege_close = df_clean["WEGE3.SA"]
mm20  = wege_close.rolling(window=20).mean()
mm200 = wege_close.rolling(window=200).mean()

# Detecta Golden Cross e Death Cross
sinal   = (mm20 > mm200).astype(int)
mudanca = sinal.diff()

golden_cross = mudanca[mudanca == 1].index.tolist()
death_cross  = mudanca[mudanca == -1].index.tolist()

print(f"🟡 Golden Cross detectados: {len(golden_cross)}")
for d in golden_cross:
    print(f"   {d.date()}")

print(f"🔴 Death Cross detectados: {len(death_cross)}")
for d in death_cross:
    print(f"   {d.date()}")

# --- Gráfico 4: WEGE3 com Médias Móveis ---
fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(wege_close.index, wege_close,
        label="Fechamento", color="white", linewidth=1.2, alpha=0.8)
ax.plot(mm20.index, mm20,
        label="MM20",  color="#F39C12", linewidth=1.5, linestyle="dashed")
ax.plot(mm200.index, mm200,
        label="MM200", color="#3498DB", linewidth=2)

for data in golden_cross:
    ax.axvline(x=data, color="lime", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.annotate("GC", xy=(data, wege_close.max() * 0.95),
                color="lime", fontsize=8, ha="center")

for data in death_cross:
    ax.axvline(x=data, color="red", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.annotate("DC", xy=(data, wege_close.max() * 0.95),
                color="red", fontsize=8, ha="center")

ax.set_title("WEGE3.SA — Fechamento com MM20 e MM200", fontsize=14)
ax.set_xlabel("Data")
ax.set_ylabel("Preço (R$)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("""
Limitações das Médias Móveis:
  1. São indicadores atrasados — confirmam tendências já iniciadas.
  2. Em mercados laterais geram muitos sinais falsos.
  3. Não consideram fundamentos ou contexto macroeconômico.
  4. Use como apoio, nunca como único critério de decisão.
""")

print("=" * 60)
print("✅ Análise concluída! Todos os gráficos foram gerados.")
print("=" * 60)