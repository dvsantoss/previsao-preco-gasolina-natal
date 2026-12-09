"""Previsão semanal da gasolina comum em Natal com o modelo salvo."""

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.forecast import FEATURE_COLUMNS, forecast_prices  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "natal_gasoline_weekly.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
STABLE_THRESHOLD = 0.01


def brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def trend_label(change: float) -> str:
    if change > STABLE_THRESHOLD:
        return "Deve subir"
    if change < -STABLE_THRESHOLD:
        return "Deve cair"
    return "Estável"


@st.cache_resource
def load_inputs() -> tuple[pd.DataFrame, dict]:
    weekly = pd.read_csv(DATA_PATH, parse_dates=["week"]).sort_values("week")
    artifact = joblib.load(MODEL_PATH)
    if not weekly["week"].is_unique or not weekly["week"].is_monotonic_increasing:
        raise ValueError("A série semanal precisa estar ordenada e sem datas repetidas.")
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("As colunas do modelo não correspondem à função de previsão.")
    if str(weekly["week"].iloc[-1].date()) != artifact["last_data_week"]:
        raise ValueError("A última semana do CSV difere da registrada no modelo.")
    return weekly, artifact


st.set_page_config(page_title="Gasolina em Natal | Previsão", page_icon="⛽", layout="wide")
st.title("⛽ Preço da gasolina comum em Natal")
st.caption("Previsão semanal com dados da ANP e modelo de regressão treinado com o histórico local.")

try:
    weekly, artifact = load_inputs()
except (OSError, KeyError, ValueError) as exc:
    st.error(f"Não foi possível carregar os dados e o modelo: {exc}")
    st.stop()

last_week = weekly["week"].iloc[-1]
last_price = float(weekly["price_mean"].iloc[-1])
st.info(
    f"Último dado disponível: **{last_week:%d/%m/%Y}** ({brl(last_price)}/L). "
    "As previsões partem dessa data; não representam o preço atual."
)

horizon = st.select_slider("Horizonte da previsão", options=[1, 2, 3, 4], value=4,
                           format_func=lambda n: f"{n} {'semana' if n == 1 else 'semanas'}")
forecast = forecast_prices(artifact["model"], weekly["price_mean"].to_numpy(), last_week, horizon)
target_week = forecast["week"].iloc[-1]
target_price = float(forecast["price_mean"].iloc[-1])
change = target_price / last_price - 1

col_price, col_trend, col_baseline = st.columns(3)
col_price.metric(f"Previsão para {target_week:%d/%m/%Y}", f"{brl(target_price)}/L",
                 f"{change:+.1%} frente ao último dado")
col_trend.metric("Tendência estimada", trend_label(change))
col_baseline.metric("Baseline: repetir último preço", f"{brl(last_price)}/L")
st.caption("Tendência estável: variação de até 1% em relação ao último preço observado.")

st.subheader("Histórico e próximas semanas")
recent = weekly.tail(52)
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(recent["week"], recent["price_mean"], label="Histórico ANP", color="#257de0")
ax.plot(pd.concat([pd.Series([last_week]), forecast["week"]], ignore_index=True),
        [last_price, *forecast["price_mean"].tolist()], marker="o", color="#f47230",
        label="Previsão do modelo")
ax.plot(forecast["week"], [last_price] * horizon, linestyle="--", color="#666666",
        label="Baseline: último preço")
ax.set_ylabel("Preço médio (R$/L)")
ax.grid(axis="y", alpha=0.25)
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Simulador de gasto mensal")
col_km, col_consumption = st.columns(2)
monthly_km = col_km.number_input("Distância percorrida por mês (km)", min_value=0.0,
                                 value=800.0, step=50.0)
km_per_liter = col_consumption.number_input("Consumo do veículo (km/L)", min_value=0.1,
                                             value=10.0, step=0.5)
monthly_liters = monthly_km / km_per_liter
st.metric("Gasto estimado para um mês", brl(monthly_liters * target_price))
st.caption(f"{monthly_liters:.1f} L/mês × {brl(target_price)}/L (preço previsto para "
           f"{target_week:%d/%m/%Y}). O cálculo supõe esse preço durante todo o mês.")

st.warning(
    "O modelo não prevê mudanças de imposto, política de preços ou outros choques externos. "
    f"No teste de 2025–2026, seu erro médio de 1 a 4 semanas foi "
    f"{brl(artifact['test_mae_1_to_4'])}/L, contra "
    f"{brl(artifact['baseline_test_mae_1_to_4'])}/L do baseline. "
    "O baseline teve desempenho melhor; use esta previsão apenas como exercício exploratório."
)
st.caption(f"Modelo: {artifact['model_name']} · Treinado até {artifact['trained_through']} · "
           "Fonte: ANP, Série Histórica de Preços de Combustíveis")
