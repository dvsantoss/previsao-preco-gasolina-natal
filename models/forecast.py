"""Contrato de previsão usado pelo notebook 03 e pelo app Streamlit."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["lag_1", "lag_2", "lag_4", "moving_avg_4", "month"]


def make_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """Cria atributos usando somente preços anteriores à semana prevista."""
    frame = weekly[["week", "price_mean"]].copy().sort_values("week")
    frame["week"] = pd.to_datetime(frame["week"])
    frame["price_mean"] = pd.to_numeric(frame["price_mean"])
    for lag in (1, 2, 4):
        frame[f"lag_{lag}"] = frame["price_mean"].shift(lag)
    frame["moving_avg_4"] = frame["price_mean"].shift(1).rolling(4).mean()
    frame["month"] = frame["week"].dt.month
    return frame.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def forecast_prices(
    model,
    history: Sequence[float],
    last_week: str | pd.Timestamp,
    horizon: int = 4,
) -> pd.DataFrame:
    """Prevê 1 a 4 domingos; cada previsão alimenta os lags seguintes."""
    if not 1 <= horizon <= 4:
        raise ValueError("horizon deve estar entre 1 e 4")
    if len(history) < 4:
        raise ValueError("São necessárias pelo menos 4 semanas de histórico")
    prices = [float(value) for value in history]
    if not np.isfinite(prices).all():
        raise ValueError("O histórico contém preços inválidos")
    week = pd.Timestamp(last_week)
    if week.day_of_week != 6:
        raise ValueError("last_week deve ser um domingo")

    rows = []
    for _ in range(horizon):
        week += pd.Timedelta(weeks=1)
        features = pd.DataFrame(
            [[prices[-1], prices[-2], prices[-4], float(np.mean(prices[-4:])), week.month]],
            columns=FEATURE_COLUMNS,
        )
        price = float(model.predict(features)[0])
        if not np.isfinite(price) or price <= 0:
            raise ValueError("O modelo retornou um preço inválido")
        rows.append({"week": week, "price_mean": price})
        prices.append(price)
    return pd.DataFrame(rows)


def evaluate_walk_forward(model, weekly: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Avalia horizontes 1–4 usando apenas preços conhecidos em cada origem."""
    frame = weekly[["week", "price_mean"]].copy().sort_values("week").reset_index(drop=True)
    frame["week"] = pd.to_datetime(frame["week"])
    actual = frame["price_mean"].to_numpy(dtype=float)
    weeks = frame["week"].to_numpy()
    rows = []
    for origin in range(3, len(frame) - 4):
        target_week = pd.Timestamp(weeks[origin + 1])
        if not pd.Timestamp(start) <= target_week <= pd.Timestamp(end):
            continue
        predicted = forecast_prices(model, actual[: origin + 1], weeks[origin], 4)
        for step, price in enumerate(predicted["price_mean"], start=1):
            target_index = origin + step
            if pd.Timestamp(weeks[target_index]) > pd.Timestamp(end):
                continue
            rows.append(
                {
                    "origin": pd.Timestamp(weeks[origin]),
                    "week": pd.Timestamp(weeks[target_index]),
                    "horizon": step,
                    "actual": actual[target_index],
                    "predicted": price,
                    "baseline": actual[origin],
                }
            )
    return pd.DataFrame(rows)
