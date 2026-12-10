"""Previsão semanal da gasolina comum em Natal com o modelo salvo."""

from pathlib import Path
import math
import sys

import altair as alt
import folium
import joblib
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.forecast import FEATURE_COLUMNS, forecast_prices  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "natal_gasoline_weekly.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
STABLE_THRESHOLD = 0.01
WEEKS_PER_MONTH = 52 / 12
ROAD_DETOUR_FACTOR = 1.3  # ruas não são retas: a rota costuma ser ~30% maior que a linha reta
EARTH_RADIUS_KM = 6371.0
MAP_CENTER = (-5.82, -35.25)  # Natal, com Parnamirim e Macaíba à vista
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving/{coordinates}"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
GREATER_NATAL_VIEWBOX = "-35.50,-5.65,-35.10,-6.05"  # Natal, Parnamirim, Macaíba e arredores
HTTP_HEADERS = {"User-Agent": "previsao-gasolina-natal-app/1.0"}  # o Nominatim exige identificação

HISTORY_COLOR = "#257de0"
FORECAST_COLOR = "#f47230"
BASELINE_COLOR = "#8c8c8c"
HISTORY_LABEL = "Histórico ANP"
FORECAST_LABEL = "Previsão do modelo"
BASELINE_LABEL = "Se o preço não mudar"

PERIOD_WEEKS = {"3 meses": 13, "1 ano": 52, "5 anos": 260, "Tudo": None}
VEHICLES = {"🚗 Carro popular": 12.0, "🚙 Sedã ou SUV": 9.0, "🏍️ Moto": 35.0}  # km/L
CUSTOM_VEHICLE = "✏️ Outro"
SEARCH_MODE = "🔎 Pesquisar endereço"
MAP_MODE = "🗺️ Marcar no mapa"
MANUAL_MODE = "✏️ Digitar os km por dia"
ORIGIN_TARGET = "🏠 Saída"
DESTINATION_TARGET = "📍 Chegada"


def brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def decimal(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def signed_brl(value: float) -> str:
    return f"{'+' if value >= 0 else '-'}{brl(abs(value))}"


def percent(value: float) -> str:
    return f"{value:+.1%}".replace(".", ",")


def weeks_label(count: int) -> str:
    return f"{count} {'semana' if count == 1 else 'semanas'}"


def trend_label(change: float) -> str:
    if change > STABLE_THRESHOLD:
        return "📈 Deve subir"
    if change < -STABLE_THRESHOLD:
        return "📉 Deve cair"
    return "➡️ Estável"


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


def build_chart_data(history: pd.DataFrame, forecast: pd.DataFrame, last_week: pd.Timestamp,
                     last_price: float, margin: float) -> pd.DataFrame:
    """Junta histórico, previsão, faixa de erro e baseline numa linha por semana."""
    past = history[["week", "price_mean"]].rename(columns={"price_mean": "history"})
    future = pd.DataFrame({
        "week": [last_week, *forecast["week"]],
        "forecast": [last_price, *forecast["price_mean"]],
    })
    margins = [0.0] + [margin] * len(forecast)  # a faixa abre a partir do último dado real
    future["low"] = future["forecast"] - margins
    future["high"] = future["forecast"] + margins
    future["baseline"] = last_price
    chart_data = past.merge(future, on="week", how="outer")

    labels = {"history": "history_text", "forecast": "forecast_text",
              "baseline": "baseline_text"}
    for column, text_column in labels.items():
        chart_data[text_column] = chart_data[column].map(brl, na_action="ignore").fillna("—")
    chart_data["range_text"] = (chart_data["low"].map(brl, na_action="ignore") + " a "
                                + chart_data["high"].map(brl, na_action="ignore")).fillna("—")
    return chart_data


def build_price_chart(chart_data: pd.DataFrame) -> alt.LayerChart:
    lines = chart_data.melt(id_vars="week", value_vars=["history", "forecast", "baseline"],
                            var_name="series", value_name="price").dropna()
    lines["series"] = lines["series"].map({"history": HISTORY_LABEL, "forecast": FORECAST_LABEL,
                                           "baseline": BASELINE_LABEL})

    x_axis = alt.X("week:T", title=None, axis=alt.Axis(format="%b/%y", grid=False))
    y_scale = alt.Scale(zero=False, nice=True)
    color = alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=[HISTORY_LABEL, FORECAST_LABEL, BASELINE_LABEL],
                                      range=[HISTORY_COLOR, FORECAST_COLOR, BASELINE_COLOR]))
    dash = alt.StrokeDash("series:N", legend=None,
                          scale=alt.Scale(domain=[HISTORY_LABEL, FORECAST_LABEL, BASELINE_LABEL],
                                          range=[[1, 0], [1, 0], [6, 4]]))

    band = alt.Chart(chart_data.dropna(subset=["low"])).mark_area(
        color=FORECAST_COLOR, opacity=0.18
    ).encode(x=x_axis, y=alt.Y("low:Q", scale=y_scale), y2="high:Q")

    line_layer = alt.Chart(lines).mark_line(strokeWidth=2).encode(
        x=x_axis,
        y=alt.Y("price:Q", title="Preço médio (R$/L)", scale=y_scale),
        color=color,
        strokeDash=dash,
    )
    forecast_points = alt.Chart(lines[lines["series"] == FORECAST_LABEL]).mark_point(
        filled=True, size=60, color=FORECAST_COLOR
    ).encode(x=x_axis, y="price:Q")

    final_point = chart_data.dropna(subset=["forecast"]).tail(1)
    final_label = alt.Chart(final_point).mark_text(
        align="left", dx=8, dy=-10, fontWeight="bold"
    ).encode(x=x_axis, y="forecast:Q", text="forecast_text:N")

    hover = alt.selection_point(fields=["week"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    hover_rule = alt.Chart(chart_data).mark_rule(color=BASELINE_COLOR).encode(
        x=x_axis,
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[
            alt.Tooltip("week:T", title="Semana", format="%d/%m/%Y"),
            alt.Tooltip("history_text:N", title=HISTORY_LABEL),
            alt.Tooltip("forecast_text:N", title=FORECAST_LABEL),
            alt.Tooltip("range_text:N", title="Faixa de erro típico"),
            alt.Tooltip("baseline_text:N", title=BASELINE_LABEL),
        ],
    ).add_params(hover)

    return alt.layer(band, line_layer, forecast_points, final_label, hover_rule).properties(
        height=380
    )


def haversine_km(origin: tuple[float, float], destination: tuple[float, float]) -> float:
    """Distância em linha reta sobre a superfície da Terra."""
    lat1, lon1, lat2, lon2 = map(math.radians, [*origin, *destination])
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def short_place_name(display_name: str) -> str:
    return ", ".join(display_name.split(", ")[:4])


def place_label(place: dict) -> str:
    return place["name"]


@st.cache_data(ttl=86400, show_spinner="Procurando o endereço...")
def search_address(query: str) -> list[dict]:
    """Busca até 5 lugares na Grande Natal; erros de rede sobem e não ficam em cache."""
    response = requests.get(NOMINATIM_SEARCH_URL, headers=HTTP_HEADERS, timeout=8, params={
        "q": query, "format": "jsonv2", "limit": 5, "countrycodes": "br",
        "bounded": 1, "viewbox": GREATER_NATAL_VIEWBOX,
    })
    response.raise_for_status()
    return [{"name": short_place_name(result["display_name"]),
             "point": (round(float(result["lat"]), 5), round(float(result["lon"]), 5))}
            for result in response.json()]


@st.cache_data(ttl=3600, show_spinner="Calculando a rota pelas ruas...")
def fetch_route(origin: tuple[float, float], destination: tuple[float, float]) -> dict:
    """Pede ao OSRM a rota de carro; erros de rede sobem e não ficam em cache."""
    coordinates = f"{origin[1]},{origin[0]};{destination[1]},{destination[0]}"  # OSRM usa lon,lat
    response = requests.get(OSRM_ROUTE_URL.format(coordinates=coordinates), headers=HTTP_HEADERS,
                            params={"overview": "full", "geometries": "geojson"}, timeout=8)
    response.raise_for_status()
    route = response.json()["routes"][0]
    path = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
    return {"km": route["distance"] / 1000, "path": path}


def try_fetch_route(origin: tuple[float, float],
                    destination: tuple[float, float]) -> dict | None:
    try:
        return fetch_route(origin, destination)
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def build_route_map(origin: tuple[float, float] | None, destination: tuple[float, float] | None,
                    route: dict | None) -> folium.Map:
    route_map = folium.Map(location=MAP_CENTER, zoom_start=11)
    if origin:
        folium.Marker(origin, tooltip="Saída",
                      icon=folium.Icon(color="blue", icon="home")).add_to(route_map)
    if destination:
        folium.Marker(destination, tooltip="Chegada",
                      icon=folium.Icon(color="orange", icon="flag")).add_to(route_map)
    if route:
        folium.PolyLine(route["path"], color=HISTORY_COLOR, weight=5).add_to(route_map)
    elif origin and destination:
        folium.PolyLine([origin, destination], color=BASELINE_COLOR, weight=3,
                        dash_array="8").add_to(route_map)
    if origin and destination:
        route_map.fit_bounds([origin, destination], padding=(30, 30))
    return route_map


def report_leg_km(origin: tuple[float, float], destination: tuple[float, float],
                  route: dict | None) -> float:
    """Mostra de onde veio a distância e retorna os km de um trecho."""
    if route:
        st.caption(f"Rota pelas ruas: **{decimal(route['km'])} km** por trecho "
                   "(OSRM/OpenStreetMap). Os endereços só são enviados aos serviços de mapa "
                   "e não ficam salvos.")
        return route["km"]
    estimated_km = haversine_km(origin, destination) * ROAD_DETOUR_FACTOR
    st.warning(f"Não foi possível consultar a rota agora. Estimativa: "
               f"**{decimal(estimated_km)} km** (linha reta × {decimal(ROAD_DETOUR_FACTOR)}, "
               "para compensar as curvas das ruas).")
    return estimated_km


def pick_address(column, label: str, placeholder: str, key: str) -> tuple[float, float] | None:
    """Campo de endereço; com vários resultados, a pessoa escolhe o certo."""
    query = column.text_input(label, placeholder=placeholder, key=f"{key}_query").strip()
    if not query:
        return None
    try:
        places = search_address(query)
    except (requests.RequestException, KeyError, ValueError):
        column.warning("A busca está indisponível agora. Use a opção de marcar no mapa.")
        return None
    if not places:
        column.warning("Não encontrei esse endereço na Grande Natal. Tente incluir o bairro.")
        return None
    if len(places) == 1:
        column.caption(f"Encontrado: {places[0]['name']}")
        return places[0]["point"]
    # A chave inclui a busca para a escolha recomeçar quando o texto muda
    place = column.selectbox("Qual destes?", places, format_func=place_label,
                             key=f"{key}_place_{query}")
    return place["point"]


def render_address_search() -> float | None:
    """Busca de saída e chegada por texto; retorna os km de um trecho."""
    col_origin, col_destination = st.columns(2)
    origin = pick_address(col_origin, "🏠 De onde você sai?",
                          "Ex.: Av. Roberto Freire, Ponta Negra", "origin")
    destination = pick_address(col_destination, "📍 Para onde você vai?", "Ex.: UFRN",
                               "destination")
    if not (origin and destination):
        st.caption("Digite os dois endereços e aperte Enter. Pode ser rua, bairro ou um lugar "
                   "conhecido.")
        return None
    route = try_fetch_route(origin, destination)
    st_folium(build_route_map(origin, destination, route), key="search_map", height=350,
              use_container_width=True, returned_objects=[])
    return report_leg_km(origin, destination, route)


def clear_route_points() -> None:
    st.session_state.origin = None
    st.session_state.destination = None
    st.session_state.map_target = ORIGIN_TARGET


def render_route_picker() -> float | None:
    """Mapa em que o usuário marca saída e chegada; retorna os km de um trecho."""
    state = st.session_state
    state.setdefault("origin", None)
    state.setdefault("destination", None)
    state.setdefault("last_click", None)
    # O rádio não pode mudar depois de desenhado, então o avanço fica para a execução seguinte
    if state.pop("advance_to_destination", False):
        state.map_target = DESTINATION_TARGET

    col_target, col_clear = st.columns([3, 1], vertical_alignment="bottom")
    col_target.radio("O próximo clique no mapa marca:", [ORIGIN_TARGET, DESTINATION_TARGET],
                     horizontal=True, key="map_target")
    col_clear.button("Limpar pontos", on_click=clear_route_points, width="stretch")

    route = None
    if state.origin and state.destination:
        route = try_fetch_route(state.origin, state.destination)

    result = st_folium(build_route_map(state.origin, state.destination, route), key="route_map",
                       height=400, use_container_width=True, returned_objects=["last_clicked"])
    click = (result or {}).get("last_clicked")
    # O componente devolve o último clique em toda execução; só um clique novo move o ponto
    if click and click != state.last_click:
        state.last_click = click
        point = (round(click["lat"], 5), round(click["lng"], 5))
        if state.map_target == ORIGIN_TARGET:
            state.origin = point
            state.advance_to_destination = True
        else:
            state.destination = point
        st.rerun()

    if not (state.origin and state.destination):
        st.info("Clique no mapa para marcar de onde você sai e para onde vai.")
        return None
    return report_leg_km(state.origin, state.destination, route)


def select_km_per_liter() -> float:
    """Retorna o consumo (km/L) a partir do tipo de veículo."""
    vehicle = st.segmented_control("Tipo de veículo", [*VEHICLES, CUSTOM_VEHICLE],
                                   default=next(iter(VEHICLES)), required=True)
    if vehicle != CUSTOM_VEHICLE:
        st.caption(f"Consumo típico: {decimal(VEHICLES[vehicle])} km/L. "
                   f"Escolha **{CUSTOM_VEHICLE}** para informar o do seu veículo.")
        return VEHICLES[vehicle]
    return st.number_input("Consumo do seu veículo (km/L)", min_value=0.1, value=10.0, step=0.5)


st.set_page_config(page_title="Gasolina em Natal | Previsão", page_icon="⛽", layout="wide")
st.title("⛽ Preço da gasolina comum em Natal")
st.caption("Previsão semanal com dados da ANP e um modelo treinado com o histórico local.")

try:
    weekly, artifact = load_inputs()
except (OSError, KeyError, ValueError) as exc:
    st.error(f"Não foi possível carregar os dados e o modelo: {exc}")
    st.stop()

last_week = weekly["week"].iloc[-1]
last_price = float(weekly["price_mean"].iloc[-1])
error_margin = float(artifact["test_mae_1_to_4"])
st.info(
    f"**Demonstração:** os dados da ANP usados aqui vão até **{last_week:%d/%m/%Y}** "
    f"({brl(last_price)}/L). As previsões partem dessa data, não do preço de hoje."
)

horizon = st.select_slider("Quantas semanas à frente?", options=[1, 2, 3, 4], value=4,
                           format_func=weeks_label)
forecast = forecast_prices(artifact["model"], weekly["price_mean"].to_numpy(), last_week, horizon)
target_week = forecast["week"].iloc[-1]
target_price = float(forecast["price_mean"].iloc[-1])
change = target_price / last_price - 1

tab_forecast, tab_spending, tab_about = st.tabs(["📈 Previsão", "💰 Meu gasto",
                                                 "ℹ️ Sobre o modelo"])

with tab_forecast:
    col_price, col_range, col_trend = st.columns(3)
    col_price.metric(f"Preço previsto para {target_week:%d/%m/%Y}", f"{brl(target_price)}/L",
                     f"{percent(change)} frente ao último dado", delta_color="inverse")
    col_range.metric("Deve ficar entre", f"{brl(target_price - error_margin)} e "
                     f"{brl(target_price + error_margin)}")
    col_trend.metric("Tendência", trend_label(change))

    period = st.segmented_control("Período do gráfico", list(PERIOD_WEEKS), default="1 ano",
                                  required=True)
    period_weeks = PERIOD_WEEKS[period]
    history = weekly if period_weeks is None else weekly.tail(period_weeks)
    chart_data = build_chart_data(history, forecast, last_week, last_price, error_margin)
    st.altair_chart(build_price_chart(chart_data), width="stretch")
    st.caption(
        f"A faixa laranja soma e subtrai {brl(error_margin)}, o erro médio do modelo no teste. "
        f"A linha tracejada mostra o preço parado em {brl(last_price)}. "
        "Passe o mouse no gráfico para ver os valores de cada semana."
    )
    st.warning("No teste com 2025–2026, repetir o último preço errou menos que o modelo. "
               "Use a previsão como exercício, não como conselho. Detalhes em **ℹ️ Sobre o modelo**.")

with tab_spending:
    st.markdown("#### 1. Seu veículo")
    km_per_liter = select_km_per_liter()

    st.markdown("#### 2. Seu trajeto")
    distance_mode = st.radio("Como informar a distância?", [SEARCH_MODE, MAP_MODE, MANUAL_MODE],
                             horizontal=True)
    if distance_mode != MANUAL_MODE:
        if distance_mode == SEARCH_MODE:
            leg_km = render_address_search()
        else:
            leg_km = render_route_picker()
        round_trip = st.toggle("Ida e volta", value=True)
        daily_km = None if leg_km is None else leg_km * (2 if round_trip else 1)
    else:
        daily_km = st.number_input("Km rodados por dia", min_value=0.0, value=30.0, step=5.0,
                                   help="Para motorista de aplicativo: a média de km por dia.")
    days_per_week = st.slider("Dias por semana", min_value=1, max_value=7, value=5)

    st.markdown("#### 3. Quanto você deve gastar")
    if daily_km is None:
        st.caption("Informe a saída e a chegada para ver o gasto.")
    else:
        monthly_km = daily_km * days_per_week * WEEKS_PER_MONTH
        monthly_liters = monthly_km / km_per_liter
        forecast_cost = monthly_liters * target_price
        current_cost = monthly_liters * last_price
        col_month, col_liters, col_distance = st.columns(3)
        col_month.metric("Gasto previsto no mês", brl(forecast_cost),
                         f"{signed_brl(forecast_cost - current_cost)} frente ao preço atual",
                         delta_color="inverse")
        col_liters.metric("Gasolina no mês", f"{decimal(monthly_liters, 0)} L")
        col_distance.metric("Distância no mês", f"{decimal(monthly_km, 0)} km")
        st.caption(f"{decimal(daily_km)} km/dia × {days_per_week} dias × {decimal(WEEKS_PER_MONTH, 2)} "
                   f"semanas ÷ {decimal(km_per_liter)} km/L × {brl(target_price)}/L (preço previsto "
                   f"para {target_week:%d/%m/%Y}). Supõe esse preço durante o mês inteiro.")

with tab_about:
    st.markdown(
        "**Como funciona.** O modelo olha os preços das semanas anteriores (1, 2 e 4 semanas "
        "atrás, a média das últimas 4 e o mês) e estima a semana seguinte. Para prever mais "
        "longe, cada previsão vira a entrada da próxima."
    )
    st.warning(
        "O modelo não prevê mudanças de imposto, política de preços ou outros choques externos. "
        f"No teste de 2025–2026, seu erro médio de 1 a 4 semanas foi "
        f"{brl(artifact['test_mae_1_to_4'])}/L, contra "
        f"{brl(artifact['baseline_test_mae_1_to_4'])}/L de quem só repete o último preço. "
        "Repetir o preço foi melhor; por isso esta previsão é um exercício exploratório."
    )
    st.caption(f"Modelo: {artifact['model_name']} · Treinado até {artifact['trained_through']} · "
               "Fonte: ANP, Série Histórica de Preços de Combustíveis")
