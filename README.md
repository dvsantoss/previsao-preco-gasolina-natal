# Previsão do preço da gasolina comum em Natal/RN

## 👤 Desenvolvedores

Este projeto foi desenvolvido pelos discentes: [**Beatriz Souto**](https://github.com/beatrizsouto3), [**Davi Santos**](https://github.com/dvsantoss) e [**Alan Deyvison**](https://github.com/AlanDeyvison) com propósito de entregar um projeto acadêmico de acordo com o que foi pedido.

## 🔗 O projeto

Seminário de **Fundamentos e Técnicas em Ciência de Dados** (UFRN): previsão do preço médio semanal da gasolina comum em Natal para as próximas 4 semanas, usando o histórico de preços coletado pela ANP desde 2004.

- **Colab (pipeline completo):** [Colab](https://colab.research.google.com/github/dvsantoss/previsao-preco-gasolina-natal/blob/main/notebooks/full_pipeline.ipynb)
- **App Streamlit:** [App](https://previsao-gasolina-natal-eaj-ufrn.streamlit.app/)
- **Repositório:** [GitHub](https://github.com/dvsantoss/previsao-preco-gasolina-natal)
- **Slides da apresentação:** [slides_gasolina_natal.pdf](slides_gasolina_natal.pdf)

## Pipeline

```
[ANP .csv/.zip] → 01 coleta e limpeza → natal_gasoline_weekly.csv → 02 AED
                                                                  → 03 modelagem → model.joblib → app Streamlit
```

| Notebook | Etapa do CRISP-DM | O que faz |
|---|---|---|
| `notebooks/01_data_collection.ipynb` | Entendimento e preparação dos dados | Baixa os 45 semestres da ANP, filtra Natal + gasolina comum, limpa e agrega por semana |
| `notebooks/02_eda.ipynb` | Entendimento dos dados | Qualidade, distribuição, eventos, sazonalidade e correlação com os lags |
| `notebooks/03_modeling.ipynb` | Modelagem e avaliação | Compara regressão linear, árvore, random forest e KNN com o baseline; salva o modelo, avalia previsões de 1 a 4 semanas e mede o erro em todos os anos (2006–2026) |
| `notebooks/full_pipeline.ipynb` | Pipeline completo | Reúne coleta opcional, AED, modelagem e gravação do modelo para execução no Colab |

## Estrutura

```
├── data/
│   ├── raw/          # arquivos da ANP (fora do git, baixados pelo notebook 01)
│   └── processed/    # natal_gasoline_weekly.csv
├── notebooks/
├── models/           # model.joblib
├── app/              # streamlit_app.py
├── reports/figures/  # figuras da AED e do modelo usadas nos slides
└── requirements.txt
```

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/
```

Para iniciar o app na raiz do projeto:

```bash
streamlit run app/streamlit_app.py
```

No Colab, abra o link acima e escolha **Ambiente de execução → Executar tudo**. Por padrão, o notebook usa o CSV processado incluído no repositório. Para refazer a coleta diretamente da ANP, altere `RUN_COLLECTION = True` na primeira célula de código antes de executar tudo.

O notebook 01 baixa ~550 MB da ANP na primeira execução (~10 min). Os arquivos ficam em `data/raw/` e são reaproveitados nas execuções seguintes.

## Modelo e integração com o app

Execute `notebooks/03_modeling.ipynb` para reproduzir a seleção do modelo, as métricas, os gráficos `reports/figures/07_model_comparison.png` e `08_prediction_test.png`, e o arquivo `models/model.joblib`. O notebook separa treino (até 2022), validação (2023–2024) e teste (2025–2026) em ordem temporal. O KNN opcional, com atributos padronizados, obteve MAE de **R$ 0,3249/L** na validação; o modelo escolhido continuou sendo a Random Forest, com **R$ 0,2168/L**. No teste, seu MAE médio nas previsões de 1 a 4 semanas foi **R$ 0,318/L**, contra **R$ 0,274/L** do baseline que repete o último preço. O baseline foi melhor no teste; o app deve informar essa limitação. O gráfico `09_backtest_all_years.png` repete a avaliação em todos os anos (2006–2026): cada ano é previsto por um modelo treinado só com os anos anteriores. A Random Forest venceu o baseline apenas em 2024 e errou mais nos anos em que o preço superou todos os valores do treino (2015, 2018, 2021–2022), porque um modelo de árvore não prevê valores acima dos que já viu.

O artefato `model.joblib` é um dicionário com `model`, `model_name`, `feature_columns`, `trained_through`, `last_data_week`, `test_mae_1_to_4` e `baseline_test_mae_1_to_4`. O `requirements.txt` fixa a versão do scikit-learn usada para gravá-lo. Para fazer previsões no app, use `models/forecast.py`:

```python
from pathlib import Path
import joblib
import pandas as pd
from models.forecast import forecast_prices

weekly = pd.read_csv("data/processed/natal_gasoline_weekly.csv", parse_dates=["week"])
artifact = joblib.load(Path("models/model.joblib"))
forecast = forecast_prices(
    artifact["model"], weekly["price_mean"].to_numpy(), weekly["week"].iloc[-1], horizon=4
)
```

`forecast` contém `week` e `price_mean` para os próximos domingos. O CSV atual termina em **05/07/2026**; portanto, a previsão gerada com ele começa em **12/07/2026**, não na semana atual.

## Fonte dos dados

[ANP – Série Histórica de Preços de Combustíveis](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis): um arquivo por semestre com os preços coletados nos postos de todo o Brasil, de maio/2004 a junho/2026.

Particularidades tratadas no notebook 01:

- de 2004 a 2021 os arquivos são `.csv`; de 2022-02 em diante, `.zip`;
- o semestre 2022-01 está publicado como `precos-semestrais-ca.zip`;
- 2005-01 e 2014-01 têm extensão `.csv`, mas são zips;
- 2021-02 está em Latin-1, e os demais em UTF-8;
- o servidor derruba downloads longos, então o notebook baixa em pedaços de 8 MB.

## Dicionário de dados

### `data/processed/natal_gasoline_weekly.csv`

Uma linha por semana, de 16/05/2004 a 05/07/2026 (1.156 semanas).

| Coluna | Tipo | Exemplo | Descrição |
|---|---|---|---|
| `week` | data (AAAA-MM-DD) | 2026-03-01 | Domingo que fecha a semana da coleta |
| `price_mean` | float | 6.41 | **Alvo.** Preço médio de venda da gasolina comum (R$/L) |
| `price_median` | float | 6.39 | Mediana dos preços da semana, menos afetada por valores extremos |
| `price_std` | float | 0.12 | Desvio-padrão entre os postos: quanto os preços variam na semana |
| `n_stations` | int | 18 | Quantos preços foram coletados. **0 = semana sem coleta, com preços interpolados** |

### Decisões de limpeza

| Problema | Decisão |
|---|---|
| Preços com erro de digitação | Removidos os que se afastam mais de 25% da mediana da semana (o IQR foi testado e descartado porque, com preços muito concentrados, ele marca postos legítimos como outliers) |
| Mesmo posto coletado duas vezes no mesmo dia | Duplicado removido (CNPJ normalizado para só dígitos) |
| 14 semanas sem coleta (5 intervalos, o maior com 8 semanas em set–out/2020) | Interpolação linear dos preços, mantendo `n_stations = 0` |

### Colunas originais da ANP usadas

| Original | No projeto |
|---|---|
| `Municipio` | `city` (filtro: `NATAL`) |
| `Produto` | `product` (filtro: `GASOLINA`; a `GASOLINA ADITIVADA` fica de fora) |
| `CNPJ da Revenda` | `cnpj` |
| `Data da Coleta` | `collected_at` |
| `Valor de Venda` | `price` |

## Grupo

dvsantos (dados e AED) · Bia (modelagem e avaliação) · Alan (app e integração)
