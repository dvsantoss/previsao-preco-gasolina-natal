# Previsão do preço da gasolina comum em Natal/RN

Seminário de **Fundamentos e Técnicas em Ciência de Dados** (UFRN): previsão do preço médio semanal da gasolina comum em Natal para as próximas 4 semanas, usando o histórico de preços coletado pela ANP desde 2004.

- **Colab (pipeline completo):** _a definir_
- **App Streamlit:** _a definir_

## Pipeline

```
[ANP .csv/.zip] → 01 coleta e limpeza → natal_gasoline_weekly.csv → 02 AED
                                                                  → 03 modelagem → model.joblib → app Streamlit
```

| Notebook | Etapa do CRISP-DM | O que faz |
|---|---|---|
| `notebooks/01_data_collection.ipynb` | Entendimento e preparação dos dados | Baixa os 45 semestres da ANP, filtra Natal + gasolina comum, limpa e agrega por semana |
| `notebooks/02_eda.ipynb` | Entendimento dos dados | Qualidade, distribuição, eventos, sazonalidade e correlação com os lags |
| `notebooks/03_modeling.ipynb` | Modelagem e avaliação | _em construção_ |

## Estrutura

```
├── data/
│   ├── raw/          # arquivos da ANP (fora do git, baixados pelo notebook 01)
│   └── processed/    # natal_gasoline_weekly.csv
├── notebooks/
├── models/           # model.joblib
├── app/              # streamlit_app.py
├── reports/figures/  # figuras da AED usadas nos slides
└── requirements.txt
```

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/
```

O notebook 01 baixa ~550 MB da ANP na primeira execução (~10 min). Os arquivos ficam em `data/raw/` e são reaproveitados nas execuções seguintes.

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

dvsantos (dados e AED) · Alan (modelagem) · Bia (app e integração)
