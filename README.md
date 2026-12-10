# Spread logarítmico AVGO–MRVL: ARIMA, LightGBM, GARCH y Monte Carlo frente a una caminata aleatoria

Trabajo final de **Análisis de Series de Tiempo I**, Especialización en Inteligencia Artificial (CEIA), FIUBA.
Autor: Braian Desía (a1804). Docente: Camilo Argoty.

## Pregunta

En el período *out-of-sample* 2025–2026, ¿un modelo lineal (ARIMA), un modelo no lineal tabular (LightGBM), un modelo
de volatilidad condicional (GARCH) y simulaciones de Monte Carlo basadas en ellos pronostican el spread

$$S_t = \ln P_{AVGO,t} - \beta \ln P_{MRVL,t}$$

a 1 y 5 días, y describen su distribución a 20 días, con **mayor precisión y mejor calibración que una caminata
aleatoria (RW)**?

## Resultados principales

- β = 0,776, estimado **solo con datos de train** (2016–2022). Las pruebas ADF, KPSS y Engle-Granger indican que el par
  **no está cointegrado** y que el spread es I(1).
- **Pronóstico puntual (test):** ni ARIMA ni LightGBM superan al RW a 1 ni a 5 días. El RMSE relativo al RW es ≈ 1,00
  y la prueba de Diebold-Mariano no es significativa. LightGBM incluso empeora (+0,8 % a h=1 y +4,3 % a h=5).
- **GARCH(1,1) con innovaciones t:** elimina el efecto ARCH de los residuos y, con el mismo RMSE que el RW, sube la
  cobertura de los IC 95 % en test de 0,83 a 0,91 (h=1) y de 0,78 a 0,85 (h=5). Lo mismo ocurre en los pares comparados donde la cobertura estaba por debajo del 95 %.
  A 20 días su varianza vuelve demasiado rápido al nivel histórico, y FHS resulta mejor.
- **Monte Carlo:** el *bootstrap* de residuos queda subdisperso (cobertura P5–P95 = 0,62 contra 0,90 nominal). Con
  *filtered historical simulation* (FHS), la cobertura sube a 0,87 y el CRPS mejora 6,8 % frente al MC nulo
  (DM, p = 0,012).
- **Conclusión:** la información aprovechable del spread está en su **volatilidad**, no en su media. La probabilidad
  de "reversión" del z-score no tiene poder predictivo.
- **Control positivo:** con GOOGL/GOOG y β = 1, el mismo pipeline sí supera al RW (RMSE −5,7 %, CRPS −16 %,
  p < 0,01). El resultado negativo es, por lo tanto, una propiedad del par y no una limitación del método.

El desarrollo completo está en [report/Reporte v00.md](report/Reporte%20v00.md) (también en
[PDF](report/Reporte%20v00.pdf)).

## Datos y cortes cronológicos

Los datos son cierres ajustados diarios de Yahoo Finance (`yfinance`), con respaldo en Stooq. La copia que usa el
pipeline está en caché en `data/raw/`, así que los resultados se reproducen sin depender de la API. Hay 2.742 ruedas
comunes, del 4-ene-2016 al 27-nov-2026.

| Tramo | Desde | Hasta | n | Uso |
| :--- | :--- | :--- | ---: | :--- |
| train | 2016-01-04 | 2022-12-30 | 1.762 | β, órdenes ARIMA, ajuste de modelos |
| validation | 2023-01-03 | 2024-12-31 | 502 | Hiperparámetros de LightGBM |
| test | 2025-01-02 | 2026-11-27 | 478 | Evaluación final (modelos re-ajustados con train+validation) |

Pares de comparación (robustez): GOOGL/GOOG (control positivo), KO/PEP y AMAT/LRCX.

## Estructura

```
├── src/
│   ├── config.py        # rutas, fechas, cortes, semillas e hiperparámetros
│   ├── data_loader.py   # descarga (yfinance → Stooq → caché), alineación y cortes
│   ├── features.py      # β por OLS en train, spread, z-score causal, pruebas y features
│   ├── models.py        # RW, ARIMA, LightGBM, GARCH(1,1) y Monte Carlo (bootstrap / FHS)
│   ├── evaluation.py    # métricas, Diebold-Mariano, backtest MC (PIT, CRPS, cobertura)
│   └── pipeline.py      # orquestador end-to-end
├── notebooks/
│   ├── 01_eda_and_spread.ipynb
│   ├── 02_models_and_mc.ipynb
│   └── 03_evaluation_and_viz.ipynb
├── data/
│   ├── raw/             # precios descargados (caché reproducible)
│   └── processed/       # spread, features, pronósticos y trayectorias MC
├── outputs/
│   ├── figures/         # gráficos numerados por sección
│   └── tables/          # tablas en .csv y .md
├── report/              # informe final
├── requirements.txt
└── setup.sh
```

## Cómo reproducir

Requisitos: Python ≥ 3.10 (probado con 3.11) y bash (en Windows sirve Git Bash).

```bash
bash setup.sh          # crea .venv, instala dependencias y registra el kernel "avgo-mrvl"
bash setup.sh --run    # además ejecuta el pipeline completo y los tres notebooks
```

O de forma manual:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: source .venv/Scripts/activate
pip install -r requirements.txt
python -m src.pipeline
```

Las semillas son fijas (`SEED = 42`) y LightGBM corre en modo determinista, así que cada ejecución regenera las mismas
figuras y tablas en `outputs/`.

## Prevención de *leakage*

- β y α se estiman solo con train y después se aplican fijos.
- El z-score y las *features* usan ventanas que terminan en *t*. El β móvil usa `[t-252, t-1]`.
- Los cortes cronológicos se fijaron antes de estimar cualquier parámetro. No hay *shuffle* en ninguna etapa.
- Los parámetros ARIMA y GARCH se estiman una sola vez por fase. Los pronósticos *out-of-sample* se obtienen filtrando
  la serie con esos parámetros fijos (Kalman para ARIMA, recursión de la varianza para GARCH).
