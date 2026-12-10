# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Constantes, rutas, fechas, semillas y parámetros del proyecto.

Todas las rutas son relativas a la raíz del proyecto (calculada a partir de la
ubicación de este archivo), de modo que el código funciona igual desde
``python -m src.pipeline`` o desde los notebooks en ``notebooks/``.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

# --- Rutas ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
REVIEWERS = ROOT / "reviewers"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, REVIEWERS / "archive"):
    _p.mkdir(parents=True, exist_ok=True)

# --- Activos y período ----------------------------------------------------------
TICKER_Y = "AVGO"  # pata dependiente del spread
TICKER_X = "MRVL"  # pata cubierta (hedge)
TICKERS = (TICKER_Y, TICKER_X)

# Pares de comparación (sección de robustez): (Y, X, tipo, β fijo a priori o None = OLS en train)
# GOOGL/GOOG son dos clases de acción de la misma empresa: β = 1 es una identidad
# económica conocida ex ante (no se estima con datos, por lo que no hay leakage).
PAIRS_COMPARISON = (
    ("AVGO", "MRVL", "par de estudio", None),
    ("GOOGL", "GOOG", "control positivo (β OLS)", None),
    ("GOOGL", "GOOG", "control positivo (β = 1 teórico)", 1.0),
    ("KO", "PEP", "par realista", None),
    ("AMAT", "LRCX", "par realista", None),
)


@contextmanager
def use_pair(y: str, x: str):
    """Cambia temporalmente el par analizado (todos los módulos leen
    ``C.TICKER_Y`` / ``C.TICKER_X`` / ``C.TICKERS`` en tiempo de llamada)."""
    global TICKER_Y, TICKER_X, TICKERS
    old = (TICKER_Y, TICKER_X, TICKERS)
    TICKER_Y, TICKER_X, TICKERS = y, x, (y, x)
    try:
        yield
    finally:
        TICKER_Y, TICKER_X, TICKERS = old

# Período fijo (no "hasta hoy") para que la descarga sea reproducible.
START_DATE = "2016-01-01"
END_DATE = "2026-11-30"  # exclusivo en yfinance: último dato = 2026-11-27

# Cortes cronológicos estrictos (fechas inclusivas como fin de cada tramo).
TRAIN_END = "2022-12-31"
VALID_END = "2024-12-31"
# test = (VALID_END, fin de datos]

# --- Spread y señal -------------------------------------------------------------
ZSCORE_WINDOW = 60          # W del z-score causal [t-W+1, ..., t]
ROLLING_BETA_WINDOW = 252   # ventana del beta móvil (solo análisis de robustez)
ADF_ALPHA = 0.05

# --- Modelos --------------------------------------------------------------------
SEED = 42
HORIZONS = (1, 5)           # horizontes de pronóstico puntual (días hábiles)

ARIMA_MAX_P = 3
ARIMA_MAX_Q = 3

LAGS = (0, 1, 2, 3, 5, 10, 20)  # rezagos de S y ΔS (0 = valor en t)
ROLL_WINDOWS = (5, 20, 60)      # ventanas de media / volatilidad móvil
RET_LAGS = (0, 1, 2, 5)         # rezagos de retornos log de AVGO y MRVL

LGBM_BASE_PARAMS = dict(
    objective="regression",
    n_estimators=2000,
    random_state=SEED,
    n_jobs=1,          # determinismo
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)
# Grilla pequeña evaluada sobre validación (orden temporal, sin shuffle).
LGBM_GRID = [
    dict(learning_rate=0.01, num_leaves=7, min_child_samples=50,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0),
    dict(learning_rate=0.01, num_leaves=15, min_child_samples=100,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0),
    dict(learning_rate=0.03, num_leaves=4, min_child_samples=100,
         subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0),
]
LGBM_EARLY_STOPPING = 100

# GARCH(1,1) sobre ΔS: distribuciones candidatas de las innovaciones (se elige por BIC)
GARCH_DISTS = ("normal", "t")

# --- Monte Carlo ----------------------------------------------------------------
MC_PATHS = 2000
MC_HORIZON = 20
MC_SENSITIVITY_PATHS = (500, 2000, 5000)
MC_SENSITIVITY_SEEDS = (0, 1, 2, 3, 4)
MC_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
Z_ENTRY = 2.0     # |z| que define una "desviación" a evaluar
Z_EXIT = 0.5      # reversión: |z| <= 0.5
Z_STOP = 3.5      # stop extremo: |z| >= 3.5
MC_EVAL_STEP = 5  # separación entre orígenes de evaluación MC en test
