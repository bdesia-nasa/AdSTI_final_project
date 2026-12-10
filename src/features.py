# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Spread, pruebas de estacionariedad/cointegración, z-score y features causales.

Reglas anti-*leakage* aplicadas en este módulo:

* ``beta`` (y ``alpha``) se estiman por OLS **solo** con datos de
  entrenamiento (``fit_end``) y luego se aplican, fijos, al resto de la muestra.
  El beta móvil (``rolling_beta``) usa la ventana ``[t-W, t-1]`` (``shift(1)``),
  por lo que en ``t`` no conoce el precio de ``t``.
* El z-score en ``t`` usa la ventana ``[t-W+1, t]``: media y desvío solo con
  información disponible al cierre de ``t``.
* Toda feature de la fila ``t`` usa observaciones ``<= t``; los objetivos
  son ``S_{t+h} - S_t`` y se construyen con ``shift(-h)``, nunca al revés.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, coint, kpss

from . import config as C


# -----------------------------------------------------------------------------
# Hedge ratio y spread
# -----------------------------------------------------------------------------
@dataclass
class HedgeFit:
    alpha: float
    beta: float
    beta_se: float
    r2: float
    n: int
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp

    def to_series(self) -> pd.Series:
        return pd.Series(self.__dict__)


def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    out = np.log(prices[[f"Close_{C.TICKER_Y}", f"Close_{C.TICKER_X}"]])
    out.columns = [f"ln_{C.TICKER_Y}", f"ln_{C.TICKER_X}"]
    return out


def estimate_hedge_ratio(logp: pd.DataFrame, fit_end: str = C.TRAIN_END) -> HedgeFit:
    """OLS ``ln AVGO = alpha + beta ln MRVL`` usando solo fechas ``<= fit_end``."""
    d = logp.loc[:fit_end]
    X = sm.add_constant(d[f"ln_{C.TICKER_X}"])
    res = sm.OLS(d[f"ln_{C.TICKER_Y}"], X).fit()
    return HedgeFit(
        alpha=float(res.params["const"]), beta=float(res.params[f"ln_{C.TICKER_X}"]),
        beta_se=float(res.bse[f"ln_{C.TICKER_X}"]), r2=float(res.rsquared),
        n=int(res.nobs), fit_start=d.index[0], fit_end=d.index[-1],
    )


def rolling_beta(logp: pd.DataFrame, window: int = C.ROLLING_BETA_WINDOW) -> pd.Series:
    """Beta OLS móvil sobre ``[t-W, t-1]`` (desplazado 1 día: causal)."""
    y, x = logp[f"ln_{C.TICKER_Y}"], logp[f"ln_{C.TICKER_X}"]
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    return (cov / var).shift(1).rename("beta_rolling")


def compute_spread(logp: pd.DataFrame, beta: float | pd.Series) -> pd.Series:
    """``S_t = ln P_AVGO,t - beta_t ln P_MRVL,t`` (sin intercepto, como en la guía)."""
    return (logp[f"ln_{C.TICKER_Y}"] - beta * logp[f"ln_{C.TICKER_X}"]).rename("Log_Spread")


def causal_zscore(s: pd.Series, window: int = C.ZSCORE_WINDOW) -> pd.Series:
    mu = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std(ddof=1)
    return ((s - mu) / sd).rename("Z_Score")


# -----------------------------------------------------------------------------
# Pruebas estadísticas
# -----------------------------------------------------------------------------
def adf_test(x: pd.Series, name: str, regression: str = "c") -> dict:
    x = x.dropna()
    stat, p, lags, nobs, crit, _ = adfuller(x, regression=regression, autolag="AIC")
    return {
        "serie": name, "prueba": "ADF", "regresion": regression, "estadistico": stat,
        "p_valor": p, "lags": lags, "n": nobs, "crit_5%": crit["5%"],
        "conclusion": "estacionaria (rechaza raíz unitaria)" if p < C.ADF_ALPHA
        else "no estacionaria (no rechaza raíz unitaria)",
    }


def kpss_test(x: pd.Series, name: str, regression: str = "c") -> dict:
    import warnings
    x = x.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # p-valor truncado a [0.01, 0.10]
        stat, p, lags, crit = kpss(x, regression=regression, nlags="auto")
    return {
        "serie": name, "prueba": "KPSS", "regresion": regression, "estadistico": stat,
        "p_valor": p, "lags": lags, "n": len(x), "crit_5%": crit["5%"],
        "conclusion": "no estacionaria (rechaza estacionariedad)" if p < C.ADF_ALPHA
        else "estacionaria (no rechaza estacionariedad)",
    }


def engle_granger(logp: pd.DataFrame, name: str) -> dict:
    y, x = logp[f"ln_{C.TICKER_Y}"], logp[f"ln_{C.TICKER_X}"]
    stat, p, crit = coint(y, x, trend="c", autolag="AIC")
    return {
        "serie": name, "prueba": "Engle-Granger", "regresion": "c", "estadistico": stat,
        "p_valor": p, "lags": np.nan, "n": len(y), "crit_5%": crit[1],
        "conclusion": "cointegradas" if p < C.ADF_ALPHA else "no cointegradas",
    }


def ljung_box(x: pd.Series, name: str, lags=(5, 10, 20), model_df: int = 0) -> pd.DataFrame:
    x = pd.Series(x).dropna()
    lb = acorr_ljungbox(x, lags=list(lags), model_df=model_df, return_df=True)
    lb = lb.reset_index().rename(columns={"index": "lag", "lb_stat": "estadistico",
                                          "lb_pvalue": "p_valor"})
    lb.insert(0, "serie", name)
    lb["conclusion"] = np.where(lb["p_valor"] < C.ADF_ALPHA,
                                "autocorrelación significativa", "sin autocorrelación")
    return lb


def stationarity_table(logp: pd.DataFrame, spread: pd.Series,
                       labels: pd.Series) -> pd.DataFrame:
    """Batería de pruebas ADF/KPSS/Engle-Granger por tramo (todas causales al tramo)."""
    rows = []
    tr = labels == "train"
    for col in logp.columns:
        rows.append(adf_test(logp.loc[tr, col], f"{col} (train)", "ct"))
        rows.append(adf_test(logp.loc[tr, col].diff(), f"Δ{col} (train)", "c"))
    pair = f"ln {C.TICKER_Y} ~ ln {C.TICKER_X}"
    rows.append(engle_granger(logp[tr], f"{pair} (train)"))
    for part in ("train", "valid", "test"):
        m = labels == part
        rows.append(adf_test(spread[m], f"S_t ({part})", "c"))
        rows.append(kpss_test(spread[m], f"S_t ({part})", "c"))
        rows.append(adf_test(spread[m].diff(), f"ΔS_t ({part})", "c"))
    rows.append(engle_granger(logp, f"{pair} (muestra completa, solo descriptivo)"))
    return pd.DataFrame(rows)


def integration_order(spread_train: pd.Series) -> int:
    """d = 0 si ADF rechaza raíz unitaria en el train, d = 1 en caso contrario."""
    p = adfuller(spread_train.dropna(), regression="c", autolag="AIC")[1]
    return 0 if p < C.ADF_ALPHA else 1


def half_life(s: pd.Series) -> float:
    """Vida media de reversión de un AR(1) ajustado a ``ΔS_t = a + b S_{t-1}``."""
    s = s.dropna()
    ds = s.diff().dropna()
    lag = s.shift(1).loc[ds.index]
    b = sm.OLS(ds, sm.add_constant(lag)).fit().params.iloc[1]
    return float(-np.log(2) / np.log(1 + b)) if -1 < b < 0 else np.inf


# -----------------------------------------------------------------------------
# Dataset base y matriz de features
# -----------------------------------------------------------------------------
def build_spread_frame(prices: pd.DataFrame, hedge: HedgeFit,
                       labels: pd.Series) -> pd.DataFrame:
    logp = log_prices(prices)
    s = compute_spread(logp, hedge.beta)
    df = pd.concat([prices, logp, s], axis=1)
    df["Delta_Spread"] = s.diff()
    df["Z_Score"] = causal_zscore(s)
    df["beta_rolling"] = rolling_beta(logp)
    df["Log_Spread_rolling_beta"] = compute_spread(logp, df["beta_rolling"])
    df["split"] = labels
    return df


def build_features(df: pd.DataFrame, horizons=C.HORIZONS) -> pd.DataFrame:
    """Features en ``t`` (solo información ``<= t``) y objetivos ``S_{t+h} - S_t``."""
    s, ds = df["Log_Spread"], df["Delta_Spread"]
    W = C.ZSCORE_WINDOW
    f = pd.DataFrame(index=df.index)

    for k in C.LAGS:
        f[f"S_lag{k}"] = s.shift(k)
        f[f"dS_lag{k}"] = ds.shift(k)
    for w in C.ROLL_WINDOWS:
        f[f"S_ma{w}_gap"] = s - s.rolling(w).mean()      # distancia a la media móvil
        f[f"dS_vol{w}"] = ds.rolling(w).std()             # volatilidad del spread
        f[f"dS_mom{w}"] = s - s.shift(w)                  # momentum
    f["Z_Score"] = df["Z_Score"]
    f[f"dist_max{W}"] = s - s.rolling(W).max()
    f[f"dist_min{W}"] = s - s.rolling(W).min()
    for t in C.TICKERS:
        r = df[f"ln_{t}"].diff()
        for k in C.RET_LAGS:
            f[f"ret_{t}_lag{k}"] = r.shift(k)
        f[f"vol20_{t}"] = r.rolling(20).std()
    f["ret_rel_lag0"] = f[f"ret_{C.TICKER_Y}_lag0"] - f[f"ret_{C.TICKER_X}_lag0"]
    f["dow"] = df.index.dayofweek.astype("float64")

    for h in horizons:
        f[f"target_h{h}"] = s.shift(-h) - s   # único uso de información futura: el objetivo
    f["split"] = df["split"]
    return f


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if not c.startswith("target_") and c != "split"]


def assert_no_lookahead(df: pd.DataFrame, feats: pd.DataFrame, n_checks: int = 25,
                        seed: int = C.SEED) -> None:
    """Prueba empírica de causalidad: recalcular features truncando la serie en ``t``
    debe dar exactamente las mismas features en ``t``."""
    rng = np.random.default_rng(seed)
    cols = feature_columns(feats)
    valid_idx = feats.dropna(subset=cols).index
    for t in rng.choice(valid_idx[:-1], size=min(n_checks, len(valid_idx) - 1), replace=False):
        trunc = build_features(df.loc[:t])
        a = trunc.loc[t, cols].astype(float).to_numpy()
        b = feats.loc[t, cols].astype(float).to_numpy()
        if not np.allclose(a, b, equal_nan=True):
            bad = [c for c, x, y in zip(cols, a, b) if not np.isclose(x, y, equal_nan=True)]
            raise AssertionError(f"Look-ahead detectado en {t}: {bad}")
