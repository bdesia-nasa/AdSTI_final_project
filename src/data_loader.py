# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Descarga, alineación de fechas, limpieza y cortes cronológicos (Sección 1a).

Flujo:
1. ``download_ticker``: intenta Yahoo Finance (``yfinance``) con reintentos;
   si falla, intenta Stooq; si ambos fallan, usa la copia en ``data/raw``.
   La primera descarga exitosa se guarda en ``data/raw/<TICKER>.csv`` y las
   ejecuciones posteriores leen ese archivo (respaldo reproducible).
2. ``align_prices``: intersección de fechas hábiles, eliminación de duplicados
   y ``NaN`` y verificación de consistencia de precios ajustados.
3. ``split_chronological``: cortes train / validation / test por fecha,
   sin mezclar observaciones (ningún ``shuffle``).
"""
from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

RAW_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


class DataSourceError(RuntimeError):
    """Ninguna fuente (Yahoo, Stooq, caché local) devolvió datos válidos."""


# -----------------------------------------------------------------------------
# Fuentes
# -----------------------------------------------------------------------------
def _from_yahoo(ticker: str, start: str, end: str, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker, start=start, end=end, interval="1d",
                auto_adjust=False, actions=False, progress=False, threads=False,
            )
            if df is None or df.empty:
                raise DataSourceError(f"Yahoo devolvió un DataFrame vacío para {ticker}")
            if isinstance(df.columns, pd.MultiIndex):  # yfinance >= 0.2.5x
                df = df.xs(ticker, axis=1, level=-1)
            df = df[[c for c in RAW_COLUMNS if c in df.columns]]
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "Date"
            return df
        except Exception as err:  # red, rate-limit, cambios de API
            last_err = err
            log.warning("Yahoo %s intento %d/%d falló: %s", ticker, attempt, retries, err)
            time.sleep(2 * attempt)
    raise DataSourceError(f"Yahoo falló para {ticker}: {last_err}")


def _from_stooq(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Respaldo: Stooq entrega precios ya ajustados por splits y dividendos."""
    import requests

    url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"], index_col="Date")
    if df.empty or "Close" not in df.columns:
        raise DataSourceError(f"Stooq no devolvió datos para {ticker}")
    df["Adj Close"] = df["Close"]
    df = df.loc[(df.index >= start) & (df.index < end), RAW_COLUMNS]
    return df


def raw_path(ticker: str):
    return C.DATA_RAW / f"{ticker}.csv"


def download_ticker(ticker: str, start: str = C.START_DATE, end: str = C.END_DATE,
                    refresh: bool = False) -> pd.DataFrame:
    """Devuelve OHLCV diario de ``ticker`` usando caché > Yahoo > Stooq."""
    path = raw_path(ticker)
    if path.exists() and not refresh:
        log.info("Usando caché local %s", path)
        return pd.read_csv(path, parse_dates=["Date"], index_col="Date")

    errors = []
    for name, fn in (("yahoo", _from_yahoo), ("stooq", _from_stooq)):
        try:
            df = fn(ticker, start, end)
            df.attrs["source"] = name
            df.to_csv(path)
            log.info("%s descargado desde %s (%d filas) -> %s", ticker, name, len(df), path)
            return df
        except Exception as err:
            errors.append(f"{name}: {err}")
            log.warning("Fuente %s falló para %s: %s", name, ticker, err)

    if path.exists():  # refresh=True pero sin red: se usa el respaldo
        log.warning("Todas las fuentes fallaron; se usa el respaldo %s", path)
        return pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    raise DataSourceError(f"No hay datos para {ticker}: " + " | ".join(errors))


# -----------------------------------------------------------------------------
# Limpieza y alineación
# -----------------------------------------------------------------------------
@dataclass
class CleaningReport:
    rows_raw: dict
    duplicates_removed: dict
    nan_removed: dict
    nonpositive_removed: dict
    rows_only_in_one: dict
    rows_aligned: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    max_abs_log_return: dict
    adj_ratio_range: dict

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for t in C.TICKERS:
            rows.append({
                "ticker": t,
                "filas_descargadas": self.rows_raw[t],
                "duplicados_eliminados": self.duplicates_removed[t],
                "nan_eliminados": self.nan_removed[t],
                "precios_no_positivos": self.nonpositive_removed[t],
                "fechas_sin_contraparte": self.rows_only_in_one[t],
                "filas_alineadas": self.rows_aligned,
                "max_|ret_log|": round(self.max_abs_log_return[t], 4),
                "AdjClose/Close min": round(self.adj_ratio_range[t][0], 4),
                "AdjClose/Close max": round(self.adj_ratio_range[t][1], 4),
                "desde": self.first_date.date(),
                "hasta": self.last_date.date(),
            })
        return pd.DataFrame(rows)


def _clean_one(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
    df = df.sort_index()
    n_dup = int(df.index.duplicated(keep="last").sum())
    df = df[~df.index.duplicated(keep="last")]
    n_nan = int(df["Adj Close"].isna().sum())
    df = df.dropna(subset=["Adj Close"])
    bad = df["Adj Close"] <= 0
    n_bad = int(bad.sum())
    df = df[~bad]
    return df, n_dup, n_nan, n_bad


def align_prices(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, CleaningReport]:
    """Alinea ambos activos en la intersección de fechas hábiles.

    Devuelve un DataFrame con ``Close_AVGO`` y ``Close_MRVL`` (cierres
    ajustados por splits y dividendos) y un reporte de limpieza.
    """
    cleaned, dup, nan, bad, ratio = {}, {}, {}, {}, {}
    for t in C.TICKERS:
        df, dup[t], nan[t], bad[t] = _clean_one(raw[t])
        r = (df["Adj Close"] / df["Close"]).replace([np.inf, -np.inf], np.nan).dropna()
        ratio[t] = (float(r.min()), float(r.max()))
        cleaned[t] = df

    idx = cleaned[C.TICKER_Y].index.intersection(cleaned[C.TICKER_X].index)
    only = {t: int(len(cleaned[t].index.difference(idx))) for t in C.TICKERS}
    prices = pd.DataFrame(
        {f"Close_{t}": cleaned[t].loc[idx, "Adj Close"].astype("float64") for t in C.TICKERS},
        index=idx,
    ).sort_index()
    prices.index.name = "Date"

    logret = np.log(prices).diff().abs().max()
    report = CleaningReport(
        rows_raw={t: len(raw[t]) for t in C.TICKERS},
        duplicates_removed=dup, nan_removed=nan, nonpositive_removed=bad,
        rows_only_in_one=only, rows_aligned=len(prices),
        first_date=prices.index[0], last_date=prices.index[-1],
        max_abs_log_return={t: float(logret[f"Close_{t}"]) for t in C.TICKERS},
        adj_ratio_range=ratio,
    )
    # Un salto diario > 50 % en log sugiere un split no ajustado.
    for t, v in report.max_abs_log_return.items():
        if v > 0.5:
            log.warning("%s tiene un |retorno log| diario de %.2f: revisar ajuste por split", t, v)
    return prices, report


def load_prices(refresh: bool = False, save: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    raw = {t: download_ticker(t, refresh=refresh) for t in C.TICKERS}
    prices, report = align_prices(raw)
    if save:
        prices.to_csv(C.DATA_PROCESSED / "prices_aligned.csv")
    return prices, report


# -----------------------------------------------------------------------------
# Cortes cronológicos
# -----------------------------------------------------------------------------
def split_labels(index: pd.DatetimeIndex, train_end: str = C.TRAIN_END,
                 valid_end: str = C.VALID_END) -> pd.Series:
    """Etiqueta cada fecha como 'train', 'valid' o 'test' (cortes estrictos)."""
    lab = np.where(index <= pd.Timestamp(train_end), "train",
                   np.where(index <= pd.Timestamp(valid_end), "valid", "test"))
    return pd.Series(lab, index=index, name="split")


def split_chronological(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    lab = split_labels(df.index)
    parts = {k: df[lab == k] for k in ("train", "valid", "test")}
    assert parts["train"].index.max() < parts["valid"].index.min() < parts["test"].index.min()
    return parts


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = split_chronological(df)
    return pd.DataFrame([
        {"tramo": k, "desde": v.index.min().date(), "hasta": v.index.max().date(), "n": len(v)}
        for k, v in parts.items()
    ])
