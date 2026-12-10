# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Validación temporal, métricas, pruebas de robustez y gráficos (Sección 1c).

* Métricas puntuales out-of-sample: RMSE, MAE, RMSE/MAE relativos al Random
  Walk (U de Theil), acierto direccional, cobertura y ancho de intervalos.
* Diebold-Mariano (con corrección de Harvey-Leybourne-Newbold) contra el RW.
* Backtest de Monte Carlo: PIT, CRPS, *pinball loss*, cobertura de bandas
  P5-P95 / P25-P75 y Brier de la probabilidad de reversión.
* Robustez: serie sintética sin reversión (mundo nulo) y prueba de
  permutación del objetivo de LightGBM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import models as M

# =============================================================================
# Métricas puntuales
# =============================================================================
def attach_actuals(fc: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """Agrega ``S_t`` (origen) y ``S_{t+h}`` (realizado) a cada pronóstico."""
    pos = s.index.get_indexer(fc["origin"])
    tgt = pos + fc["h"].to_numpy()
    ok = tgt < len(s)
    out = fc.loc[ok].copy()
    out["s_origin"] = s.to_numpy()[pos[ok]]
    out["actual"] = s.to_numpy()[tgt[ok]]
    out["target_date"] = s.index[tgt[ok]]
    out["error"] = out["actual"] - out["forecast"]
    return out


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float, float]:
    """DM con pérdida cuadrática; H0: igual precisión. Devuelve (estadístico,
    p bilateral, p unilateral 'modelo 1 mejor que modelo 2')."""
    return dm_on_losses(e1 ** 2, e2 ** 2, h)


def dm_on_losses(l1: np.ndarray, l2: np.ndarray, h: int) -> tuple[float, float, float]:
    """DM sobre pérdidas arbitrarias (p. ej. CRPS); h-1 autocovarianzas (Newey-West)."""
    d = np.asarray(l1) - np.asarray(l2)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p2 = 2 * stats.t.sf(abs(stat), df=n - 1)
    p1 = stats.t.cdf(stat, df=n - 1)
    return float(stat), float(p2), float(p1)


def point_metrics(fca: pd.DataFrame, benchmark: str = "RW") -> pd.DataFrame:
    """Tabla de métricas por (h, modelo). ``fca`` viene de ``attach_actuals``."""
    rows = []
    for h, g in fca.groupby("h"):
        bench = g[g.model == benchmark].set_index("origin")
        for model, gm in g.groupby("model", sort=False):
            gm = gm.set_index("origin")
            common = bench.index.intersection(gm.index)
            gm = gm.loc[common]
            e = gm["error"].to_numpy()
            eb = bench.loc[common, "error"].to_numpy()
            rmse, mae = np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e))
            rmse_b, mae_b = np.sqrt(np.mean(eb ** 2)), np.mean(np.abs(eb))
            move_true = gm["actual"] - gm["s_origin"]
            move_pred = gm["forecast"] - gm["s_origin"]
            dir_acc = (np.mean(np.sign(move_true) == np.sign(move_pred))
                       if np.any(move_pred != 0) else np.nan)
            has_int = gm["lower"].notna().all()
            cover = np.mean((gm["actual"] >= gm["lower"]) & (gm["actual"] <= gm["upper"])) \
                if has_int else np.nan
            width = np.mean(gm["upper"] - gm["lower"]) if has_int else np.nan
            dm, p2, p1 = (np.nan, np.nan, np.nan) if model == benchmark \
                else diebold_mariano(e, eb, int(h))
            rows.append({"h": h, "modelo": model, "n": len(e), "RMSE": rmse, "MAE": mae,
                         "RMSE_rel_RW": rmse / rmse_b, "MAE_rel_RW": mae / mae_b,
                         "acierto_direccional": dir_acc, "cobertura_IC95": cover,
                         "ancho_IC95": width, "DM_stat": dm, "DM_p_bilateral": p2,
                         "DM_p_mejor_que_RW": p1, "sesgo_medio": float(np.mean(e))})
    return pd.DataFrame(rows)


# =============================================================================
# Monte Carlo: backtest probabilístico
# =============================================================================
def crps_samples(samples: np.ndarray, y: float) -> float:
    x = np.sort(samples)
    m = len(x)
    term1 = np.mean(np.abs(x - y))
    term2 = np.sum((2 * np.arange(1, m + 1) - m - 1) * x) / (m ** 2)
    return float(term1 - term2)


def pinball(samples: np.ndarray, y: float, qs=C.MC_QUANTILES) -> float:
    qv = np.quantile(samples, qs)
    u = y - qv
    return float(np.mean(np.maximum(np.asarray(qs) * u, (np.asarray(qs) - 1) * u)))


def mc_backtest(engines: dict, s: pd.Series, z: pd.Series, origins: pd.DatetimeIndex,
                H: int = C.MC_HORIZON, n_paths: int = C.MC_PATHS,
                seed: int = C.SEED) -> pd.DataFrame:
    """Evalúa cada motor de simulación en orígenes del tramo de evaluación.

    ``engines``: nombre -> callable(origin, H, M, seed) que devuelve (M, H).
    En cada origen ``t`` solo se usa información ``<= t``; el valor realizado
    ``S_{t+H}`` y la trayectoria realizada de z se usan solo para puntuar.
    """
    W = C.ZSCORE_WINDOW
    sv, zv = s.to_numpy(), z.to_numpy()
    rows = []
    for k, t in enumerate(origins):
        i = s.index.get_loc(t)
        if i + H >= len(s):
            continue
        y = sv[i + H]
        realized_fp = M.first_passage(zv[i + 1:i + H + 1][None, :])[0]
        hist = sv[i - W + 2:i + 1]
        for name, sim in engines.items():
            paths = sim(t, H, n_paths, seed + k)
            term = paths[:, -1]
            q = np.quantile(term, C.MC_QUANTILES)
            zp = M.zscore_paths(hist, paths, W)
            pr = M.reversion_probabilities(zp)
            rows.append({
                "origin": t, "motor": name, "S_t": sv[i], "z_t": zv[i], "S_t+H": y,
                **{f"P{int(100 * a)}": b for a, b in zip(C.MC_QUANTILES, q)},
                "PIT": float(np.mean(term <= y)), "CRPS": crps_samples(term, y),
                "pinball": pinball(term, y),
                "en_P5_P95": bool(q[0] <= y <= q[-1]), "en_P25_P75": bool(q[1] <= y <= q[3]),
                "P_reversion": pr["P_reversion"], "P_stop": pr["P_stop"],
                "reversion_realizada": int(realized_fp == 1),
            })
    return pd.DataFrame(rows)


def mc_backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        hi = g[g["z_t"].abs() >= C.Z_ENTRY]
        return pd.Series({
            "n_origenes": len(g),
            "CRPS_medio": g["CRPS"].mean(),
            "pinball_medio": g["pinball"].mean(),
            "cobertura_P5_P95 (nominal 0.90)": g["en_P5_P95"].mean(),
            "cobertura_P25_P75 (nominal 0.50)": g["en_P25_P75"].mean(),
            "PIT_KS_p": stats.kstest(g["PIT"], "uniform").pvalue,
            "Brier_reversion": np.mean((g["P_reversion"] - g["reversion_realizada"]) ** 2),
            "P_reversion_media": g["P_reversion"].mean(),
            "freq_reversion_real": g["reversion_realizada"].mean(),
            "n_|z|>=2": len(hi),
            "Brier_reversion_|z|>=2": np.mean((hi["P_reversion"] - hi["reversion_realizada"]) ** 2)
            if len(hi) else np.nan,
        })
    return bt.groupby("motor", sort=False).apply(agg, include_groups=False).reset_index()


def mc_crps_dm(bt: pd.DataFrame, benchmark: str = "MC RW (bootstrap iid)",
               H: int = C.MC_HORIZON, step: int = C.MC_EVAL_STEP) -> pd.DataFrame:
    """DM sobre el CRPS de cada motor vs. el motor nulo. Los orígenes están cada
    ``step`` ruedas con horizonte H, por lo que los errores se solapan: se usan
    ceil(H/step) rezagos en la varianza de largo plazo."""
    lag = int(np.ceil(H / step))
    b = bt[bt.motor == benchmark].set_index("origin")["CRPS"]
    rows = []
    for eng, g in bt.groupby("motor", sort=False):
        if eng == benchmark:
            continue
        a = g.set_index("origin")["CRPS"].loc[b.index]
        stat, p2, p1 = dm_on_losses(a.to_numpy(), b.to_numpy(), lag)
        rows.append({"motor": eng, "vs": benchmark, "CRPS_motor": a.mean(), "CRPS_nulo": b.mean(),
                     "mejora_%": 100 * (1 - a.mean() / b.mean()), "DM_stat": stat,
                     "p_bilateral": p2, "p_mejor_que_nulo": p1, "n": len(a)})
    return pd.DataFrame(rows)


def mc_sensitivity(sim, origin, history: np.ndarray, H: int = C.MC_HORIZON,
                   sizes=C.MC_SENSITIVITY_PATHS, seeds=C.MC_SENSITIVITY_SEEDS) -> pd.DataFrame:
    """Convergencia: cuantiles terminales y P(reversión) para varios M y semillas."""
    rows = []
    for m in sizes:
        for sd in seeds:
            paths = sim(origin, H, m, sd)
            q = np.quantile(paths[:, -1], C.MC_QUANTILES)
            pr = M.reversion_probabilities(M.zscore_paths(history, paths))
            rows.append({"M": m, "seed": sd,
                         **{f"P{int(100 * a)}": b for a, b in zip(C.MC_QUANTILES, q)},
                         "media": paths[:, -1].mean(), **pr})
    raw = pd.DataFrame(rows)
    summ = raw.groupby("M").agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return raw, summ.drop(columns=["seed_mean", "seed_std"]).reset_index()


# =============================================================================
# Robustez
# =============================================================================
def lgbm_permutation_test(lgbm: M.LGBMForecaster, feats: pd.DataFrame, s: pd.Series,
                          fit_end, eval_origins, n_perm: int = 30,
                          seed: int = C.SEED) -> tuple[pd.DataFrame, dict]:
    """Reentrena LightGBM con el objetivo permutado (rompe toda relación
    feature -> objetivo) y compara su RMSE out-of-sample con el del modelo real."""
    import lightgbm as lgb

    tgt = f"target_h{lgbm.h}"
    rows = M.training_rows(feats, fit_end, lgbm.h, lgbm.cols)
    X, y = feats.loc[rows, lgbm.cols], feats.loc[rows, tgt].to_numpy()
    Xe, ye = feats.loc[eval_origins, lgbm.cols], feats.loc[eval_origins, tgt].to_numpy()
    ok = ~np.isnan(ye)
    real = float(np.sqrt(np.mean((lgbm.model.predict(Xe[ok]) - ye[ok]) ** 2)))
    rng = np.random.default_rng(seed)
    p = {**C.LGBM_BASE_PARAMS, **lgbm.params, "n_estimators": lgbm.n_estimators}
    perm = []
    for _ in range(n_perm):
        m = lgb.LGBMRegressor(**p).fit(X, rng.permutation(y))
        perm.append(float(np.sqrt(np.mean((m.predict(Xe[ok]) - ye[ok]) ** 2))))
    perm = np.array(perm)
    rw = float(np.sqrt(np.mean(ye[ok] ** 2)))
    summary = {"h": lgbm.h, "RMSE_real": real, "RMSE_RW": rw,
               "RMSE_perm_media": perm.mean(), "RMSE_perm_p5": np.quantile(perm, 0.05),
               "p_valor_perm": float((1 + np.sum(perm <= real)) / (1 + n_perm)),
               "n_perm": n_perm}
    return pd.DataFrame({"RMSE_permutado": perm}), summary


def synthetic_prices(index: pd.DatetimeIndex, vol: dict, p0: dict, seed: int) -> pd.DataFrame:
    """Dos caminatas aleatorias log-normales independientes (mundo sin cointegración)."""
    rng = np.random.default_rng(seed)
    out = {}
    for t in C.TICKERS:
        lr = rng.normal(0.0, vol[t], size=len(index))
        lr[0] = 0.0
        out[f"Close_{t}"] = p0[t] * np.exp(np.cumsum(lr))
    df = pd.DataFrame(out, index=index)
    df.index.name = "Date"
    return df


# =============================================================================
# Gráficos
# =============================================================================
PALETTE = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
           "magenta": "#ee7fac", "violet": "#6a4ce2", "red": "#ec4647",
           "ink": "#191919", "ink2": "#666666", "grid": "#e5e5e5", "band": "#cce3fd"}
SPLIT_SHADE = {"train": "#ffffff", "valid": "#f4f4f4", "test": "#e9e9e9"}


def set_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": PALETTE["ink2"], "axes.labelcolor": PALETTE["ink"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.6,
        "xtick.color": PALETTE["ink2"], "ytick.color": PALETTE["ink2"],
        "lines.linewidth": 1.4, "legend.frameon": False,
    })


def _shade_splits(ax, labels: pd.Series, text: bool = True) -> None:
    for part in ("valid", "test"):
        idx = labels.index[labels == part]
        if len(idx):
            ax.axvspan(idx[0], idx[-1], color=SPLIT_SHADE[part], zorder=0, lw=0)
            if text:
                ax.text(idx[0], 1.0, f" {part}", transform=ax.get_xaxis_transform(),
                        va="top", ha="left", fontsize=8, color=PALETTE["ink2"])


def save(fig, name: str):
    path = C.FIGURES / f"{name}.png"
    fig.savefig(path)
    return path


def plot_prices(df: pd.DataFrame, labels: pd.Series):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax = axes[0]
    _shade_splits(ax, labels)
    ax.plot(df.index, df[f"Close_{C.TICKER_Y}"], color=PALETTE["blue"], label=C.TICKER_Y)
    ax.plot(df.index, df[f"Close_{C.TICKER_X}"], color=PALETTE["orange"], label=C.TICKER_X)
    ax.set_yscale("log")
    ax.set_ylabel("Cierre ajustado (USD, escala log)")
    ax.set_title("Precios de cierre ajustados diarios")
    ax.legend(loc="upper left")
    ax = axes[1]
    _shade_splits(ax, labels, text=False)
    base = df[[f"Close_{t}" for t in C.TICKERS]].iloc[0]
    for t, c in zip(C.TICKERS, ("blue", "orange")):
        ax.plot(df.index, 100 * df[f"Close_{t}"] / base[f"Close_{t}"], color=PALETTE[c], label=t)
    ax.set_yscale("log")
    ax.set_ylabel("Índice (base 100 = ene-2016, log)")
    ax.set_title("Desempeño relativo (base 100)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_spread(df: pd.DataFrame, labels: pd.Series, hedge):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax = axes[0]
    _shade_splits(ax, labels)
    ax.plot(df.index, df["Log_Spread"], color=PALETTE["blue"],
            label=f"S_t (β train = {hedge.beta:.3f})")
    ax.axhline(df.loc[labels == "train", "Log_Spread"].mean(), color=PALETTE["ink2"],
               ls="--", lw=0.8, label="media de S_t en train")
    ax.set_ylabel("ln AVGO − β ln MRVL")
    ax.set_title("Spread logarítmico")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    _shade_splits(ax, labels, text=False)
    ax.plot(df.index, df["Z_Score"], color=PALETTE["blue"], lw=0.9)
    for v, ls in ((C.Z_ENTRY, "--"), (C.Z_STOP, ":")):
        ax.axhline(v, color=PALETTE["red"], ls=ls, lw=0.8)
        ax.axhline(-v, color=PALETTE["red"], ls=ls, lw=0.8)
    ax.axhspan(-C.Z_EXIT, C.Z_EXIT, color=PALETTE["band"], alpha=0.6, lw=0)
    ax.set_ylabel(f"z-score (W={C.ZSCORE_WINDOW})")
    ax.set_title("Z-score causal (bandas: ±0.5 salida, ±2 entrada, ±3.5 stop)")
    ax = axes[2]
    _shade_splits(ax, labels, text=False)
    ax.plot(df.index, df["beta_rolling"], color=PALETTE["blue"], lw=1.0, label="β móvil 252 d")
    ax.axhline(hedge.beta, color=PALETTE["ink2"], ls="--", lw=0.8, label="β fijo (train)")
    ax.set_ylabel("β")
    ax.set_title("Hedge ratio: fijo vs. móvil")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_acf_pacf(x: pd.Series, title: str, lags: int = 30):
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    plot_acf(x.dropna(), lags=lags, ax=axes[0], zero=False, color=PALETTE["blue"],
             vlines_kwargs={"colors": PALETTE["blue"]})
    plot_pacf(x.dropna(), lags=lags, ax=axes[1], zero=False, method="ywm",
              color=PALETTE["blue"], vlines_kwargs={"colors": PALETTE["blue"]})
    axes[0].set_title(f"ACF — {title}")
    axes[1].set_title(f"PACF — {title}")
    fig.tight_layout()
    return fig


def plot_residual_diagnostics(resid: np.ndarray, title: str):
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf

    r = np.asarray(resid)
    rs = (r - r.mean()) / r.std(ddof=1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes[0, 0].plot(rs, color=PALETTE["blue"], lw=0.6)
    axes[0, 0].set_title("Residuos estandarizados")
    axes[0, 1].hist(rs, bins=60, density=True, color=PALETTE["blue"], alpha=0.8,
                    edgecolor="white", linewidth=0.5)
    g = np.linspace(-5, 5, 200)
    axes[0, 1].plot(g, stats.norm.pdf(g), color=PALETTE["orange"], label="N(0,1)")
    axes[0, 1].set_xlim(-6, 6)
    axes[0, 1].legend()
    axes[0, 1].set_title("Histograma vs. normal")
    stats.probplot(rs, dist="norm", plot=axes[1, 0])
    axes[1, 0].get_lines()[0].set(color=PALETTE["blue"], markersize=2)
    axes[1, 0].get_lines()[1].set(color=PALETTE["orange"])
    axes[1, 0].set_title("Q-Q normal")
    plot_acf(rs ** 2, lags=30, ax=axes[1, 1], zero=False, color=PALETTE["blue"],
             vlines_kwargs={"colors": PALETTE["blue"]})
    axes[1, 1].set_title("ACF de residuos² (heterocedasticidad)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_forecasts(fca: pd.DataFrame, h: int, models: list[str], title: str):
    import matplotlib.pyplot as plt

    g = fca[fca.h == h]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"]]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1]})
    ax = axes[0]
    ref = g[g.model == models[0]].sort_values("target_date")
    if ref["lower"].notna().all():
        ax.fill_between(ref["target_date"], ref["lower"], ref["upper"],
                        color=PALETTE["band"], lw=0, label=f"IC 95% {models[0]}")
    ax.plot(ref["target_date"], ref["actual"], color=PALETTE["ink"], lw=1.1, label="Real")
    for m, c in zip(models, colors):
        gm = g[g.model == m].sort_values("target_date")
        ax.plot(gm["target_date"], gm["forecast"], color=c, lw=0.9, label=m)
    ax.set_ylabel("S_{t+h}")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax = axes[1]
    for m, c in zip(models, colors):
        gm = g[g.model == m].sort_values("target_date")
        ax.plot(gm["target_date"], np.cumsum(gm["error"] ** 2), color=c, label=m)
    ax.set_ylabel("Σ error² acumulado")
    ax.set_title("Error cuadrático acumulado (menor es mejor)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_importance(imp: pd.DataFrame, title: str, top: int = 15, col: str = "gain_pct",
                    xlabel: str = "% de la ganancia total"):
    import matplotlib.pyplot as plt

    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.2))
    ax.barh(d["feature"], d[col], color=PALETTE["blue"], height=0.7)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_mc_fan(s: pd.Series, paths: np.ndarray, origin, title: str,
                n_show: int = 60, lookback: int = 120, seed: int = C.SEED):
    import matplotlib.pyplot as plt

    hist = s.loc[:origin].iloc[-lookback:]
    H = paths.shape[1]
    fut = pd.bdate_range(origin, periods=H + 1)      # incluye el origen: el abanico nace en S_T
    paths = np.concatenate([np.full((len(paths), 1), float(s.loc[origin])), paths], axis=1)
    q = np.quantile(paths, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i in rng.choice(len(paths), size=min(n_show, len(paths)), replace=False):
        ax.plot(fut, paths[i], color=PALETTE["blue"], lw=0.4, alpha=0.25)
    ax.fill_between(fut, q[0], q[4], color=PALETTE["band"], alpha=0.7, lw=0, label="P5–P95")
    ax.fill_between(fut, q[1], q[3], color="#84b9f3", alpha=0.7, lw=0, label="P25–P75")
    ax.plot(fut, q[2], color=PALETTE["blue"], lw=1.6, label="Mediana")
    ax.plot(hist.index, hist, color=PALETTE["ink"], lw=1.2, label="Histórico")
    ax.set_ylabel("S_t")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_mc_terminal(sims: dict, title: str):
    import matplotlib.pyplot as plt

    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"]]
    # Eje recortado al 99 % central del conjunto: unas pocas trayectorias con
    # colas t muy pesadas (GARCH) estirarían el eje y aplastarían el histograma.
    pooled = np.concatenate([p[:, -1] for p in sims.values()])
    lo, hi = np.quantile(pooled, [0.005, 0.995])
    fig, ax = plt.subplots(figsize=(9, 4))
    for (name, p), c in zip(sims.items(), colors):
        term = p[:, -1]
        ax.hist(term[(term >= lo) & (term <= hi)], bins=60, range=(lo, hi), density=True,
                histtype="step", lw=1.6, color=c, label=name)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("S_{T+H}")
    ax.set_ylabel("Densidad")
    ax.set_title(f"{title}\n(eje recortado al 99 % central de las trayectorias)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_mc_convergence(raw: pd.DataFrame, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for col, c in (("P5", "blue"), ("P50", "orange"), ("P95", "aqua")):
        g = raw.groupby("M")[col]
        axes[0].errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", ms=5,
                         capsize=3, color=PALETTE[c], label=col)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("M (trayectorias)")
    axes[0].set_ylabel("Cuantil de S_{T+H}")
    axes[0].set_title("Cuantiles terminales (media ± d.e. entre semillas)")
    axes[0].legend(fontsize=8)
    g = raw.groupby("M")["P_reversion"]
    axes[1].errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", ms=5, capsize=3,
                     color=PALETTE["blue"])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("M (trayectorias)")
    axes[1].set_ylabel("P(|z|≤0.5 antes de |z|≥3.5)")
    axes[1].set_title("Probabilidad de reversión")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pit(bt: pd.DataFrame, title: str):
    import matplotlib.pyplot as plt

    engines = list(dict.fromkeys(bt["motor"]))
    ncol = min(3, len(engines))
    nrow = int(np.ceil(len(engines) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), sharey=True,
                             squeeze=False)
    for ax in axes.ravel()[len(engines):]:
        ax.set_visible(False)
    for ax, e in zip(axes.ravel(), engines):
        ax.hist(bt.loc[bt.motor == e, "PIT"], bins=10, range=(0, 1), density=True,
                color=PALETTE["blue"], edgecolor="white", linewidth=1)
        ax.axhline(1, color=PALETTE["ink2"], ls="--", lw=0.8)
        ax.set_title(e, fontsize=9)
        ax.set_xlabel("PIT")
    for row in axes:
        row[0].set_ylabel("Densidad (uniforme = calibrado)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_garch_volatility(garch, dS: pd.Series, labels: pd.Series):
    """Volatilidad condicional GARCH (un paso adelante) frente al desvío móvil
    de 60 días. Parámetros del ajuste train+validation: en test es fuera de muestra."""
    import matplotlib.pyplot as plt

    sig = np.sqrt(garch.sigma2_next)
    roll = dS.rolling(C.ZSCORE_WINDOW).std()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _shade_splits(ax, labels)
    ax.plot(sig.index, sig, color=PALETTE["blue"], lw=0.8,
            label=f"σ_(t+1|t) {garch.label}")
    ax.plot(roll.index, roll, color=PALETTE["orange"], lw=1.0,
            label=f"Desvío móvil {C.ZSCORE_WINDOW} d de ΔS")
    ax.axhline(np.sqrt(garch.sigma2_uncond), color=PALETTE["ink2"], ls="--", lw=0.8,
               label="Volatilidad incondicional GARCH")
    ax.set_ylabel("Volatilidad diaria de ΔS")
    ax.set_title(f"Volatilidad condicional {garch.label} (ajuste hasta {garch.fit_end.date()})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_mc_backtest_bands(bt: pd.DataFrame, s: pd.Series, engine: str, H: int, title: str):
    import matplotlib.pyplot as plt

    g = bt[bt.motor == engine].copy()
    pos = s.index.get_indexer(g["origin"]) + H
    g["target_date"] = s.index[pos]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(g["target_date"], g["P5"], g["P95"], color=PALETTE["band"], lw=0,
                    label="P5–P95 simulado", step="mid")
    ax.fill_between(g["target_date"], g["P25"], g["P75"], color="#84b9f3", lw=0,
                    label="P25–P75 simulado", step="mid")
    s_eval = s.loc[g["target_date"].min():g["target_date"].max()]
    ax.plot(s_eval.index, s_eval, color=PALETTE["ink"], lw=1.0, label="S real")
    ax.set_title(title)
    ax.set_ylabel("S_{t+H}")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_metric_bars(metrics: pd.DataFrame, title: str):
    import matplotlib.pyplot as plt

    hs = sorted(metrics["h"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(5 * len(hs), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, hs):
        d = metrics[metrics.h == h]
        ax.barh(d["modelo"], d["RMSE_rel_RW"], color=PALETTE["blue"], height=0.6)
        ax.axvline(1, color=PALETTE["red"], ls="--", lw=0.9)
        for y, v in enumerate(d["RMSE_rel_RW"]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color=PALETTE["ink"])
        ax.set_title(f"h = {h}")
        ax.set_xlabel("RMSE / RMSE(RW)  (<1 mejora al RW)")
        ax.grid(axis="y", visible=False)
        lo = min(0.95, d["RMSE_rel_RW"].min() - 0.02)
        ax.set_xlim(lo, max(1.05, d["RMSE_rel_RW"].max() + 0.05))
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pairs(spreads: dict):
    """Small multiples: spread de cada par con β de train (escalas propias)."""
    import matplotlib.pyplot as plt

    n = len(spreads)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.2 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, (s, labels, beta)) in zip(axes, spreads.items()):
        _shade_splits(ax, labels)
        ax.plot(s.index, s, color=PALETTE["blue"], lw=0.9)
        ax.axhline(s[labels == "train"].mean(), color=PALETTE["ink2"], ls="--", lw=0.8)
        ax.set_title(f"{name} — β = {beta:.3f}", fontsize=10)
        ax.set_ylabel("S_t")
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Spread logarítmico por par (línea punteada: media de train)", fontweight="bold")
    fig.tight_layout()
    return fig
