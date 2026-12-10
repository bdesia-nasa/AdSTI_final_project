# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Orquestador end-to-end del proyecto AVGO vs. MRVL.

Etapas (cada notebook ejecuta las suyas; ``run_all`` ejecuta todas):

1. ``prepare_data``  -> datos alineados, beta (train), spread, z-score, features, pruebas.
2. ``fit_models``    -> órdenes ARIMA y distribución GARCH (train), tuning LightGBM
                        (validación) y dos fases:
                        * fase *valid*: modelos ajustados con train, evaluados en validación;
                        * fase *test*:  modelos re-ajustados con train+validación
                          (mismos órdenes/hiperparámetros), evaluados en test.
3. ``forward_monte_carlo`` -> trayectorias desde el último dato y sensibilidad a M.
4. ``evaluate``      -> métricas out-of-sample, Diebold-Mariano, backtest de Monte Carlo.
5. ``robustness``    -> prueba de permutación de LightGBM y mundo nulo sintético.

Uso:  python -m src.pipeline
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch
from statsmodels.stats.stattools import jarque_bera

from . import config as C
from . import data_loader as DL
from . import evaluation as E
from . import features as F
from . import models as M

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=FutureWarning)


def save_table(df: pd.DataFrame, name: str, index: bool = False, floatfmt: str = ".4g") -> None:
    """Guarda ``outputs/tables/<name>.csv`` y ``.md`` (para el informe)."""
    df.to_csv(C.TABLES / f"{name}.csv", index=index)
    (C.TABLES / f"{name}.md").write_text(
        df.to_markdown(index=index, floatfmt=floatfmt), encoding="utf-8")


# =============================================================================
# 1. Datos
# =============================================================================
@dataclass
class Data:
    prices: pd.DataFrame
    labels: pd.Series
    logp: pd.DataFrame
    hedge: F.HedgeFit
    df: pd.DataFrame
    feats: pd.DataFrame
    cols: list
    d: int
    tables: dict = field(default_factory=dict)

    @property
    def S(self) -> pd.Series:
        return self.df["Log_Spread"]


def prepare_data(refresh: bool = False, prices: pd.DataFrame | None = None,
                 save: bool = True, beta: float | None = None) -> Data:
    """``beta``: si se informa, fija el hedge ratio a priori (p. ej. β = 1 para dos
    clases de acción de la misma empresa); si no, OLS solo con train."""
    report = None
    if prices is None:
        prices, report = DL.load_prices(refresh=refresh, save=save)
    labels = DL.split_labels(prices.index)
    logp = F.log_prices(prices)
    hedge = F.estimate_hedge_ratio(logp, C.TRAIN_END)          # solo train
    if beta is not None:
        from dataclasses import replace
        hedge = replace(hedge, beta=float(beta), beta_se=0.0)
    df = F.build_spread_frame(prices, hedge, labels)
    feats = F.build_features(df)
    cols = F.feature_columns(feats)
    d = F.integration_order(df.loc[labels == "train", "Log_Spread"])

    t = {}
    if report is not None:
        t["01_limpieza_datos"] = report.to_frame()
    t["02_cortes_cronologicos"] = DL.split_summary(prices)
    t["03_hedge_ratio_train"] = hedge.to_series().to_frame("valor").reset_index() \
        .rename(columns={"index": "parametro"})
    st = F.stationarity_table(logp, df["Log_Spread"], labels)
    rb = df.loc[df["beta_rolling"].notna(), "Log_Spread_rolling_beta"]
    st = pd.concat([st, pd.DataFrame([
        F.adf_test(rb, "S_t con β móvil (muestra completa)", "c")])], ignore_index=True)
    t["04_pruebas_estacionariedad"] = st
    t["05_ljung_box_dS_train"] = F.ljung_box(df.loc[labels == "train", "Delta_Spread"],
                                             "ΔS_t (train)")
    desc = df.groupby("split", sort=False)[["Log_Spread", "Delta_Spread", "Z_Score"]] \
        .describe().T.reset_index().rename(columns={"level_0": "variable", "level_1": "estadistico"})
    t["06_descriptivos_por_tramo"] = desc
    t["07_vida_media_reversion"] = pd.DataFrame([
        {"tramo": p, "vida_media_dias": F.half_life(df.loc[labels == p, "Log_Spread"]),
         "deriva_media_dS": df.loc[labels == p, "Delta_Spread"].mean(),
         "vol_diaria_dS": df.loc[labels == p, "Delta_Spread"].std()}
        for p in ("train", "valid", "test")])
    data = Data(prices, labels, logp, hedge, df, feats, cols, d, t)
    if save:
        df.to_csv(C.DATA_PROCESSED / "spread.csv")
        feats.to_csv(C.DATA_PROCESSED / "features.csv")
        for k, v in t.items():
            save_table(v, k)
    return data


ATTRIBUTE_DOCS = {
    "Date": ("Índice de fechas hábiles comunes (intersección NYSE/Nasdaq)", "Yahoo Finance"),
    f"Close_{C.TICKER_Y}": ("Cierre ajustado por splits y dividendos de Broadcom", "Yahoo Finance (Adj Close)"),
    f"Close_{C.TICKER_X}": ("Cierre ajustado por splits y dividendos de Marvell", "Yahoo Finance (Adj Close)"),
    f"ln_{C.TICKER_Y}": ("Logaritmo natural del cierre ajustado", "ln(Close_AVGO)"),
    f"ln_{C.TICKER_X}": ("Logaritmo natural del cierre ajustado", "ln(Close_MRVL)"),
    "Log_Spread": ("Spread logarítmico S_t", "ln AVGO − β·ln MRVL, β por OLS solo en train"),
    "Delta_Spread": ("Primera diferencia ΔS_t", "S_t − S_{t−1}"),
    "Z_Score": ("z-score causal del spread", f"(S_t − media)/desvío en ventana [t−{C.ZSCORE_WINDOW - 1}, t]"),
    "beta_rolling": ("β móvil (robustez)", f"OLS móvil {C.ROLLING_BETA_WINDOW} d en [t−W, t−1]"),
    "Log_Spread_rolling_beta": ("Spread con β móvil (robustez)", "ln AVGO − β_rolling·ln MRVL"),
    "split": ("Tramo cronológico", f"train ≤ {C.TRAIN_END} < valid ≤ {C.VALID_END} < test"),
    "S_lag{k}": ("Rezago k del spread (k ∈ %s)" % (C.LAGS,), "S_{t−k}"),
    "dS_lag{k}": ("Rezago k de ΔS", "ΔS_{t−k}"),
    "S_ma{w}_gap": ("Distancia a la media móvil (w ∈ %s)" % (C.ROLL_WINDOWS,), "S_t − media(S_{t−w+1..t})"),
    "dS_vol{w}": ("Volatilidad móvil del spread", "desvío(ΔS_{t−w+1..t})"),
    "dS_mom{w}": ("Momentum del spread", "S_t − S_{t−w}"),
    f"dist_max{C.ZSCORE_WINDOW}": ("Distancia al máximo de W días", "S_t − max(S_{t−W+1..t})"),
    f"dist_min{C.ZSCORE_WINDOW}": ("Distancia al mínimo de W días", "S_t − min(S_{t−W+1..t})"),
    "ret_{ticker}_lag{k}": ("Retorno log rezagado (k ∈ %s)" % (C.RET_LAGS,), "ln P_{t−k} − ln P_{t−k−1}"),
    "vol20_{ticker}": ("Volatilidad 20 d de cada acción", "desvío de retornos log en [t−19, t]"),
    "ret_rel_lag0": ("Retorno relativo AVGO − MRVL en t", "ret_AVGO_lag0 − ret_MRVL_lag0"),
    "dow": ("Día de la semana (0 = lunes)", "calendario"),
    "target_h{h}": ("Objetivo LightGBM (h ∈ %s)" % (C.HORIZONS,), "S_{t+h} − S_t (único campo con futuro)"),
    "sigma_GARCH": ("Volatilidad condicional σ_{t+1|t} de ΔS (GARCH)",
                    "recursión GARCH(1,1) con parámetros del tramo de ajuste"),
    "paths[M, H]": ("Trayectorias simuladas de S (Monte Carlo)",
                    f"bootstrap/FHS de residuos ARIMA o GARCH, M={C.MC_PATHS}, H={C.MC_HORIZON}"),
}
DERIVED_TYPES = {"sigma_GARCH": "float64 (Series)", "paths[M, H]": "float64 (ndarray)"}


def attribute_table(data: Data, save: bool = True) -> pd.DataFrame:
    """Tabla de atributos para el informe (sección 2b): descripción, origen y tipo."""
    import re

    dtypes = {"Date": str(data.df.index.dtype)}
    dtypes.update({c: str(t) for c, t in data.df.dtypes.items()})
    dtypes.update({c: str(t) for c, t in data.feats.dtypes.items()})
    rows = []
    for key, (desc, origin) in ATTRIBUTE_DOCS.items():
        pat = re.escape(key).replace(r"\{ticker\}", "(%s)" % "|".join(C.TICKERS))
        pat = "^" + re.sub(r"\\\{[a-z]+\\\}", r"[0-9]+", pat) + "$"
        hits = [c for c in dtypes if re.match(pat, c)]
        if key in DERIVED_TYPES:
            rows.append({"atributo": key, "descripcion": desc, "origen": origin,
                         "tipo": DERIVED_TYPES[key], "n_columnas": 1})
            continue
        rows.append({"atributo": key, "descripcion": desc, "origen": origin,
                     "tipo": ", ".join(sorted({dtypes[c] for c in hits})) or "-",
                     "n_columnas": len(hits)})
    t = pd.DataFrame(rows)
    if save:
        save_table(t, "00_atributos")
    return t


# =============================================================================
# 2. Modelos
# =============================================================================
@dataclass
class Phase:
    name: str
    fit_end: pd.Timestamp
    origins: pd.DatetimeIndex
    arima: M.ArimaModel
    arima_mr: M.ArimaModel
    rw: M.RandomWalk
    rwd: M.RandomWalk
    garch: M.GarchModel
    lgbm: dict
    forecasts: pd.DataFrame   # con valores reales (attach_actuals)

    def engines(self, s: pd.Series, vol: pd.Series) -> dict:
        """Motores de Monte Carlo disponibles en esta fase.

        ``vol`` es el desvío móvil causal de ΔS (ventana [t-59, t]) usado por
        el motor FHS para reescalar los residuos a la volatilidad vigente.
        """
        return {
            f"MC {self.arima.label}": self.arima.simulate,
            f"MC {self.arima.label} FHS": lambda t, H, n, sd: self.arima.simulate(
                t, H, n, sd, vol_scale=float(vol.loc[t])),
            f"MC {self.arima_mr.label}": self.arima_mr.simulate,
            f"MC {self.garch.label}": self.garch.simulate,
            "MC RW (bootstrap iid)": lambda t, H, n, sd: self.rw.simulate(float(s.loc[t]), H, n, sd),
        }


@dataclass
class Models:
    spec: M.ArimaSpec
    spec_mr: M.ArimaSpec
    order_table: pd.DataFrame
    order_table_mr: pd.DataFrame
    lgbm_tuned: dict
    phases: dict
    tables: dict = field(default_factory=dict)
    garch_dist: str = "t"
    garch_table: pd.DataFrame | None = None


def _fit_phase(data: Data, name: str, fit_end: str, spec, spec_mr, tuned: dict,
               garch_dist: str) -> Phase:
    S = data.S
    s_fit = S.loc[:fit_end]
    arima = M.ArimaModel(spec).fit(s_fit).filter(S)
    arima_mr = M.ArimaModel(spec_mr).fit(s_fit).filter(S)
    rw = M.RandomWalk(drift=False).fit(s_fit)
    rwd = M.RandomWalk(drift=True).fit(s_fit)
    garch = M.GarchModel(garch_dist).fit(s_fit).filter(S)
    lg = {}
    for h, t in tuned.items():
        m = M.LGBMForecaster(h, data.cols, params=t.params, n_estimators=t.n_estimators)
        lg[h] = m.fit(data.feats, fit_end)

    origins = data.labels.index[data.labels == name]
    fc = [arima.forecast(origins), arima_mr.forecast(origins),
          rw.forecast(S, origins), rwd.forecast(S, origins), garch.forecast(origins)]
    fc += [lg[h].forecast(data.feats, S, origins) for h in lg]
    fc = pd.concat(fc, ignore_index=True)
    # Si el protocolo ya eligió d=0, ambos ARIMA coinciden: se conserva uno.
    fc = fc.drop_duplicates(subset=["origin", "h", "model"])
    fca = E.attach_actuals(fc, S)
    # El objetivo debe caer dentro del mismo tramo evaluado.
    fca = fca[data.labels.loc[fca["target_date"]].to_numpy() == name].reset_index(drop=True)
    return Phase(name, pd.Timestamp(fit_end), origins, arima, arima_mr, rw, rwd, garch, lg, fca)


def garch_diagnostics(model: M.GarchModel) -> pd.DataFrame:
    """Residuos estandarizados η_t = ε_t/σ_t: si el GARCH captura la
    heterocedasticidad, η y η² no deben tener autocorrelación ni efecto ARCH."""
    z = model.std_resid
    serie = f"η {model.label}"
    lb = F.ljung_box(z, serie, lags=(5, 10, 20))
    lb2 = F.ljung_box(z ** 2, f"η² {model.label}", lags=(5, 10, 20))
    jb, jb_p, skew, kurt = jarque_bera(z)
    arch, arch_p, _, _ = het_arch(z, nlags=10)
    extra = pd.DataFrame([
        {"serie": serie, "lag": "-", "estadistico": jb, "p_valor": jb_p,
         "conclusion": f"Jarque-Bera: {'no normal' if jb_p < 0.05 else 'normal'} "
                       f"(asimetría {skew:.2f}, curtosis {kurt:.1f})"},
        {"serie": serie, "lag": 10, "estadistico": arch, "p_valor": arch_p,
         "conclusion": "ARCH-LM: " + ("queda heterocedasticidad" if arch_p < 0.05
                                      else "sin efecto ARCH remanente")},
    ])
    return pd.concat([lb.assign(lag=lb["lag"].astype(str)),
                      lb2.assign(lag=lb2["lag"].astype(str)), extra], ignore_index=True)


def residual_diagnostics(model: M.ArimaModel) -> pd.DataFrame:
    r = model.fit_resid
    k = model.spec.p + model.spec.q
    lb = F.ljung_box(r, f"residuos {model.label}", lags=(5, 10, 20), model_df=k)
    jb, jb_p, skew, kurt = jarque_bera(r)
    arch, arch_p, _, _ = het_arch(r, nlags=10)
    extra = pd.DataFrame([
        {"serie": f"residuos {model.label}", "lag": "-", "estadistico": jb, "p_valor": jb_p,
         "conclusion": f"Jarque-Bera: {'no normal' if jb_p < 0.05 else 'normal'} "
                       f"(asimetría {skew:.2f}, curtosis {kurt:.1f})"},
        {"serie": f"residuos {model.label}", "lag": 10, "estadistico": arch, "p_valor": arch_p,
         "conclusion": "ARCH-LM: " + ("heterocedasticidad condicional" if arch_p < 0.05
                                      else "sin efecto ARCH")},
    ])
    return pd.concat([lb.assign(lag=lb["lag"].astype(str)), extra], ignore_index=True)


def fit_models(data: Data, save: bool = True) -> Models:
    S_train = data.S.loc[:C.TRAIN_END]
    order_tab, spec = M.arima_order_search(S_train, data.d)       # protocolo: d por ADF
    order_tab_mr, spec_mr = M.arima_order_search(S_train, 0)      # hipótesis de reversión
    garch_tab, garch_dist = M.garch_dist_search(S_train)            # distribución por BIC
    tuned = {h: M.LGBMForecaster(h, data.cols).tune(data.feats, C.TRAIN_END, C.VALID_END)
             for h in C.HORIZONS}
    phases = {
        "valid": _fit_phase(data, "valid", C.TRAIN_END, spec, spec_mr, tuned, garch_dist),
        "test": _fit_phase(data, "test", C.VALID_END, spec, spec_mr, tuned, garch_dist),
    }
    t = {}
    t["08_arima_seleccion_orden_d%d" % data.d] = order_tab.head(10)
    t["08b_arima_seleccion_orden_d0"] = order_tab_mr.head(10)
    pv = phases["valid"]
    t["09_arima_parametros"] = pd.concat([
        pv.arima.params_table().assign(modelo=pv.arima.label, ajuste="train"),
        pv.arima_mr.params_table().assign(modelo=pv.arima_mr.label, ajuste="train"),
        phases["test"].arima.params_table().assign(modelo=pv.arima.label, ajuste="train+valid"),
        phases["test"].arima_mr.params_table().assign(modelo=pv.arima_mr.label,
                                                      ajuste="train+valid"),
    ]).reset_index()
    t["10_arima_diagnostico_residuos"] = pd.concat(
        [residual_diagnostics(pv.arima), residual_diagnostics(pv.arima_mr)], ignore_index=True)
    t["08c_garch_seleccion_distribucion"] = garch_tab
    t["09b_garch_parametros"] = pd.concat([
        pv.garch.params_table().assign(modelo=pv.garch.label, ajuste="train"),
        phases["test"].garch.params_table().assign(modelo=pv.garch.label, ajuste="train+valid"),
    ]).reset_index()
    t["10b_garch_diagnostico_residuos"] = garch_diagnostics(pv.garch)
    t["13b_garch_recursion_vs_arch"] = pd.DataFrame([
        {"modelo": ph.garch.label, "fase": ph.name, "convergencia": ph.garch.converged,
         "max_abs_diff_sigma": ph.garch.recursion_check()} for ph in phases.values()])
    t["11_lgbm_tuning_validacion"] = pd.concat(
        [v.tuning.assign(h=h) for h, v in tuned.items()], ignore_index=True)
    t["12_lgbm_importancia_h1"] = phases["test"].lgbm[1].importance()
    t["12b_lgbm_importancia_h5"] = phases["test"].lgbm[5].importance()
    t["13_recursion_vs_kalman"] = pd.DataFrame([
        {"modelo": m.label, "fase": ph.name,
         "max_abs_diff_h1": m.onestep_check(ph.origins[:-1])}
        for ph in phases.values() for m in (ph.arima, ph.arima_mr)])
    mods = Models(spec, spec_mr, order_tab, order_tab_mr, tuned, phases, t,
                  garch_dist=garch_dist, garch_table=garch_tab)
    if save:
        for k, v in t.items():
            save_table(v, k)
        for name, ph in phases.items():
            ph.forecasts.to_csv(C.DATA_PROCESSED / f"forecasts_{name}.csv", index=False)
    return mods


# =============================================================================
# 3. Monte Carlo hacia adelante y sensibilidad
# =============================================================================
@dataclass
class ForwardMC:
    origin: pd.Timestamp
    z0: float
    paths: dict
    quantiles: pd.DataFrame
    probs: pd.DataFrame
    sens_raw: pd.DataFrame
    sens_summary: pd.DataFrame
    models: dict


def forward_monte_carlo(data: Data, mods: Models, save: bool = True) -> ForwardMC:
    """Simula H ruedas desde el último dato con modelos re-ajustados en toda la
    muestra (no se evalúa nada aquí: es la proyección vigente)."""
    S = data.S
    origin = S.index[-1]
    arima = M.ArimaModel(mods.spec).fit(S).filter(S)
    arima_mr = M.ArimaModel(mods.spec_mr).fit(S).filter(S)
    rw = M.RandomWalk(drift=False).fit(S)
    garch = M.GarchModel(mods.garch_dist).fit(S).filter(S)
    sims = {
        f"MC {arima.label}": arima.simulate(origin, C.MC_HORIZON, C.MC_PATHS, C.SEED),
        f"MC {arima.label} FHS": arima.simulate(
            origin, C.MC_HORIZON, C.MC_PATHS, C.SEED,
            vol_scale=float(data.feats[f"dS_vol{C.ZSCORE_WINDOW}"].iloc[-1])),
        f"MC {arima_mr.label}": arima_mr.simulate(origin, C.MC_HORIZON, C.MC_PATHS, C.SEED),
        f"MC {garch.label}": garch.simulate(origin, C.MC_HORIZON, C.MC_PATHS, C.SEED),
        "MC RW (bootstrap iid)": rw.simulate(float(S.iloc[-1]), C.MC_HORIZON, C.MC_PATHS, C.SEED),
    }
    hist = S.iloc[-(C.ZSCORE_WINDOW - 1):].to_numpy()
    qrows, prows = [], []
    for name, p in sims.items():
        q = M.mc_quantiles(p).reset_index()
        qrows.append(q[q.h.isin([1, 5, 10, C.MC_HORIZON])].assign(motor=name))
        prows.append({"motor": name, "S_T": float(S.iloc[-1]),
                      "z_T": float(data.df["Z_Score"].iloc[-1]),
                      "media_S_T+H": float(p[:, -1].mean()),
                      **M.reversion_probabilities(M.zscore_paths(hist, p))})
    raw, summ = E.mc_sensitivity(arima.simulate, origin, hist)
    out = ForwardMC(origin, float(data.df["Z_Score"].iloc[-1]), sims,
                    pd.concat(qrows, ignore_index=True), pd.DataFrame(prows), raw, summ,
                    {"arima": arima, "arima_mr": arima_mr, "rw": rw, "garch": garch})
    if save:
        save_table(out.quantiles, "14_mc_cuantiles_forward")
        save_table(out.probs, "15_mc_prob_reversion_forward")
        save_table(out.sens_summary, "16_mc_sensibilidad_M")
        np.savez_compressed(C.DATA_PROCESSED / "mc_forward_paths.npz",
                            **{k.replace(" ", "_"): v for k, v in sims.items()})
    return out


# =============================================================================
# 4. Evaluación
# =============================================================================
@dataclass
class Evaluation:
    metrics: dict
    mc_bt: pd.DataFrame
    mc_summary: pd.DataFrame
    perm_importance: pd.DataFrame
    mc_crps_dm: pd.DataFrame


def evaluate(data: Data, mods: Models, save: bool = True) -> Evaluation:
    from sklearn.inspection import permutation_importance

    metrics = {name: E.point_metrics(ph.forecasts) for name, ph in mods.phases.items()}
    pt = mods.phases["test"]
    mc_orig = pt.origins[::C.MC_EVAL_STEP]
    bt = E.mc_backtest(pt.engines(data.S, data.feats[f"dS_vol{C.ZSCORE_WINDOW}"]), data.S, data.df["Z_Score"], mc_orig)
    summ = E.mc_backtest_summary(bt)
    crps_dm = E.mc_crps_dm(bt)

    lg = pt.lgbm[1]
    ev = pt.origins[data.feats.loc[pt.origins, "target_h1"].notna().to_numpy()]
    ev = ev[data.labels.loc[ev].to_numpy() == "test"][:-1]
    pi = permutation_importance(lg.model, data.feats.loc[ev, lg.cols],
                                data.feats.loc[ev, "target_h1"], n_repeats=20,
                                random_state=C.SEED, scoring="neg_mean_squared_error")
    pimp = pd.DataFrame({"feature": lg.cols, "aumento_MSE": pi.importances_mean,
                         "std": pi.importances_std}) \
        .sort_values("aumento_MSE", ascending=False).reset_index(drop=True)
    out = Evaluation(metrics, bt, summ, pimp, crps_dm)
    if save:
        save_table(metrics["valid"], "17_metricas_validacion")
        save_table(metrics["test"], "18_metricas_test")
        save_table(summ, "19_mc_backtest_test")
        save_table(crps_dm, "19b_mc_crps_diebold_mariano")
        save_table(pimp.head(20), "20_lgbm_importancia_permutacion_test")
        bt.to_csv(C.DATA_PROCESSED / "mc_backtest_test.csv", index=False)
    return out


# =============================================================================
# 5. Robustez
# =============================================================================
def robustness(data: Data, mods: Models, n_perm: int = 30, synth_seeds=(0, 1, 2),
               save: bool = True) -> dict:
    pt = mods.phases["test"]
    perm_rows, perm_dist = [], {}
    for h, lg in pt.lgbm.items():
        ev = pt.origins[data.labels.loc[pt.origins].to_numpy() == "test"]
        dist, summ = E.lgbm_permutation_test(lg, data.feats, data.S, C.VALID_END, ev, n_perm)
        perm_rows.append(summ)
        perm_dist[h] = dist

    # Mundo nulo: dos caminatas aleatorias independientes con la volatilidad real.
    r = np.log(data.prices).diff().loc[:C.TRAIN_END]
    vol = {t: float(r[f"Close_{t}"].std()) for t in C.TICKERS}
    p0 = {t: float(data.prices[f"Close_{t}"].iloc[0]) for t in C.TICKERS}
    syn_rows = []
    for sd in synth_seeds:
        sp = E.synthetic_prices(data.prices.index, vol, p0, seed=1000 + sd)
        sdata = prepare_data(prices=sp, save=False)
        smods = fit_models(sdata, save=False)
        m = E.point_metrics(smods.phases["test"].forecasts)
        syn_rows.append(m.assign(semilla=sd, orden_arima=str(smods.spec),
                                 EG_p=sdata.tables["04_pruebas_estacionariedad"]
                                 .query("prueba == 'Engle-Granger'")["p_valor"].iloc[0]))
    syn = pd.concat(syn_rows, ignore_index=True)
    syn_summary = syn.groupby(["h", "modelo"], sort=False)[["RMSE_rel_RW", "DM_p_mejor_que_RW"]] \
        .agg(["mean", "min", "max"]).reset_index()
    syn_summary.columns = [" ".join(c).strip() for c in syn_summary.columns]
    out = {"perm": pd.DataFrame(perm_rows), "perm_dist": perm_dist,
           "synthetic": syn, "synthetic_summary": syn_summary}
    if save:
        save_table(out["perm"], "21_lgbm_prueba_permutacion")
        save_table(syn_summary, "22_mundo_nulo_sintetico")
    return out


# =============================================================================
# 6. Comparación con otros pares (control positivo y pares realistas)
# =============================================================================
def _pval(st: pd.DataFrame, serie: str, prueba: str = "ADF") -> float:
    m = st[(st["serie"] == serie) & (st["prueba"] == prueba)]
    return float(m["p_valor"].iloc[0]) if len(m) else np.nan


def pair_summary(y: str, x: str, kind: str,
                 beta: float | None = None) -> tuple[dict, pd.DataFrame, Data]:
    """Corre el mismo pipeline (datos → modelos → evaluación) para el par (y, x)
    sin escribir en las salidas del par principal. Devuelve una fila resumen,
    las métricas de test y los datos (para graficar)."""
    with C.use_pair(y, x):
        data = prepare_data(save=False, beta=beta)
        mods = fit_models(data, save=False)
        ev = evaluate(data, mods, save=False)
        st = data.tables["04_pruebas_estacionariedad"]
        m = ev.metrics["test"].set_index(["h", "modelo"])
        main, mr = str(mods.spec), str(mods.spec_mr)

        def rel(h, mod):
            return float(m.loc[(h, mod), "RMSE_rel_RW"]) if (h, mod) in m.index else np.nan

        def dmp(h, mod):
            return float(m.loc[(h, mod), "DM_p_mejor_que_RW"]) if (h, mod) in m.index else np.nan

        mc = ev.mc_summary.set_index("motor")
        dm = ev.mc_crps_dm.set_index("motor")
        fhs = f"MC {main} FHS"
        gl = mods.phases["test"].garch.label
        gm = f"MC {gl}"

        def cov(h, mod):
            return float(m.loc[(h, mod), "cobertura_IC95"]) if (h, mod) in m.index else np.nan
        row = {
            "par": f"{y}/{x}", "tipo": kind, "n": len(data.prices),
            "beta": data.hedge.beta, "beta_origen": "a priori" if beta is not None else "OLS train",
            "R2_train": data.hedge.r2,
            "EG_p_train": _pval(st, f"ln {C.TICKER_Y} ~ ln {C.TICKER_X} (train)", "Engle-Granger"),
            "ADF_p_S_train": _pval(st, "S_t (train)"),
            "ADF_p_S_valid": _pval(st, "S_t (valid)"),
            "ADF_p_S_test": _pval(st, "S_t (test)"),
            "vida_media_train_d": data.tables["07_vida_media_reversion"].set_index("tramo")
            .loc["train", "vida_media_dias"],
            "vol_dS_train": data.tables["07_vida_media_reversion"].set_index("tramo")
            .loc["train", "vol_diaria_dS"],
            "vol_dS_test": data.tables["07_vida_media_reversion"].set_index("tramo")
            .loc["test", "vol_diaria_dS"],
            "d": data.d, "ARIMA": main, "ARIMA_d0": mr,
            "RMSE_rel_ARIMA_h1": rel(1, main), "RMSE_rel_ARIMA_h5": rel(5, main),
            "DMp_ARIMA_h1": dmp(1, main), "DMp_ARIMA_h5": dmp(5, main),
            "RMSE_rel_ARIMAd0_h5": rel(5, mr), "DMp_ARIMAd0_h5": dmp(5, mr),
            "RMSE_rel_LGBM_h1": rel(1, "LightGBM"), "RMSE_rel_LGBM_h5": rel(5, "LightGBM"),
            "DMp_LGBM_h1": dmp(1, "LightGBM"), "DMp_LGBM_h5": dmp(5, "LightGBM"),
            "cob90_MC_ARIMA": mc.loc[f"MC {main}", "cobertura_P5_P95 (nominal 0.90)"],
            "cob90_MC_FHS": mc.loc[fhs, "cobertura_P5_P95 (nominal 0.90)"],
            "mejora_CRPS_FHS_%": dm.loc[fhs, "mejora_%"], "DMp_CRPS_FHS": dm.loc[fhs, "p_mejor_que_nulo"],
            "mejora_CRPS_ARIMA_%": dm.loc[f"MC {main}", "mejora_%"],
            "DMp_CRPS_ARIMA": dm.loc[f"MC {main}", "p_mejor_que_nulo"],
            "GARCH": gl, "cobIC95_ARIMA_h1": cov(1, main), "cobIC95_GARCH_h1": cov(1, gl),
            "cobIC95_ARIMA_h5": cov(5, main), "cobIC95_GARCH_h5": cov(5, gl),
            "cob90_MC_GARCH": mc.loc[gm, "cobertura_P5_P95 (nominal 0.90)"],
            "mejora_CRPS_GARCH_%": dm.loc[gm, "mejora_%"], "DMp_CRPS_GARCH": dm.loc[gm, "p_mejor_que_nulo"],
            "Brier_rev_ARIMA": mc.loc[f"MC {main}", "Brier_reversion"],
            "Brier_rev_RW": mc.loc["MC RW (bootstrap iid)", "Brier_reversion"],
            "freq_reversion_real": mc.loc["MC RW (bootstrap iid)", "freq_reversion_real"],
        }
        tm = ev.metrics["test"].assign(par=f"{y}/{x}", tipo=kind)
        # Media del spread por tramo: diagnostica desplazamientos del equilibrio.
        for part in ("train", "valid", "test"):
            row[f"media_S_{part}"] = float(data.S[data.labels == part].mean())
        row["desvio_media_test_en_sd_train"] = (row["media_S_test"] - row["media_S_train"]) / \
            float(data.S[data.labels == "train"].std())
    return row, tm, data


def compare_pairs(pairs=C.PAIRS_COMPARISON, save: bool = True) -> dict:
    rows, metrics, spreads = [], [], {}
    for y, x, kind, beta in pairs:
        log.info("Comparación de pares: %s/%s (%s)", y, x, kind)
        row, tm, d = pair_summary(y, x, kind, beta)
        rows.append(row)
        metrics.append(tm)
        spreads[f"{y}/{x} ({kind})"] = (d.S, d.labels, d.hedge.beta)
    summary = pd.DataFrame(rows)
    out = {"summary": summary, "metrics": pd.concat(metrics, ignore_index=True),
           "spreads": spreads}
    if save:
        save_table(summary, "23_comparacion_pares")
        save_table(out["metrics"], "24_metricas_test_por_par")
        E.set_style()
        E.save(E.plot_pairs(spreads), "17_pares_spreads")
    return out


# =============================================================================
# Figuras (compartidas por notebooks y run_all)
# =============================================================================
def figures_eda(data: Data) -> dict:
    E.set_style()
    tr = data.labels == "train"
    figs = {
        "01_precios": E.plot_prices(data.df, data.labels),
        "02_spread_zscore_beta": E.plot_spread(data.df, data.labels, data.hedge),
        "03_acf_pacf_spread_train": E.plot_acf_pacf(data.S[tr], "S_t (train)"),
        "04_acf_pacf_dspread_train": E.plot_acf_pacf(data.df.loc[tr, "Delta_Spread"],
                                                     "ΔS_t (train)"),
    }
    for k, f in figs.items():
        E.save(f, k)
    return figs


def figures_models(data: Data, mods: Models, fmc: ForwardMC) -> dict:
    E.set_style()
    pv = mods.phases["valid"]
    figs = {
        "05_residuos_arima": E.plot_residual_diagnostics(
            pv.arima.fit_resid, f"Diagnóstico de residuos {pv.arima.label} (train)"),
        "06_residuos_arima_d0": E.plot_residual_diagnostics(
            pv.arima_mr.fit_resid, f"Diagnóstico de residuos {pv.arima_mr.label} (train)"),
        "06b_residuos_garch": E.plot_residual_diagnostics(
            pv.garch.std_resid, f"Residuos estandarizados {pv.garch.label} (train)"),
        "06c_garch_volatilidad_condicional": E.plot_garch_volatility(
            mods.phases["test"].garch, data.df["Delta_Spread"], data.labels),
    }
    for i, (name, p) in enumerate(fmc.paths.items()):
        key = f"07_mc_fan_{i}_" + "_".join(name.split()[1:]).replace("(", "").replace(")", "") \
            .replace(",", "")
        figs[key] = E.plot_mc_fan(data.S, p, fmc.origin,
                                  f"{name}: {C.MC_PATHS} trayectorias, H={C.MC_HORIZON} "
                                  f"desde {fmc.origin.date()}")
    terminal = [f"MC {mods.spec}", f"MC {mods.spec} FHS", f"MC {fmc.models['garch'].label}"]
    figs["08_mc_distribucion_terminal"] = E.plot_mc_terminal(
        {k: fmc.paths[k] for k in terminal},
        f"Distribución simulada de S_(T+{C.MC_HORIZON}) desde {fmc.origin.date()}")
    figs["09_mc_convergencia"] = E.plot_mc_convergence(
        fmc.sens_raw, f"Convergencia de Monte Carlo ({mods.spec})")
    figs["10_lgbm_importancia_ganancia"] = E.plot_importance(
        mods.phases["test"].lgbm[1].importance(), "LightGBM h=1: importancia por ganancia")
    for k, f in figs.items():
        E.save(f, k)
    return figs


def figures_evaluation(data: Data, mods: Models, ev: Evaluation, rob: dict | None = None) -> dict:
    E.set_style()
    pt = mods.phases["test"]
    main = [pt.arima.label, "LightGBM", "RW"]
    figs = {}
    for name, ph in mods.phases.items():
        for h in C.HORIZONS:
            figs[f"11_pronosticos_{name}_h{h}"] = E.plot_forecasts(
                ph.forecasts, h, main, f"Pronósticos out-of-sample ({name}), h = {h}")
    figs["12_pronosticos_test_h5_arima_d0"] = E.plot_forecasts(
        pt.forecasts, 5, [pt.arima_mr.label, "RW+drift", "RW"],
        "Pronósticos test h = 5: hipótesis de reversión (d=0) vs. caminatas aleatorias")
    figs["13_rmse_relativo_test"] = E.plot_metric_bars(ev.metrics["test"],
                                                       "RMSE relativo al Random Walk (test)")
    figs["14_mc_pit_test"] = E.plot_pit(ev.mc_bt, f"PIT de S_(t+{C.MC_HORIZON}) en test")
    for i, eng in enumerate(dict.fromkeys(ev.mc_bt["motor"])):
        figs[f"15_mc_bandas_test_{i}"] = E.plot_mc_backtest_bands(
            ev.mc_bt, data.S, eng, C.MC_HORIZON, f"Backtest {eng}: bandas a H={C.MC_HORIZON} vs. real")
    figs["16_lgbm_importancia_permutacion"] = E.plot_importance(
        ev.perm_importance, "LightGBM h=1: importancia por permutación (test)",
        col="aumento_MSE", xlabel="Aumento del MSE al permutar")
    for k, f in figs.items():
        E.save(f, k)
    return figs


def run_all(refresh: bool = False) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    data = prepare_data(refresh=refresh)
    F.assert_no_lookahead(data.df, data.feats)
    mods = fit_models(data)
    fmc = forward_monte_carlo(data, mods)
    ev = evaluate(data, mods)
    rob = robustness(data, mods)
    pairs = compare_pairs()
    import matplotlib.pyplot as plt
    for fn in (lambda: figures_eda(data), lambda: figures_models(data, mods, fmc),
               lambda: figures_evaluation(data, mods, ev, rob)):
        fn()
        plt.close("all")
    return {"data": data, "models": mods, "forward_mc": fmc, "evaluation": ev, "robustness": rob,
            "pairs": pairs}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    res = run_all()
    pd.set_option("display.width", 200)
    print(res["evaluation"].metrics["test"].round(4).to_string())
    print(res["evaluation"].mc_summary.round(4).to_string())
