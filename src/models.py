# Autor: Braian Desía (a1804) — Trabajo final, Análisis de Series de Tiempo I (CEIA-UBA)
"""Modelos: ARIMA/ARMA, LightGBM, GARCH(1,1), Monte Carlo y Random Walk.

Convenciones
------------
* ``S`` es el spread logarítmico en nivel, indexado por fecha.
* ARIMA(p, d, q) sobre ``S`` se implementa como ARMA(p, q) con constante
  sobre ``y = ΔS`` (si d = 1) o sobre ``y = S`` (si d = 0). Con d = 1 la
  constante es la deriva diaria del spread. Los parámetros se estiman una sola
  vez en la muestra de ajuste y luego **se mantienen fijos**: los pronósticos
  out-of-sample se obtienen filtrando (Kalman) la serie completa con esos
  parámetros, lo que en ``t`` solo usa observaciones ``<= t``.
* Los pronósticos multi-paso y las trayectorias de Monte Carlo comparten la
  misma recursión ARMA (``_arma_recursion``): con *shocks* nulos da la media
  condicional; con *shocks* remuestreados de los residuos da trayectorias.
* GARCH(1,1) modela la **varianza condicional** de ΔS (media constante). Sus
  parámetros también se estiman una sola vez y la varianza fuera de muestra se
  obtiene con la recursión GARCH con parámetros fijos (``GarchModel.filter``).
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import arma2ma

from . import config as C


# =============================================================================
# Utilidades comunes
# =============================================================================
def _to_y(s: pd.Series, d: int) -> pd.Series:
    return s.diff().dropna() if d == 1 else s.dropna()


def _fit_arma(y: np.ndarray, p: int, q: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(y, order=(p, 0, q), trend="c").fit()


def _arma_recursion(phi: np.ndarray, theta: np.ndarray, x_hist: np.ndarray,
                    e_hist: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    """Propaga ``x_t = Σ φ_i x_{t-i} + e_t + Σ θ_j e_{t-j}`` para N series en paralelo.

    x_hist: (N, p) últimos p valores (más antiguo primero); e_hist: (N, q);
    shocks: (N, H) innovaciones futuras (ceros para la media condicional).
    """
    p, q = len(phi), len(theta)
    N, H = shocks.shape
    xs = np.concatenate([x_hist.reshape(N, p), np.zeros((N, H))], axis=1)
    es = np.concatenate([e_hist.reshape(N, q), shocks], axis=1)
    for k in range(H):
        val = es[:, q + k].copy()
        for i in range(1, p + 1):
            val += phi[i - 1] * xs[:, p + k - i]
        for j in range(1, q + 1):
            val += theta[j - 1] * es[:, q + k - j]
        xs[:, p + k] = val
    return xs[:, p:]


# =============================================================================
# Modelo 1: ARIMA / ARMA
# =============================================================================
@dataclass
class ArimaSpec:
    p: int
    d: int
    q: int

    def __str__(self) -> str:
        return f"ARIMA({self.p},{self.d},{self.q})"


def arima_order_search(s_fit: pd.Series, d: int, max_p: int = C.ARIMA_MAX_P,
                       max_q: int = C.ARIMA_MAX_Q) -> tuple[pd.DataFrame, ArimaSpec]:
    """Grilla (p, q) por AIC/BIC sobre la muestra de ajuste. Se elige por BIC
    (más parsimonioso); el AIC se reporta como referencia."""
    y = _to_y(s_fit, d).to_numpy()
    rows = []
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        try:
            r = _fit_arma(y, p, q)
            rows.append({"p": p, "d": d, "q": q, "AIC": r.aic, "BIC": r.bic,
                         "loglik": r.llf, "converged": r.mle_retvals.get("converged", True)})
        except Exception as err:  # combinación no estimable
            rows.append({"p": p, "d": d, "q": q, "AIC": np.nan, "BIC": np.nan,
                         "loglik": np.nan, "converged": False, "error": str(err)})
    tab = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    best = tab.dropna(subset=["BIC"]).iloc[0]
    return tab, ArimaSpec(int(best.p), d, int(best.q))


@dataclass
class ArimaModel:
    spec: ArimaSpec
    res: object = None
    mu: float = np.nan
    phi: np.ndarray = field(default_factory=lambda: np.array([]))
    theta: np.ndarray = field(default_factory=lambda: np.array([]))
    sigma2: float = np.nan
    fit_resid: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_end: pd.Timestamp | None = None
    # estado filtrado sobre la serie completa (parámetros fijos)
    s_full: pd.Series | None = None
    y_full: pd.Series | None = None
    e_full: pd.Series | None = None

    @property
    def label(self) -> str:
        return str(self.spec)

    def fit(self, s_fit: pd.Series) -> "ArimaModel":
        y = _to_y(s_fit, self.spec.d)
        self.res = _fit_arma(y.to_numpy(), self.spec.p, self.spec.q)
        prm = dict(zip(self.res.param_names, self.res.params))
        self.mu = prm["const"]
        self.phi = np.array([prm[f"ar.L{i}"] for i in range(1, self.spec.p + 1)])
        self.theta = np.array([prm[f"ma.L{j}"] for j in range(1, self.spec.q + 1)])
        self.sigma2 = prm["sigma2"]
        self.fit_resid = np.asarray(self.res.resid)[max(self.spec.p, self.spec.q, 1):]
        self.fit_end = s_fit.index[-1]
        return self

    def params_table(self) -> pd.DataFrame:
        t = pd.DataFrame({"coef": self.res.params, "std_err": self.res.bse,
                          "z": self.res.tvalues, "p_valor": self.res.pvalues},
                         index=self.res.param_names)
        t.index.name = "parametro"
        return t

    def filter(self, s_full: pd.Series) -> "ArimaModel":
        """Filtra la serie completa con parámetros fijos (no re-estima)."""
        y = _to_y(s_full, self.spec.d)
        r = self.res.apply(y.to_numpy(), refit=False)
        self.s_full = s_full
        self.y_full = y
        self.e_full = pd.Series(np.asarray(r.resid), index=y.index)
        self._onestep = pd.Series(np.asarray(r.fittedvalues), index=y.index)
        return self

    # --- historia necesaria para la recursión en cada origen -----------------
    def _histories(self, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.spec.p, self.spec.q
        x = (self.y_full - self.mu).to_numpy()
        e = self.e_full.to_numpy()
        pos = self.y_full.index.get_indexer(origins)
        if (pos < max(p, q)).any():
            raise ValueError("Origen sin historia suficiente para la recursión ARMA")
        xh = np.stack([x[i - p + 1:i + 1] for i in pos]) if p else np.zeros((len(pos), 0))
        eh = np.stack([e[i - q + 1:i + 1] for i in pos]) if q else np.zeros((len(pos), 0))
        return xh, eh

    def _level(self, origins: pd.DatetimeIndex, y_paths: np.ndarray) -> np.ndarray:
        if self.spec.d == 1:
            s0 = self.s_full.loc[origins].to_numpy()[:, None]
            return s0 + np.cumsum(y_paths, axis=1)
        return y_paths

    def forecast(self, origins: pd.DatetimeIndex, horizons=C.HORIZONS,
                 alpha: float = 0.05) -> pd.DataFrame:
        """Pronóstico de ``S_{t+h}`` desde cada origen ``t`` con IC (1-alpha)."""
        from scipy.stats import norm

        H = max(horizons)
        xh, eh = self._histories(origins)
        x_path = _arma_recursion(self.phi, self.theta, xh, eh, np.zeros((len(origins), H)))
        lvl = self._level(origins, x_path + self.mu)
        psi = arma2ma(np.r_[1, -self.phi], np.r_[1, self.theta], lags=H)
        coef = np.cumsum(psi) if self.spec.d == 1 else psi
        sd = np.sqrt(self.sigma2 * np.cumsum(coef ** 2))
        zq = norm.ppf(1 - alpha / 2)
        out = []
        for h in horizons:
            f = lvl[:, h - 1]
            out.append(pd.DataFrame({
                "origin": origins, "h": h, "model": self.label, "forecast": f,
                "lower": f - zq * sd[h - 1], "upper": f + zq * sd[h - 1], "sd": sd[h - 1],
            }))
        return pd.concat(out, ignore_index=True)

    def onestep_check(self, origins: pd.DatetimeIndex) -> float:
        """Máx. diferencia entre la recursión propia (h=1) y el filtro de Kalman."""
        mine = self.forecast(origins, horizons=(1,))["forecast"].to_numpy()
        pos = self.y_full.index.get_indexer(origins) + 1
        ok = pos < len(self.y_full)
        kal = self._onestep.to_numpy()[pos[ok]]
        if self.spec.d == 1:
            kal = self.s_full.loc[origins[ok]].to_numpy() + kal
        return float(np.max(np.abs(mine[ok] - kal)))

    def simulate(self, origin: pd.Timestamp, H: int, M: int, seed: int,
                 method: str = "bootstrap", vol_scale: float | None = None) -> np.ndarray:
        """Monte Carlo: M trayectorias de ``S_{origin+1..origin+H}``.

        method='bootstrap' remuestrea (con reposición) los residuos del ajuste,
        centrados; 'gaussian' usa N(0, sigma2) como contraste.
        Si ``vol_scale`` se informa (*filtered historical simulation*), los
        residuos se estandarizan y se reescalan a esa volatilidad, que debe
        medirse con información ``<= origin`` (p. ej. desvío móvil de ΔS).
        """
        rng = np.random.default_rng(seed)
        if method == "bootstrap":
            pool = self.fit_resid - self.fit_resid.mean()
            if vol_scale is not None:
                pool = pool / pool.std(ddof=1) * vol_scale
            shocks = rng.choice(pool, size=(M, H), replace=True)
        else:
            shocks = rng.normal(0.0, np.sqrt(self.sigma2), size=(M, H))
        xh, eh = self._histories(pd.DatetimeIndex([origin]))
        xh, eh = np.repeat(xh, M, axis=0), np.repeat(eh, M, axis=0)
        x_path = _arma_recursion(self.phi, self.theta, xh, eh, shocks)
        y_path = x_path + self.mu
        if self.spec.d == 1:
            return float(self.s_full.loc[origin]) + np.cumsum(y_path, axis=1)
        return y_path


# =============================================================================
# Benchmark: Random Walk (con y sin deriva)
# =============================================================================
@dataclass
class RandomWalk:
    drift: bool = False
    mu: float = 0.0
    dS_fit: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def name(self) -> str:
        return "RW+drift" if self.drift else "RW"

    def fit(self, s_fit: pd.Series) -> "RandomWalk":
        self.dS_fit = s_fit.diff().dropna().to_numpy()
        self.mu = float(self.dS_fit.mean()) if self.drift else 0.0
        return self

    def forecast(self, s_full: pd.Series, origins: pd.DatetimeIndex,
                 horizons=C.HORIZONS, alpha: float = 0.05) -> pd.DataFrame:
        from scipy.stats import norm

        sd1 = float(np.std(self.dS_fit, ddof=1))
        zq = norm.ppf(1 - alpha / 2)
        s0 = s_full.loc[origins].to_numpy()
        out = []
        for h in horizons:
            f = s0 + h * self.mu
            sd = sd1 * np.sqrt(h)
            out.append(pd.DataFrame({"origin": origins, "h": h, "model": self.name,
                                     "forecast": f, "lower": f - zq * sd,
                                     "upper": f + zq * sd, "sd": sd}))
        return pd.concat(out, ignore_index=True)

    def simulate(self, s0: float, H: int, M: int, seed: int) -> np.ndarray:
        """Monte Carlo nulo: bootstrap i.i.d. de ΔS del ajuste (sin memoria ni reversión)."""
        rng = np.random.default_rng(seed)
        pool = self.dS_fit if self.drift else self.dS_fit - self.dS_fit.mean()
        return s0 + np.cumsum(rng.choice(pool, size=(M, H), replace=True), axis=1)


# =============================================================================
# Modelo 4: GARCH(1,1) sobre ΔS (volatilidad condicional)
# =============================================================================
#   ΔS_t = μ + ε_t,   ε_t = σ_t η_t,   σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
#   η_t ~ N(0, 1) o t de Student estandarizada (ν grados de libertad).
GARCH_SCALE = 100.0          # arch optimiza mejor con ΔS en puntos porcentuales
_DIST_LABEL = {"normal": "N", "t": "t"}


def _fit_garch(y_pct: pd.Series, dist: str):
    from arch import arch_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return arch_model(y_pct, mean="Constant", vol="GARCH", p=1, q=1, dist=dist,
                          rescale=False).fit(disp="off")


def garch_dist_search(s_fit: pd.Series, dists=C.GARCH_DISTS) -> tuple[pd.DataFrame, str]:
    """Elige la distribución de las innovaciones por BIC en la muestra de ajuste
    (mismo criterio que el orden ARIMA)."""
    y = GARCH_SCALE * s_fit.diff().dropna()
    rows = []
    for dist in dists:
        r = _fit_garch(y, dist)
        rows.append({"modelo": f"GARCH(1,1)-{_DIST_LABEL[dist]}", "dist": dist,
                     "AIC": r.aic, "BIC": r.bic, "loglik": r.loglikelihood,
                     "converged": r.convergence_flag == 0})
    tab = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    ok = tab[tab["converged"]]
    return tab, str((ok if len(ok) else tab).iloc[0]["dist"])


@dataclass
class GarchModel:
    dist: str = "t"
    res: object = None
    mu: float = np.nan
    omega: float = np.nan
    alpha: float = np.nan
    beta: float = np.nan
    nu: float = np.inf
    sigma2_0: float = np.nan
    std_resid: np.ndarray = field(default_factory=lambda: np.array([]))
    fit_end: pd.Timestamp | None = None
    converged: bool = True
    # estado filtrado sobre la serie completa (parámetros fijos)
    s_full: pd.Series | None = None
    sigma2: pd.Series | None = None        # Var(ΔS_t | F_{t-1}), indexada por t
    sigma2_next: pd.Series | None = None   # Var(ΔS_{t+1} | F_t), indexada por t

    @property
    def label(self) -> str:
        return f"GARCH(1,1)-{_DIST_LABEL[self.dist]}"

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def sigma2_uncond(self) -> float:
        return self.omega / (1 - self.persistence) if self.persistence < 1 else np.inf

    def fit(self, s_fit: pd.Series) -> "GarchModel":
        y = GARCH_SCALE * s_fit.diff().dropna()
        self.res = _fit_garch(y, self.dist)
        p, k = self.res.params, GARCH_SCALE
        self.mu, self.omega = p["mu"] / k, p["omega"] / k ** 2
        self.alpha, self.beta = p["alpha[1]"], p["beta[1]"]
        self.nu = float(p["nu"]) if "nu" in p else np.inf
        # Varianza inicial = la de arch en la primera observación (backcast con
        # el inicio de la muestra de ajuste: no usa información futura).
        self.sigma2_0 = float(self.res.conditional_volatility.iloc[0] / k) ** 2
        self.std_resid = self.res.std_resid.dropna().to_numpy()
        self.fit_end = s_fit.index[-1]
        self.converged = self.res.convergence_flag == 0
        return self

    def params_table(self) -> pd.DataFrame:
        """Parámetros en unidades de ΔS (μ y ω re-escalados) y medidas derivadas."""
        k = GARCH_SCALE
        scale = {"mu": 1 / k, "omega": 1 / k ** 2}
        t = pd.DataFrame({
            "coef": [v * scale.get(n, 1) for n, v in self.res.params.items()],
            "std_err": [v * scale.get(n, 1) for n, v in self.res.std_err.items()],
            "z": self.res.tvalues.to_numpy(), "p_valor": self.res.pvalues.to_numpy()},
            index=self.res.params.index)
        hl = np.log(0.5) / np.log(self.persistence) if 0 < self.persistence < 1 else np.inf
        extra = pd.DataFrame({"coef": [self.persistence, hl, np.sqrt(self.sigma2_uncond)]},
                             index=["persistencia α+β", "vida media de un shock de varianza (d)",
                                    "volatilidad incondicional diaria"])
        t = pd.concat([t, extra])
        t.index.name = "parametro"
        return t

    def filter(self, s_full: pd.Series) -> "GarchModel":
        """Recursión de la varianza condicional sobre toda la serie con
        parámetros fijos: ``σ²_{t+1}`` solo depende de ``ε_t`` y ``σ²_t``."""
        dS = s_full.diff().dropna()
        e = dS.to_numpy() - self.mu
        s2 = np.empty(len(e) + 1)
        s2[0] = self.sigma2_0
        for t in range(len(e)):
            s2[t + 1] = self.omega + self.alpha * e[t] ** 2 + self.beta * s2[t]
        self.s_full = s_full
        self.sigma2 = pd.Series(s2[:-1], index=dS.index)
        self.sigma2_next = pd.Series(s2[1:], index=dS.index)
        return self

    def recursion_check(self) -> float:
        """Máx. diferencia entre la volatilidad de la recursión propia y la de
        ``arch`` en la muestra de ajuste."""
        mine = np.sqrt(self.sigma2.loc[:self.fit_end].to_numpy())
        ref = self.res.conditional_volatility.to_numpy() / GARCH_SCALE
        return float(np.max(np.abs(mine - ref)))

    def _var_path(self, s2_next: np.ndarray, H: int) -> np.ndarray:
        """E[σ²_{t+k} | F_t], k = 1..H: v_1 = σ²_{t+1}, v_{k+1} = ω + (α+β) v_k."""
        v = np.empty((len(s2_next), H))
        v[:, 0] = s2_next
        for k in range(1, H):
            v[:, k] = self.omega + self.persistence * v[:, k - 1]
        return v

    def forecast(self, origins: pd.DatetimeIndex, horizons=C.HORIZONS,
                 alpha: float = 0.05) -> pd.DataFrame:
        """``S_{t+h} = S_t + h·μ``; IC con la varianza condicional acumulada
        Σ_{k=1..h} E[σ²_{t+k} | F_t] (aproximación normal)."""
        from scipy.stats import norm

        H = max(horizons)
        s0 = self.s_full.loc[origins].to_numpy()
        sd = np.sqrt(np.cumsum(self._var_path(self.sigma2_next.loc[origins].to_numpy(), H),
                               axis=1))
        zq = norm.ppf(1 - alpha / 2)
        out = []
        for h in horizons:
            f = s0 + h * self.mu
            out.append(pd.DataFrame({
                "origin": origins, "h": h, "model": self.label, "forecast": f,
                "lower": f - zq * sd[:, h - 1], "upper": f + zq * sd[:, h - 1],
                "sd": sd[:, h - 1]}))
        return pd.concat(out, ignore_index=True)

    def simulate(self, origin: pd.Timestamp, H: int, M: int, seed: int) -> np.ndarray:
        """Monte Carlo GARCH: la varianza de cada trayectoria se actualiza con
        sus propios shocks (agrupamiento de volatilidad dentro del horizonte)."""
        rng = np.random.default_rng(seed)
        if self.dist == "t":
            eta = rng.standard_t(self.nu, size=(M, H)) * np.sqrt((self.nu - 2) / self.nu)
        else:
            eta = rng.standard_normal((M, H))
        s2 = np.full(M, float(self.sigma2_next.loc[origin]))
        dS = np.empty((M, H))
        for k in range(H):
            eps = np.sqrt(s2) * eta[:, k]
            dS[:, k] = self.mu + eps
            s2 = self.omega + self.alpha * eps ** 2 + self.beta * s2
        return float(self.s_full.loc[origin]) + np.cumsum(dS, axis=1)


def synthetic_random_walk(n: int, sigma: float, seed: int, s0: float = 0.0,
                          index: pd.DatetimeIndex | None = None) -> pd.Series:
    """Serie sintética sin reversión a la media (para pruebas de robustez)."""
    rng = np.random.default_rng(seed)
    s = s0 + np.cumsum(rng.normal(0.0, sigma, size=n))
    return pd.Series(s, index=index, name="Log_Spread")


# =============================================================================
# Modelo 2: LightGBM
# =============================================================================
def training_rows(feats: pd.DataFrame, fit_end: str | pd.Timestamp, h: int,
                  cols: list[str]) -> pd.Index:
    """Filas utilizables para entrenar hasta ``fit_end`` con objetivo a h pasos.

    Se purgan las últimas h filas: su objetivo ``S_{t+h}`` cae después de
    ``fit_end`` y sería información del tramo siguiente.
    """
    idx = feats.index[feats.index <= pd.Timestamp(fit_end)]
    idx = idx[:-h] if h > 0 else idx
    sub = feats.loc[idx]
    return sub.dropna(subset=cols + [f"target_h{h}"]).index


@dataclass
class LGBMForecaster:
    h: int
    cols: list[str]
    params: dict = field(default_factory=dict)
    n_estimators: int = 0
    model: object = None
    tuning: pd.DataFrame | None = None

    def tune(self, feats: pd.DataFrame, train_end: str, valid_end: str,
             grid=C.LGBM_GRID) -> "LGBMForecaster":
        """Selecciona hiperparámetros y n_estimators con early stopping en validación.

        Entrena con train (purgado) y evalúa en validación, ambas en orden
        temporal. Ninguna fila de test interviene.
        """
        import lightgbm as lgb

        tgt = f"target_h{self.h}"
        tr = training_rows(feats, train_end, self.h, self.cols)
        va = training_rows(feats, valid_end, self.h, self.cols)
        va = va[va > pd.Timestamp(train_end)]
        rows = []
        best = (np.inf, None, None)
        for i, g in enumerate(grid):
            m = lgb.LGBMRegressor(**{**C.LGBM_BASE_PARAMS, **g})
            m.fit(feats.loc[tr, self.cols], feats.loc[tr, tgt],
                  eval_set=[(feats.loc[va, self.cols], feats.loc[va, tgt])],
                  eval_metric="l2",
                  callbacks=[lgb.early_stopping(C.LGBM_EARLY_STOPPING, verbose=False)])
            it = int(m.best_iteration_ or m.n_estimators)
            pred = m.predict(feats.loc[va, self.cols], num_iteration=it)
            rmse = float(np.sqrt(np.mean((pred - feats.loc[va, tgt]) ** 2)))
            rmse_rw = float(np.sqrt(np.mean(feats.loc[va, tgt] ** 2)))
            rows.append({"config": i, **g, "best_iteration": it, "rmse_valid": rmse,
                         "rmse_valid_RW": rmse_rw})
            if rmse < best[0]:
                best = (rmse, g, it)
        self.tuning = pd.DataFrame(rows)
        self.params, self.n_estimators = best[1], max(best[2], 1)
        return self

    def fit(self, feats: pd.DataFrame, fit_end: str | pd.Timestamp) -> "LGBMForecaster":
        import lightgbm as lgb

        rows = training_rows(feats, fit_end, self.h, self.cols)
        p = {**C.LGBM_BASE_PARAMS, **self.params, "n_estimators": self.n_estimators}
        self.model = lgb.LGBMRegressor(**p)
        self.model.fit(feats.loc[rows, self.cols], feats.loc[rows, f"target_h{self.h}"])
        self.fit_rows = rows
        return self

    def forecast(self, feats: pd.DataFrame, s_full: pd.Series,
                 origins: pd.DatetimeIndex) -> pd.DataFrame:
        X = feats.loc[origins, self.cols]
        pred = self.model.predict(X)
        return pd.DataFrame({"origin": origins, "h": self.h, "model": "LightGBM",
                             "forecast": s_full.loc[origins].to_numpy() + pred,
                             "lower": np.nan, "upper": np.nan, "sd": np.nan})

    def importance(self) -> pd.DataFrame:
        b = self.model.booster_
        return pd.DataFrame({
            "feature": self.cols,
            "gain": b.feature_importance("gain"),
            "split": b.feature_importance("split"),
        }).assign(gain_pct=lambda d: 100 * d.gain / d.gain.sum()) \
          .sort_values("gain", ascending=False).reset_index(drop=True)


# =============================================================================
# Modelo 3: Monte Carlo — resúmenes de trayectorias
# =============================================================================
def mc_quantiles(paths: np.ndarray, qs=C.MC_QUANTILES) -> pd.DataFrame:
    """Cuantiles por horizonte (filas h = 1..H, columnas P5..P95)."""
    q = np.quantile(paths, qs, axis=0).T
    return pd.DataFrame(q, columns=[f"P{int(100 * x)}" for x in qs],
                        index=pd.RangeIndex(1, paths.shape[1] + 1, name="h"))


def zscore_paths(history: np.ndarray, paths: np.ndarray,
                 window: int = C.ZSCORE_WINDOW) -> np.ndarray:
    """z-score causal a lo largo de cada trayectoria.

    ``history`` son los últimos ``window - 1`` valores observados de S
    (hasta el origen inclusive); en el paso k la ventana es
    ``[historia..., S_1..S_k]`` recortada a los últimos ``window`` valores.
    """
    M, H = paths.shape
    full = np.concatenate([np.tile(history, (M, 1)), paths], axis=1)
    L = len(history)
    z = np.empty((M, H))
    for k in range(H):
        win = full[:, L + k + 1 - window:L + k + 1]
        z[:, k] = (full[:, L + k] - win.mean(axis=1)) / win.std(axis=1, ddof=1)
    return z


def first_passage(z: np.ndarray, z_exit: float = C.Z_EXIT,
                  z_stop: float = C.Z_STOP) -> np.ndarray:
    """Por trayectoria: 1 = |z|<=exit antes que |z|>=stop, -1 = stop primero, 0 = ninguno."""
    M, H = z.shape
    hit_exit = np.abs(z) <= z_exit
    hit_stop = np.abs(z) >= z_stop
    t_exit = np.where(hit_exit.any(axis=1), hit_exit.argmax(axis=1), H)
    t_stop = np.where(hit_stop.any(axis=1), hit_stop.argmax(axis=1), H)
    out = np.zeros(M, dtype=int)
    out[(t_exit < t_stop)] = 1
    out[(t_stop < t_exit)] = -1
    return out


def reversion_probabilities(z: np.ndarray, **kw) -> dict:
    fp = first_passage(z, **kw)
    return {"P_reversion": float((fp == 1).mean()), "P_stop": float((fp == -1).mean()),
            "P_ninguno": float((fp == 0).mean())}
