# Pronóstico y simulación del *spread* logarítmico Broadcom (AVGO) – Marvell (MRVL): ARIMA, LightGBM, GARCH y Monte Carlo frente a una caminata aleatoria

**Universidad de Buenos Aires — Laboratorio de Sistemas Embebidos — Especialización en Inteligencia Artificial**
**Análisis de Series de Tiempo I — Trabajo final** · Docente: Camilo Argoty

| Nombre | Código | Fecha |
| :--- | :--- | :--- |
| Braian Desía | a1804 | 10 de diciembre de 2026 |

## Resumen

Se estudia el *spread* logarítmico $S_t = \ln P_{AVGO,t} - \beta \ln P_{MRVL,t}$ con 2.742 ruedas diarias
(4-ene-2016 a 27-nov-2026), estimando $\beta = 0{,}776$ **solo con datos de entrenamiento** (2016–2022).
Las pruebas ADF, KPSS y Engle-Granger indican que el par **no está cointegrado** y que $S_t$ es integrado de
orden 1. A partir de 2023 el spread deriva de forma persistente (AVGO supera ampliamente a MRVL) y su volatilidad diaria pasa de 1,8 % a 3,2 %. En evaluación *out-of-sample* (2025–2026), **ni ARIMA ni
LightGBM superan a la caminata aleatoria** en pronóstico puntual a 1 y 5 días (Diebold-Mariano no
significativo; LightGBM incluso empeora). Un **GARCH(1,1) con innovaciones t** elimina el efecto ARCH de los residuos
y, con su varianza condicional, sube la cobertura de los IC 95 % en test de 0,83 a 0,91 (h = 1) y de 0,78 a 0,85
(h = 5). En el plano probabilístico, el Monte Carlo por *bootstrap* de residuos
queda subdisperso (cobertura P5–P95 = 0,62 frente a 0,90 nominal). Al reescalar los residuos con la volatilidad
móvil vigente (*filtered historical simulation*, FHS) recupera la calibración (cobertura 0,87) y mejora el CRPS
en 6,8 % frente al Monte Carlo nulo (DM, p = 0,012). La conclusión: **la información aprovechable del spread está
en su volatilidad, no en su media**, y la probabilidad de "reversión" del z-score no tiene poder predictivo.
Un **control positivo** (GOOGL/GOOG con β = 1) confirma que el mismo pipeline sí supera al RW cuando el spread es
predecible (RMSE −5,7 %, CRPS −16 %, p < 0,01). El resultado negativo es, por lo tanto, una propiedad del par AVGO–MRVL
y no una limitación del método. Dos pares adicionales (KO/PEP y AMAT/LRCX) muestran que una cointegración detectada en
train puede no sobrevivir fuera de muestra.

---

## 2a. Planteamiento de la pregunta de investigación

**Pregunta.** En el período *out-of-sample* 2025–2026, ¿un modelo lineal (ARIMA), un modelo no lineal tabular
(LightGBM), un modelo de volatilidad condicional (GARCH) y simulaciones de Monte Carlo basadas en ellos pronostican
el spread logarítmico AVGO–MRVL (horizontes de 1 y 5 días) y caracterizan su distribución a 20 días con **mayor
precisión y mejor calibración que una caminata aleatoria**?

**Hipótesis contrastables**

| Dimensión | $H_0$ (nula) | $H_1$ | Prueba / métrica |
| :--- | :--- | :--- | :--- |
| Puntual | Igual error cuadrático que el RW | Menor error que el RW | RMSE, MAE, U de Theil (RMSE/RMSE$_{RW}$), Diebold-Mariano unilateral |
| Intervalos (1 y 5 días) | Varianza constante: cobertura igual a la del RW | Varianza condicional: cobertura más cercana a la nominal | Cobertura y ancho del IC 95 % |
| Probabilística | Igual CRPS que el Monte Carlo nulo (bootstrap i.i.d. de $\Delta S$) | Menor CRPS | CRPS, *pinball*, cobertura P5–P95 / P25–P75, PIT, DM sobre CRPS |
| Reversión | P(reversión) simulada no informativa | P(reversión) calibrada y discriminante | Brier score, frecuencia observada vs. prometida |

**Motivación.** El *pairs trading* supone que el spread entre dos activos relacionados (ambos diseñan semiconductores
de red, *custom silicon* y conectividad para centros de datos) revierte a la media. Si eso fuera cierto, un modelo con
memoria debería anticipar el spread mejor que una caminata aleatoria, y las trayectorias simuladas deberían
asignar probabilidades útiles a la reversión del z-score.

---

## 2b. Descripción de los datos

**Fuente:** Yahoo Finance (`yfinance` 1.8.0) vía `src/data_loader.py`, con reintentos, respaldo en Stooq y caché
reproducible en `data/raw/AVGO.csv` y `data/raw/MRVL.csv` (OHLCV con *Close* y *Adj Close*). Se usa el **cierre
ajustado por *splits* y dividendos**. El *split* 10:1 de AVGO de julio de 2024 ya está incorporado: el máximo
|retorno log| diario es 0,22 para AVGO y 0,28 para MRVL, sin saltos espurios.

**Limpieza (tabla `01_limpieza_datos`):** 2.742 filas por activo, 0 duplicados, 0 `NaN`, 0 precios no positivos y
0 fechas sin contraparte. La intersección de fechas hábiles deja **2.742 ruedas** comunes.

**Cortes cronológicos estrictos (tabla `02_cortes_cronologicos`), fijados antes de estimar cualquier parámetro:**

| Tramo | Desde | Hasta | n | Uso |
| :--- | :--- | :--- | ---: | :--- |
| train | 2016-01-04 | 2022-12-30 | 1.762 | β, órdenes ARIMA, ajuste de modelos |
| validation | 2023-01-03 | 2024-12-31 | 502 | Selección de hiperparámetros de LightGBM; evaluación intermedia |
| test | 2025-01-02 | 2026-11-27 | 478 | Evaluación final (modelos re-ajustados con train+validation) |

**Atributos** (tabla `00_atributos`; origen = fuente y transformación; todos los campos numéricos son `float64`):

| Atributo | Descripción | Origen / transformación | Tipo |
| :--- | :--- | :--- | :--- |
| `Date` | Fechas hábiles comunes | Yahoo Finance, intersección | `datetime64[ns]` |
| `Close_AVGO`, `Close_MRVL` | Cierre ajustado | Yahoo Finance (*Adj Close*) | `float64` |
| `ln_AVGO`, `ln_MRVL` | Log-precio | $\ln(\text{Close})$ | `float64` |
| `Log_Spread` | Spread $S_t$ | $\ln AVGO - \beta \ln MRVL$, β por OLS **solo en train** | `float64` |
| `Delta_Spread` | $\Delta S_t$ | $S_t - S_{t-1}$ | `float64` |
| `Z_Score` | z-score causal | $(S_t - \bar S)/s_S$ en ventana $[t-59, t]$ | `float64` |
| `beta_rolling`, `Log_Spread_rolling_beta` | β móvil y spread asociado (robustez) | OLS móvil 252 d en $[t-252, t-1]$ | `float64` |
| `split` | Tramo cronológico | Cortes por fecha | `object` |
| `S_lag{k}`, `dS_lag{k}` (14) | Rezagos de $S$ y $\Delta S$, $k \in \{0,1,2,3,5,10,20\}$ | `shift(k)` | `float64` |
| `S_ma{w}_gap`, `dS_vol{w}`, `dS_mom{w}` (9) | Distancia a media móvil, volatilidad y *momentum*, $w \in \{5,20,60\}$ | ventanas que terminan en $t$ | `float64` |
| `dist_max60`, `dist_min60` | Distancia a máximo/mínimo de 60 d | ventanas que terminan en $t$ | `float64` |
| `ret_{AVGO,MRVL}_lag{k}` (8), `vol20_*` (2), `ret_rel_lag0` | Retornos log rezagados, volatilidad 20 d, retorno relativo | `diff` de log-precios | `float64` |
| `dow` | Día de la semana | calendario | `float64` |
| `target_h{1,5}` | Objetivo de LightGBM | $S_{t+h} - S_t$ (**único campo con información futura**) | `float64` |
| `sigma_GARCH` | Volatilidad condicional $\sigma_{t+1\mid t}$ de $\Delta S$ | Recursión GARCH(1,1) con parámetros del tramo de ajuste | `float64` (Series) |
| `paths[M, H]` | Trayectorias simuladas de $S$ | Monte Carlo (ARIMA bootstrap/FHS, GARCH, RW), M = 2.000, H = 20 | `float64` (ndarray) |

**Hedge ratio (tabla `03`):** OLS $\ln AVGO = \alpha + \beta \ln MRVL$ en train: $\hat\alpha = 0{,}717$,
$\hat\beta = 0{,}776$ (e.e. 0,004), $R^2 = 0{,}948$, n = 1.762.

**Comportamiento por tramo (tablas `06` y `07`):**

| Tramo | Media de $S_t$ | Deriva diaria de $\Delta S$ | Volatilidad diaria de $\Delta S$ | Vida media AR(1) |
| :--- | ---: | ---: | ---: | ---: |
| train | 0,717 | 0,00024 | 0,0183 | 78 d |
| validation | 1,462 | 0,00120 | 0,0235 | 142 d |
| test | 2,075 | 0,00025 | 0,0322 | 109 d |

![Precios ajustados y desempeño relativo](../outputs/figures/01_precios.png)

*Figura 1. Cierres ajustados (escala logarítmica) y desempeño relativo base 100. Sombreado: validation y test.*

![Spread, z-score y beta](../outputs/figures/02_spread_zscore_beta.png)

*Figura 2. Spread con β de train, z-score causal (W = 60) con bandas de salida/entrada/stop y β móvil frente al β fijo.*

---

## 2c. Descripción de los modelos

Todos los modelos se implementan en `src/models.py`. Se ajustan en `notebooks/02_models_and_mc.ipynb` con semilla
fija (`SEED = 42`) y sin información posterior al cierre de cada tramo de ajuste. Hay dos fases:
**fase validation** (ajuste con train, evaluación en validation) y **fase test** (mismos órdenes e
hiperparámetros, re-ajuste con train+validation, evaluación en test). β queda fijo en el valor de train.

### Modelo 1 — ARIMA / ARMA

* **Identificación:** el ADF sobre $S_t$ en train no rechaza raíz unitaria (p = 0,196), así que el protocolo fija
  **d = 1**. ARIMA(p, 1, q) con constante equivale a un ARMA(p, q) con media $\mu$ sobre $\Delta S_t$:
  $(\Delta S_t - \mu) = \sum_{i=1}^{p} \phi_i (\Delta S_{t-i} - \mu) + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j}$.
* **Selección:** grilla $p, q \in \{0,\dots,3\}$ por **BIC** en train, con AIC como referencia (tabla `08`). Ambos
  criterios eligen **ARIMA(0,1,0) con constante**: $\hat\mu = 0{,}00023$ (p = 0,61) y $\hat\sigma^2 = 3{,}33\times10^{-4}$.
  El segundo mejor, ARIMA(1,1,0), difiere en solo 0,05 puntos de AIC. Es decir, **el spread se comporta como una
  caminata aleatoria con deriva**.
* **Variante de contraste (hipótesis de reversión), d = 0:** el mejor modelo por BIC sobre el nivel es un AR(1) con
  $\hat\phi = 0{,}991$ en train (media 0,717). Re-ajustado con train+validation, $\hat\phi = 0{,}9999$: se vuelve
  prácticamente una raíz unitaria.
* **Pronóstico:** parámetros fijos; la serie completa se filtra con Kalman (`res.apply(..., refit=False)`), de modo
  que el pronóstico en $t$ usa solo datos $\le t$. Los pronósticos a $h$ pasos se calculan con una recursión ARMA
  propia, verificada contra Kalman a h = 1 (diferencia máxima $4\times10^{-16}$, tabla `13`). IC 95 % gaussianos con
  varianza $\sigma^2 \sum_{j<h} c_j^2$, donde $c_j$ son los pesos $\psi$ acumulados.

### Modelo 2 — LightGBM (`LGBMRegressor`)

* **Objetivo:** $y_t^{(h)} = S_{t+h} - S_t$ para h = 1 y 5; el pronóstico es $\hat S_{t+h} = S_t + \hat y_t^{(h)}$.
* **Features (38):** solo información $\le t$ (tabla de atributos). La causalidad se verifica empíricamente con
  `assert_no_lookahead`: al recalcular las features truncando la serie en $t$ (40 fechas al azar), el resultado es
  idéntico.
* **Purga:** las últimas $h$ filas de cada tramo de ajuste se descartan, porque su objetivo cae en el tramo siguiente.
* **Hiperparámetros:** 3 configuraciones con *early stopping* (100 rondas) en validation, sin *shuffle* (tabla `11`).
  Se elige `learning_rate = 0,03`, `num_leaves = 4`, `min_child_samples = 100`, `subsample = 0,7`,
  `colsample_bytree = 0,7`, `reg_lambda = 10`, con 183 árboles (h = 1) y 149 (h = 5). Se usa `n_jobs = 1` y
  `deterministic = True`.

### Modelo 3 — GARCH(1,1) (volatilidad condicional)

* **Formulación:** $\Delta S_t = \mu + \varepsilon_t$, $\varepsilon_t = \sigma_t \eta_t$,
  $\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2$. La media es la del ARIMA(0,1,0)
  elegido (constante sobre $\Delta S$); el GARCH agrega lo que el ARIMA deja en los residuos: la
  heterocedasticidad condicional (ARCH-LM p ≈ $10^{-8}$) y las colas pesadas (curtosis 11,7).
* **Selección:** distribución de $\eta_t$ normal o t de Student, elegida por **BIC** en train (tabla `08c`): la t
  domina con claridad (BIC 6.725 frente a 7.074). Estimación por máxima verosimilitud con `arch`.
* **Pronóstico:** parámetros fijos; la varianza fuera de muestra sale de la recursión GARCH, así que
  $\sigma^2_{t+1\mid t}$ solo usa datos $\le t$. La recursión propia coincide con la de `arch` (diferencia máxima
  $10^{-17}$, tabla `13b`). El pronóstico puntual es $S_t + h\hat\mu$ y el IC 95 % usa la varianza condicional
  acumulada $\sum_{k=1}^{h} E[\sigma^2_{t+k}\mid\mathcal F_t]$, con
  $E[\sigma^2_{t+k+1}] = \omega + (\alpha+\beta)\,E[\sigma^2_{t+k}]$.

| Parámetro (tabla `09b`) | Ajuste train | Ajuste train+validation |
| :--- | ---: | ---: |
| $\mu$ (deriva diaria) | 0,00062 (p = 0,07) | 0,00057 (p = 0,06) |
| $\alpha$ (reacción a *shocks*) | 0,102 | 0,137 |
| $\beta$ (memoria de la varianza) | 0,770 | 0,708 |
| $\nu$ (grados de libertad de la t) | 3,85 | 3,69 |
| Persistencia $\alpha+\beta$ | 0,872 | 0,845 |
| Vida media de un *shock* de varianza | 5,1 d | 4,1 d |
| Volatilidad incondicional diaria | 1,86 % | 2,02 % |

![Volatilidad condicional GARCH](../outputs/figures/06c_garch_volatilidad_condicional.png)

*Figura 3. Volatilidad condicional GARCH un paso adelante (ajuste train+validation; en test es fuera de muestra)
frente al desvío móvil de 60 días de $\Delta S$. La línea punteada es la volatilidad incondicional del modelo.*

### Modelo 4 — Simulación de Monte Carlo

* **Bootstrap de residuos ARIMA:** se generan M = 2.000 trayectorias de H = 20 ruedas propagando la recursión ARMA
  con innovaciones remuestreadas (con reposición) de los residuos centrados del ajuste. Luego se reconstruye el
  nivel $S_{t+k} = S_t + \sum \Delta S$.
* **Variante FHS (*filtered historical simulation*):** los residuos se estandarizan y se reescalan por la volatilidad
  móvil de $\Delta S$ en $[t-59, t]$ (causal). Responde a la heterocedasticidad detectada en el diagnóstico (2d).
* **Simulación GARCH:** innovaciones t de Student estandarizadas ($\nu$ estimado). La varianza de cada trayectoria se
  actualiza con sus propios *shocks*, de modo que la volatilidad se agrupa dentro del horizonte simulado.
* **Salidas:** cuantiles $P_5, P_{25}, P_{50}, P_{75}, P_{95}$ de $S_{t+h}$. Además, la probabilidad de que
  $|z| \le 0{,}5$ ocurra antes que $|z| \ge 3{,}5$: el z-score se recalcula sobre cada trayectoria con la misma ventana
  causal de 60 días (historia observada + tramo simulado).
* **Sensibilidad:** M ∈ {500, 2.000, 5.000} × 5 semillas.

### Benchmark — Caminata aleatoria

* **RW:** $\hat S_{t+h|t} = S_t$. **RW+drift:** $\hat S_{t+h|t} = S_t + h\,\hat\mu_{\Delta S}$, con $\hat\mu$ del tramo
  de ajuste. **Monte Carlo nulo:** *bootstrap* i.i.d. de $\Delta S$ centrado (sin memoria ni reversión).

### Series originales y simuladas

![Abanico Monte Carlo FHS](../outputs/figures/07_mc_fan_1_ARIMA010_FHS.png)

*Figura 4. Proyección desde el último dato (27-nov-2026, $S_T = 1{,}906$, $z_T = 1{,}37$): 60 de las 2.000
trayectorias FHS, bandas P5–P95 y P25–P75 y mediana.*

![Distribución terminal](../outputs/figures/08_mc_distribucion_terminal.png)

*Figura 5. Distribución simulada de $S_{T+20}$ con ARIMA bootstrap, FHS y GARCH (eje recortado al 99 % central).
FHS es más ancha porque la volatilidad reciente supera a la histórica. El GARCH concentra más masa en el centro, pero
sus colas son mucho más pesadas (t con $\nu \approx 3{,}7$): su rango P5–P95 es similar al de FHS y el 0,9 % de sus
trayectorias termina fuera de [1,4; 2,4].*

| Motor (desde 27-nov-2026, H = 20) | P5 | P50 | P95 | P(reversión) | P(stop) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ARIMA(0,1,0) bootstrap | 1,748 | 1,916 | 2,069 | 0,359 | 0,000 |
| ARIMA(0,1,0) FHS | 1,669 | 1,916 | 2,143 | 0,468 | 0,000 |
| AR(1) d = 0 bootstrap | 1,735 | 1,901 | 2,056 | 0,427 | 0,000 |
| GARCH(1,1)-t | 1,699 | 1,913 | 2,140 | 0,424 | 0,003 |
| RW bootstrap i.i.d. | 1,742 | 1,909 | 2,064 | 0,394 | 0,000 |

Otras figuras de trayectorias: `07_mc_fan_0_ARIMA010.png`, `07_mc_fan_2_ARIMA100.png`, `07_mc_fan_3_GARCH11-t.png`,
`07_mc_fan_4_RW_bootstrap_iid.png`.

---

## 2d. Pruebas sobre los modelos

### Estacionariedad y cointegración (tabla `04`)

| Serie | Prueba | Estadístico | p-valor | Conclusión |
| :--- | :--- | ---: | ---: | :--- |
| ln AVGO (train) | ADF c+t | −3,20 | 0,085 | no estacionaria |
| ln MRVL (train) | ADF c+t | −1,31 | 0,885 | no estacionaria |
| Δln AVGO / Δln MRVL (train) | ADF | −14,97 / −17,12 | < 0,001 | estacionarias → I(1) |
| ln AVGO ~ ln MRVL (train) | Engle-Granger | −2,23 | 0,408 | **no cointegradas** |
| $S_t$ train / valid / test | ADF | −2,23 / −1,04 / −1,49 | 0,196 / 0,737 / 0,536 | raíz unitaria |
| $S_t$ train / valid / test | KPSS | 0,48 / 3,69 / 1,20 | 0,046 / 0,01 / 0,01 | rechaza estacionariedad |
| $\Delta S_t$ train / valid / test | ADF | −43,4 / −8,6 / −13,5 | < 0,001 | estacionaria |
| $S_t$ con β móvil (muestra completa) | ADF | −3,24 | 0,018 | estacionaria (ver 2e) |
| $\Delta S_t$ train | Ljung-Box (5, 10, 20) | 5,9 / 9,1 / 24,3 | 0,31 / 0,52 / 0,23 | sin autocorrelación |

### Diagnóstico de residuos ARIMA (tabla `10`, figura `05_residuos_arima.png`)

* **Ljung-Box** (lags 5, 10, 20): p = 0,31 / 0,52 / 0,24. Los residuos no tienen autocorrelación.
* **Jarque-Bera:** se rechaza normalidad (asimetría −0,96, curtosis 11,7).
* **ARCH-LM (10 lags):** estadístico 57,5, p ≈ $10^{-8}$. Hay **heterocedasticidad condicional**.

![Residuos ARIMA](../outputs/figures/05_residuos_arima.png)

### Diagnóstico de residuos GARCH (tabla `10b`, figura `06b_residuos_garch.png`)

Sobre los residuos estandarizados $\eta_t = \varepsilon_t/\sigma_t$ de train:

* **Ljung-Box sobre $\eta$** (lags 5, 10, 20): p = 0,55 / 0,72 / 0,54. Sin autocorrelación.
* **Ljung-Box sobre $\eta^2$:** p = 0,89 / 0,23 / 0,76, y **ARCH-LM:** p = 0,25. **El efecto ARCH desaparece**: el
  GARCH captura la heterocedasticidad que el ARIMA dejaba en los residuos.
* **Jarque-Bera:** se sigue rechazando la normalidad (asimetría −1,09), coherente con innovaciones t con
  $\nu \approx 3{,}9$.

### Métricas puntuales *out-of-sample* (tablas `17` y `18`)

**Validation** (modelos ajustados con train):

| h | Modelo | RMSE | RMSE / RW | DM p (mejor que RW) |
| :-: | :--- | ---: | ---: | ---: |
| 1 | ARIMA(0,1,0) | 0,02353 | 0,9996 | 0,156 |
| 1 | AR(1) d = 0 | 0,02475 | 1,0520 | 0,9999 |
| 1 | GARCH(1,1)-t | 0,02351 | 0,9990 | 0,205 |
| 1 | LightGBM | 0,02338 | **0,9935** | **0,048** |
| 5 | ARIMA(0,1,0) | 0,05153 | 0,9977 | 0,151 |
| 5 | AR(1) d = 0 | 0,06393 | 1,2380 | 0,9999 |
| 5 | GARCH(1,1)-t | 0,05139 | 0,9950 | 0,201 |
| 5 | LightGBM | 0,05065 | 0,9808 | 0,076 |

**Test** (modelos re-ajustados con train+validation), RMSE del RW: 0,0322 (h = 1) y 0,0781 (h = 5):

| h | Modelo | RMSE / RW | MAE / RW | Acierto direccional | Cobertura IC 95 % | DM p bilateral |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | ARIMA(0,1,0) | 1,0000 | 1,0004 | 0,493 | 0,834 | 0,959 |
| 1 | AR(1) d = 0 | 1,0000 | 0,9999 | 0,507 | 0,830 | 0,937 |
| 1 | RW+drift | 1,0000 | 1,0004 | 0,493 | 0,834 | 0,961 |
| 1 | GARCH(1,1)-t | 1,0000 | 1,0005 | 0,493 | **0,906** | 0,993 |
| 1 | LightGBM | 1,0082 | 1,0077 | 0,476 | — | 0,232 |
| 5 | ARIMA(0,1,0) | 0,9997 | 1,0007 | 0,507 | 0,784 | 0,919 |
| 5 | AR(1) d = 0 | 0,9999 | 1,0001 | 0,493 | 0,782 | 0,941 |
| 5 | RW+drift | 0,9997 | 1,0007 | 0,507 | 0,784 | 0,920 |
| 5 | GARCH(1,1)-t | 0,9997 | 1,0011 | 0,507 | **0,852** | 0,949 |
| 5 | LightGBM | 1,0430 | 1,0638 | 0,501 | — | 0,171 |

El GARCH tiene el mismo error puntual que el RW, como corresponde a una media constante. Su aporte está en los
intervalos: la varianza condicional ensancha el IC 95 % cuando la volatilidad sube (ancho medio 0,098 frente a 0,077
a h = 1) y la cobertura pasa de 0,83 a 0,91 (h = 1) y de 0,78 a 0,85 (h = 5). Todavía queda por debajo del 95 %
nominal, porque la volatilidad de test supera incluso a la que el modelo anticipa.

![Pronósticos test h=5](../outputs/figures/11_pronosticos_test_h5.png)

*Figura 6. Pronósticos a 5 días en test y error cuadrático acumulado. ARIMA(0,1,0) y RW se superponen; LightGBM
acumula más error, sobre todo en el quiebre de junio de 2026.*

![RMSE relativo](../outputs/figures/13_rmse_relativo_test.png)

### Evaluación probabilística de Monte Carlo en test (tablas `19` y `19b`)

Hay 92 orígenes, uno cada 5 ruedas. En cada uno se simulan 2.000 trayectorias de 20 ruedas con información hasta $t$
y se puntúan contra $S_{t+20}$ realizado.

| Motor | CRPS | Cobertura P5–P95 (0,90) | Cobertura P25–P75 (0,50) | KS del PIT, p | Brier reversión | Mejora de CRPS vs. nulo | DM p (mejor) |
| :------------------- | ------: | ---------: | ---------: | --------: | --------: | ---------: | --------: |
| ARIMA(0,1,0) bootstrap | 0,1016 | 0,62 | 0,27 | 0,001 | 0,171 | 0,2 % | 0,437 |
| **ARIMA(0,1,0) FHS** | **0,0949** | **0,87** | **0,41** | **0,693** | 0,164 | **6,8 %** | **0,012** |
| AR(1) d = 0 bootstrap | 0,1018 | 0,60 | 0,26 | < 0,001 | 0,163 | 0,0 % | 0,500 |
| GARCH(1,1)-t | 0,1013 | 0,65 | 0,26 | 0,002 | 0,169 | 0,6 % | 0,370 |
| RW bootstrap (nulo) | 0,1018 | 0,63 | 0,26 | 0,001 | 0,165 | — | — |

El Monte Carlo GARCH casi no mejora al nulo a 20 ruedas. Con persistencia 0,84, un *shock* de varianza se disipa a la
mitad en unas 4 ruedas y la varianza simulada vuelve rápido al nivel incondicional estimado antes de test (2,0 %
diario), mientras que en test la volatilidad se mantuvo en 3,2 %. FHS, que usa el nivel de volatilidad vigente,
resulta mejor a este horizonte: **el GARCH sirve a 1–5 días; a 20 días importa el nivel de volatilidad del régimen**.

La frecuencia observada de reversión (|z| ≤ 0,5 antes de |z| ≥ 3,5 en 20 ruedas) es 0,65. Todos los motores
prometen entre 0,61 y 0,67. Ningún motor discrimina mejor que otro: el Brier score es similar en todos, también en
los 12 orígenes con $|z_t| \ge 2$ (Brier 0,25–0,27). El stop $|z| \ge 3{,}5$ casi nunca se alcanza en 20 ruedas con
W = 60.

![PIT](../outputs/figures/14_mc_pit_test.png)

*Figura 7. Histogramas PIT en test. La forma en "U" de los motores sin reescalar (incluido el GARCH a 20 ruedas)
revela subdispersión; FHS es aproximadamente uniforme.*

![Bandas FHS](../outputs/figures/15_mc_bandas_test_1.png)

### Importancia de variables en LightGBM (tablas `12`, `20`; figuras `10`, `16`)

Por ganancia dominan la volatilidad de MRVL (`vol20_MRVL`, 8,3 %), el retorno de MRVL en $t$ y las distancias del
spread a sus medias móviles de 20 y 60 días. Por permutación en test, **todas las importancias son del orden de
$10^{-6}$ en MSE y su desvío entre repeticiones es comparable a la media**: ninguna feature aporta señal estable
fuera de muestra. El primer lugar lo ocupa `dow`, el día de la semana, lo que es en sí mismo un indicio de ruido.

### Convergencia de Monte Carlo (tabla `16`, figura `09`)

| M | d.e. de P5 entre semillas | d.e. de P50 | d.e. de P(reversión) |
| ---: | ---: | ---: | ---: |
| 500 | 0,0084 | 0,0054 | 0,022 |
| 2.000 | 0,0042 | 0,0023 | 0,010 |
| 5.000 | 0,0019 | 0,0006 | 0,0045 |

El error de Monte Carlo decrece aproximadamente como $1/\sqrt{M}$. Con M = 2.000, P(reversión) tiene un error de
±1 p.p., muy inferior a las diferencias que se discuten.

### Robustez (tablas `21` y `22`)

* **Permutación del objetivo (LightGBM, 30 réplicas):** el RMSE real en test (0,03248 a h = 1 y 0,08142 a h = 5)
  es **peor** que el de modelos entrenados con el objetivo permutado (medias 0,03228 y 0,07815), con p = 1,0.
  LightGBM no capturó estructura transferible a test.
* **Mundo nulo sintético:** se simularon dos caminatas aleatorias log-normales independientes con la volatilidad
  real (3 semillas) y se corrió el pipeline completo. El RMSE relativo al RW quedó entre 0,994 y 1,039 para todos
  los modelos, sin significancia DM. **El patrón observado en los datos reales es indistinguible de este escenario
  sin cointegración.**

### Control positivo y otros pares (tablas `23` y `24`, figura `17`)

Para descartar que el resultado negativo se deba a una incapacidad del método, se aplicó **el mismo pipeline**
(mismos cortes, criterios de selección, grilla de LightGBM, semillas y motores de Monte Carlo) a tres pares más:

* **GOOGL/GOOG:** dos clases de acción de Alphabet, cointegradas por construcción. Es el **control positivo**. Se
  corrió con β estimado por OLS en train y con **β = 1 fijado a priori**. Ese valor sale de una identidad
  económica conocida ex ante, no de los datos, así que no introduce *leakage*.
* **KO/PEP** (bebidas) y **AMAT/LRCX** (equipamiento de semiconductores): pares con un vínculo económico más
  estrecho que AVGO/MRVL.

**Diagnóstico de cointegración y estabilidad del equilibrio**

| Par | β | EG p (train) | ADF p de $S_t$ train / valid / test | Vida media train | d | ARIMA | Desplazamiento de la media en test (en d.e. de train) |
| :------------ | -----------: | --------: | :--------------: | ---------: | :-: | :------- | ---------------: |
| AVGO/MRVL | 0,776 (OLS) | 0,41 | 0,20 / 0,74 / 0,54 | 78 d | 1 | (0,1,0) | +12,4 |
| GOOGL/GOOG | 0,974 (OLS) | **0,015** | **0,003** / 0,19 / 0,76 | 19 d | 0 | (2,0,1) | +3,9 |
| GOOGL/GOOG | 1 (a priori) | **0,015** | 0,28 / **0,005** / 0,67 | 63 d | 1 | (1,1,1) | −0,5 |
| KO/PEP | 0,779 (OLS) | **0,024** | **0,006** / 0,89 / 0,86 | 46 d | 0 | (1,0,0) | +8,0 |
| AMAT/LRCX | 0,839 (OLS) | 0,37 | 0,17 / 0,53 / 0,20 | 133 d | 1 | (1,1,0) | −0,3 |

**Desempeño en test.** RMSE relativo al RW, con el p-valor DM unilateral entre paréntesis. "MC" es el Monte Carlo
del ARIMA seleccionado; el CRPS se compara con el Monte Carlo nulo.

| Par | ARIMA h = 1 | ARIMA h = 5 | LightGBM h = 1 | LightGBM h = 5 | Cobertura P5–P95 MC / FHS | ΔCRPS MC (p) | ΔCRPS FHS (p) | Brier reversión MC vs. RW |
| :------------- | :-------: | :-------: | :-------: | :-------: | :--------: | :--------: | :--------: | :---------: |
| AVGO/MRVL | 1,000 (0,48) | 1,000 (0,46) | 1,008 (0,88) | 1,043 (0,91) | 0,62 / 0,87 | −0,2 % (0,44) | **−6,8 % (0,012)** | 0,170 vs. 0,165 |
| GOOGL/GOOG, β OLS | 1,034 (0,94) | 1,295 (1,00) | **0,972 (0,021)** | **0,989 (0,041)** | 0,43 / 0,42 | +123 % (1,00) | +126 % (1,00) | 0,336 vs. 0,232 |
| **GOOGL/GOOG, β = 1** | **0,943 (<0,001)** | **0,955 (0,002)** | **0,949 (<0,001)** | 0,961 (0,070) | **0,96 / 0,92** | **−14,6 % (<0,001)** | **−16,0 % (<0,001)** | **0,117 vs. 0,135** |
| KO/PEP | 1,084 (1,00) | 1,329 (1,00) | 1,000 (0,46) | 0,999 (0,022) | 0,32 / 0,43 | +134 % (1,00) | +124 % (1,00) | 0,454 vs. 0,165 |
| AMAT/LRCX | 1,001 (0,59) | 1,003 (0,90) | 0,999 (0,26) | 1,000 (0,44) | 0,70 / 0,76 | +1,0 % (0,87) | −0,1 % (0,47) | 0,154 vs. 0,155 |

**GARCH(1,1)-t en cada par (test).** Cobertura del IC 95 % puntual con varianza constante (ARIMA) y condicional
(GARCH), y Monte Carlo GARCH a 20 ruedas frente al nulo:

| Par | IC 95 % h = 1: ARIMA / GARCH | IC 95 % h = 5: ARIMA / GARCH | Cobertura P5–P95 MC GARCH | ΔCRPS MC GARCH (p) |
| :------------- | :--------: | :--------: | :--------: | :--------: |
| AVGO/MRVL | 0,83 / **0,91** | 0,78 / **0,85** | 0,65 | −0,6 % (0,37) |
| GOOGL/GOOG, β OLS | 0,92 / **0,95** | 0,88 / **0,98** | 1,00 | **−2,2 % (0,024)** |
| GOOGL/GOOG, β = 1 | 0,95 / 0,95 | 0,98 / 0,99 | 1,00 | **−4,8 % (0,029)** |
| KO/PEP | 0,85 / **0,91** | 0,72 / **0,89** | 0,83 | −1,2 % (0,17) |
| AMAT/LRCX | 0,88 / **0,93** | 0,83 / **0,89** | 0,74 | +0,2 % (0,57) |

![Spreads por par](../outputs/figures/17_pares_spreads.png)

*Figura 8. Spread logarítmico de cada par con su β y la media de train (línea punteada). Sombreado: validation y test.*

**Lectura**

1. **El control positivo funciona.** Con β = 1, ARIMA (h = 1 y 5) y LightGBM (h = 1) superan al RW con
   significancia; LightGBM a h = 5 mejora 3,9 % pero con p = 0,07. El Monte Carlo
   queda bien calibrado (cobertura de 0,92 a 0,96), reduce el CRPS entre 15 % y 16 % y sus probabilidades de
   reversión son más precisas que las del nulo (Brier 0,117 frente a 0,135). **El pipeline detecta y explota la
   predictibilidad cuando existe.**
2. **El β estimado es crítico.** En el mismo par, el β por OLS (0,974) detecta cointegración en train. Pero el error
   de 2,6 % en β, multiplicado por la suba del log-precio entre train y test (+1,4), desplaza la media del spread
   unos 3,9 desvíos de train. Los modelos anclados al equilibrio de train (ARIMA con d = 0 y su Monte Carlo) fallan
   por completo. Solo LightGBM, cuyas features miden distancias a medias **móviles**, conserva una ventaja
   significativa.
3. **Cointegración en train no implica cointegración fuera de muestra.** KO/PEP está cointegrado en train
   (EG p = 0,024; ADF p = 0,006), pero el equilibrio se rompe: la media de test queda a 8 desvíos de la de train. El
   AR(1) pierde 33 % frente al RW a h = 5. La mejora de LightGBM a h = 5 es estadísticamente significativa
   (p = 0,022) pero económicamente nula (0,1 %).
4. **AMAT/LRCX repite el patrón de AVGO/MRVL:** no hay cointegración y ningún modelo supera al RW. FHS tampoco aporta,
   porque la volatilidad del spread cambió poco (1,1 % → 1,5 %). La ganancia de FHS en AVGO/MRVL depende entonces de
   un cambio de volatilidad grande y no es un resultado general.
5. **El GARCH mejora los intervalos donde la varianza constante falla.** La cobertura del IC 95 % a 1 y 5 días sube
   en los cinco casos y se acerca a la nominal en los cuatro donde estaba por debajo (por ejemplo, KO/PEP a h = 5
   pasa de 0,72 a 0,89). En GOOGL/GOOG con β = 1 ya era nominal, y a h = 5 el GARCH la lleva a 0,99 (algo
   sobrecubierta). A 20 ruedas, el Monte Carlo GARCH
   gana poco: en GOOGL/GOOG queda sobredisperso (cobertura 1,00) y en AVGO/MRVL subdisperso (0,65). Al no anclarse a
   una media, en cambio, no se rompe cuando el equilibrio se desplaza (GOOGL/GOOG con β OLS y KO/PEP), a diferencia
   del Monte Carlo ARIMA.

---

## 2e. Conclusiones

**Respuesta a la pregunta de investigación.**

1. **Pronóstico puntual: no.** En test, ni ARIMA ni LightGBM superan al RW a 1 o 5 días. ARIMA, seleccionado
   objetivamente por BIC, *es* un RW con deriva (U de Theil = 1,000). LightGBM empeora entre 0,8 % y 4,3 %. Su
   ventaja marginal en validación (DM p = 0,048 a h = 1) no se replica y la prueba de permutación la descarta.
   Aun así, el RW es una referencia difícil de batir, como predice la hipótesis de mercados eficientes para un par
   no cointegrado.
2. **Distribución a 20 días: sí, pero por la volatilidad y no por la media.** El Monte Carlo con residuos históricos
   subestima la dispersión en test (cobertura del 62 % para una banda nominal del 90 %). Reescalar los residuos con
   la volatilidad vigente (FHS) restaura la calibración y reduce el CRPS en 6,8 % (DM p = 0,012) frente al Monte
   Carlo nulo. A 1 y 5 días, el GARCH(1,1)-t modela esa volatilidad explícitamente: elimina el efecto ARCH y acerca
   la cobertura de los IC 95 % a la nominal (0,83 → 0,91 y 0,78 → 0,85). Lo mismo ocurre en todos los pares
   comparados donde la cobertura estaba por debajo del 95 %.
   A 20 días su varianza revierte demasiado rápido a un nivel histórico más bajo, y FHS es preferible.
3. **Reversión a la media: no hay evidencia útil.** El par AVGO–MRVL no está cointegrado (Engle-Granger p = 0,41) y
   el modelo que impone reversión (AR(1) con d = 0) es el peor en validación a h = 5 (RMSE +24 %). Las
   probabilidades de reversión del z-score no discriminan: el Brier score es igual al del modelo nulo.
4. **El resultado negativo es del par, no del método.** Con el mismo pipeline, el control positivo GOOGL/GOOG
   (β = 1) supera al RW en todas las dimensiones (RMSE −5,7 %, CRPS −16 %, p < 0,01). AMAT/LRCX, sin cointegración,
   se comporta igual que AVGO/MRVL.

**Síntesis del spread AVGO–MRVL.** Durante 2016–2022 el spread osciló alrededor de 0,72 con una vida media aparente
de unos 78 días, una "reversión" que resultó ser un artefacto de la muestra. Desde 2023 se desplazó a 1,5 y luego a
2,1, un desplazamiento consistente con el mejor desempeño relativo de Broadcom durante el ciclo de inversión en
infraestructura de IA (interpretación cualitativa: el análisis no identifica causas). El β
móvil oscila entre −0,1 y 1,5: no existe una relación de cobertura estable.

**Lecciones aprendidas**

* **Probar la cointegración antes de suponer reversión.** Un spread que "parece" estacionario en un tramo
  (vida media de 78 días en train) puede ser una caminata aleatoria. ADF, KPSS y Engle-Granger por tramo lo
  revelaron antes de modelar.
* **El benchmark manda.** Sin el RW y la prueba de Diebold-Mariano, la mejora de LightGBM en validación (−0,65 % de
  RMSE) habría pasado por un hallazgo. La permutación y el mundo sintético confirmaron que era ruido.
* **Evaluar la calibración y no solo el error medio.** Los IC 95 % gaussianos cubrieron solo el 83 % (h = 1) y el
  78 % (h = 5) en test. El PIT y la cobertura de cuantiles detectaron el problema que el RMSE no muestra. El GARCH
  tiene exactamente el mismo RMSE que el RW y, sin embargo, da intervalos claramente mejores.
* **Elegir el modelo de volatilidad según el horizonte.** El GARCH capta bien el agrupamiento de volatilidad de corto
  plazo, pero su varianza revierte a un nivel incondicional estimado con el pasado. Ante un cambio de nivel de la
  volatilidad (1,8 % → 3,2 %), a 20 días rinde más un reescalado con la volatilidad vigente (FHS).
* **Incluir un control positivo.** Un resultado negativo solo es concluyente si el mismo método detecta la señal
  donde se sabe que existe. GOOGL/GOOG con β = 1 cumplió ese papel.
* **La cointegración de train no se hereda.** Los dos pares cointegrados en train (GOOGL/GOOG y KO/PEP), con β
  estimado por OLS, perdieron el equilibrio fuera de muestra. Pequeños errores en β se amplifican con la tendencia de los
  precios, y los modelos anclados a una media fija son los más expuestos. Las features relativas a medias móviles
  (LightGBM) resultaron más robustas.
* **La causalidad se verifica, no se asume.** La prueba de truncamiento (`assert_no_lookahead`), la purga de las
  últimas $h$ filas y la recursión ARMA validada contra Kalman eliminan las fuentes habituales de *leakage*.

**Situaciones difíciles con los datos y cómo se resolvieron**

| Situación | Efecto | Resolución |
| :--- | :--- | :--- |
| Cambio de régimen 2023–2026 (ciclo IA en semiconductores) | El spread abandona la media de train y la deriva se quintuplica en validation | β fijo de train sin recalibrar con el futuro; d = 1 por ADF; variante d = 0 como contraste explícito |
| Aumento de volatilidad (1,8 % → 3,2 % diario) y efectos ARCH | IC gaussianos y Monte Carlo con residuos históricos subdispersos | Bootstrap de residuos empíricos (colas pesadas), **GARCH(1,1)-t** para la varianza condicional a 1–5 días y **FHS** con volatilidad móvil causal a 20 días |
| *Split* 10:1 de AVGO (jul-2024) y dividendos | Saltos espurios en precios sin ajustar | Uso de *Adj Close*; control de \|retorno log\| > 0,5 y del rango AdjClose/Close |
| β inestable (−0,1 a 1,5 con ventana de 252 d) | El spread con β móvil "pasa" el ADF (p = 0,018) | Se reporta solo como robustez: el β móvil se ajusta a los datos recientes y sesga el ADF hacia el rechazo; no constituye una cobertura operable |
| Pérdida de estacionariedad y ruido de corto plazo | ΔS sin autocorrelación: no hay señal lineal | Conclusión honesta: el valor está en modelar la dispersión, no en anticipar la dirección |
| ¿El método puede detectar algo? (riesgo de un resultado negativo trivial) | Sin control, el resultado negativo no es concluyente | Control positivo GOOGL/GOOG con β = 1 a priori, procesado por el mismo pipeline |
| Error de β amplificado por la tendencia (GOOGL/GOOG con β OLS) | Desplazamiento de la media de 3,9 d.e.; ARIMA d = 0 y Monte Carlo fallan | Diagnóstico por tramo de la media del spread; β teórico cuando existe una identidad económica |
| Dependencia de una API externa (Yahoo) | Riesgo de no reproducibilidad | Reintentos, respaldo en Stooq y caché versionable en `data/raw/` con período fijo |

**Limitaciones y trabajo futuro.** (i) Variantes del GARCH que admitan cambios de nivel de la volatilidad (GARCH con
re-estimación móvil, EGARCH/GJR asimétricos o modelos con cambio de régimen), dado que la varianza incondicional fija
fue su punto débil a 20 días. (ii) Re-estimación *walk-forward* de β y de los modelos con ventanas móviles. (iii) Evaluación
económica de una regla de *trading* con costos de transacción. (iv) Una búsqueda sistemática de pares,
seleccionados por criterio económico y con corrección por comparaciones múltiples (Bonferroni o FDR), exigiendo que
la cointegración de train se mantenga en validation antes de operar. (v) Modelos con equilibrio móvil (por ejemplo,
un filtro de Kalman para β y la media), dado que las features relativas a medias móviles resultaron las más robustas.

---

## Reproducibilidad

```bash
bash setup.sh          # crea .venv, instala requirements.txt y registra el kernel "avgo-mrvl"
bash setup.sh --run    # además ejecuta src/pipeline.py y los tres notebooks
```

**Correspondencia con la rúbrica (sección 1, código):**

| Ítem | Contenido | Dónde |
| :--- | :--- | :--- |
| `1a` Limpieza y preparación | Descarga con respaldo (Yahoo → Stooq → caché), alineación de fechas hábiles, NaN/duplicados, cortes cronológicos | `src/data_loader.py`, `src/features.py`, `notebooks/01_eda_and_spread.ipynb`, tablas `01`–`07` |
| `1b` Creación de modelos | ARIMA/ARMA, LightGBM, GARCH(1,1), Monte Carlo (bootstrap, FHS y GARCH) y caminata aleatoria; predicciones, intervalos y trayectorias guardadas | `src/models.py`, `notebooks/02_models_and_mc.ipynb`, tablas `08`–`16`, `data/processed/` |
| `1c` Pronósticos, evaluación y comparación | RMSE, MAE, RMSE/MAE relativo al RW, Diebold-Mariano, cobertura, CRPS, PIT; comparación tabular y gráfica | `src/evaluation.py`, `notebooks/03_evaluation_and_viz.ipynb`, tablas `17`–`24`, figuras `11`–`17` |

* Código: `src/config.py`, `data_loader.py`, `features.py`, `models.py`, `evaluation.py` y `pipeline.py`.
* Notebooks: `01_eda_and_spread`, `02_models_and_mc` y `03_evaluation_and_viz`, todos ejecutados sin errores.
* Semillas fijas (`SEED = 42`; Monte Carlo con `numpy.random.default_rng`; LightGBM con `random_state`,
  `deterministic = True` y `n_jobs = 1`), rutas relativas a la raíz y período de datos fijo (2016-01-01 a 2026-11-30).
