| atributo                | descripcion                                                 | origen                                                  | tipo              |   n_columnas |
|:------------------------|:------------------------------------------------------------|:--------------------------------------------------------|:------------------|-------------:|
| Date                    | Índice de fechas hábiles comunes (intersección NYSE/Nasdaq) | Yahoo Finance                                           | datetime64[ns]    |            1 |
| Close_AVGO              | Cierre ajustado por splits y dividendos de Broadcom         | Yahoo Finance (Adj Close)                               | float64           |            1 |
| Close_MRVL              | Cierre ajustado por splits y dividendos de Marvell          | Yahoo Finance (Adj Close)                               | float64           |            1 |
| ln_AVGO                 | Logaritmo natural del cierre ajustado                       | ln(Close_AVGO)                                          | float64           |            1 |
| ln_MRVL                 | Logaritmo natural del cierre ajustado                       | ln(Close_MRVL)                                          | float64           |            1 |
| Log_Spread              | Spread logarítmico S_t                                      | ln AVGO − β·ln MRVL, β por OLS solo en train            | float64           |            1 |
| Delta_Spread            | Primera diferencia ΔS_t                                     | S_t − S_{t−1}                                           | float64           |            1 |
| Z_Score                 | z-score causal del spread                                   | (S_t − media)/desvío en ventana [t−59, t]               | float64           |            1 |
| beta_rolling            | β móvil (robustez)                                          | OLS móvil 252 d en [t−W, t−1]                           | float64           |            1 |
| Log_Spread_rolling_beta | Spread con β móvil (robustez)                               | ln AVGO − β_rolling·ln MRVL                             | float64           |            1 |
| split                   | Tramo cronológico                                           | train ≤ 2022-12-31 < valid ≤ 2024-12-31 < test          | object            |            1 |
| S_lag{k}                | Rezago k del spread (k ∈ (0, 1, 2, 3, 5, 10, 20))           | S_{t−k}                                                 | float64           |            7 |
| dS_lag{k}               | Rezago k de ΔS                                              | ΔS_{t−k}                                                | float64           |            7 |
| S_ma{w}_gap             | Distancia a la media móvil (w ∈ (5, 20, 60))                | S_t − media(S_{t−w+1..t})                               | float64           |            3 |
| dS_vol{w}               | Volatilidad móvil del spread                                | desvío(ΔS_{t−w+1..t})                                   | float64           |            3 |
| dS_mom{w}               | Momentum del spread                                         | S_t − S_{t−w}                                           | float64           |            3 |
| dist_max60              | Distancia al máximo de W días                               | S_t − max(S_{t−W+1..t})                                 | float64           |            1 |
| dist_min60              | Distancia al mínimo de W días                               | S_t − min(S_{t−W+1..t})                                 | float64           |            1 |
| ret_{ticker}_lag{k}     | Retorno log rezagado (k ∈ (0, 1, 2, 5))                     | ln P_{t−k} − ln P_{t−k−1}                               | float64           |            8 |
| vol20_{ticker}          | Volatilidad 20 d de cada acción                             | desvío de retornos log en [t−19, t]                     | float64           |            2 |
| ret_rel_lag0            | Retorno relativo AVGO − MRVL en t                           | ret_AVGO_lag0 − ret_MRVL_lag0                           | float64           |            1 |
| dow                     | Día de la semana (0 = lunes)                                | calendario                                              | float64           |            1 |
| target_h{h}             | Objetivo LightGBM (h ∈ (1, 5))                              | S_{t+h} − S_t (único campo con futuro)                  | float64           |            2 |
| sigma_GARCH             | Volatilidad condicional σ_{t+1|t} de ΔS (GARCH)             | recursión GARCH(1,1) con parámetros del tramo de ajuste | float64 (Series)  |            1 |
| paths[M, H]             | Trayectorias simuladas de S (Monte Carlo)                   | bootstrap/FHS de residuos ARIMA o GARCH, M=2000, H=20   | float64 (ndarray) |            1 |