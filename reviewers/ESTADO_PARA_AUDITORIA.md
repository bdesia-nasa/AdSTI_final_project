# Estado del proyecto para auditoría (Grok)

- **Autor:** Braian Desía (a1804)
- **Fecha:** 2026-12-09
- **Ejecutor:** Claude Opus
- **Guía de referencia:** `.claude/guia_implementacion_avgo_mrvl.md`
- **Entrega:** jueves 10-dic-2026, 19:00 h

## Protocolo de registro y archivado

1. Cada auditoría se guarda en `reviewers/` con un nombre que indique hito y fecha:
   - `reviewers/audit_01_data_prep_YYYYMMDD.md` (paso 1: ingesta y diagnóstico)
   - `reviewers/audit_02_models_YYYYMMDD.md` (paso 2: modelos y simulaciones)
   - `reviewers/audit_03_eval_and_report_YYYYMMDD.md` (pasos 3 y 4: evaluación, gráficos e informe)
2. Formato sugerido para cada observación: `ID | severidad (bloqueante/mayor/menor) | archivo:línea | hallazgo | acción esperada`.
3. Cuando Claude Opus implemente las observaciones, agrega al final del archivo una sección **"Implementación"**
   (qué se cambió, en qué commit o archivo y qué evidencia valida el cambio). Una vez validada, la auditoría se
   **mueve** a `reviewers/archive/` conservando el nombre. No se borra historial.

## Hitos listos para auditar

| Paso | Estado | Entregables | Cómo verificar |
| :--- | :--- | :--- | :--- |
| 0. Entorno y estructura | ✅ Implementado | `setup.sh`, `requirements.txt` (versiones fijas), `.venv/`, kernel `avgo-mrvl`, carpetas | `bash setup.sh` es idempotente; `jupyter kernelspec list` muestra `avgo-mrvl` |
| 1. Ingesta y diagnóstico | ✅ Listo para auditar | `src/data_loader.py`, `src/features.py`, `notebooks/01_eda_and_spread.ipynb`, tablas `00`–`07`, figuras `01`–`04` | Ejecutar el notebook 01; revisar `assert_no_lookahead` y las tablas `04`/`05` |
| 2. Modelos y simulaciones | ✅ Listo para auditar | `src/models.py`, `notebooks/02_models_and_mc.ipynb`, tablas `08`–`16`, figuras `05`–`10`, `data/processed/forecasts_*.csv`, `mc_forward_paths.npz` | Tabla `13` (recursión = Kalman), `11` (tuning en validation), `16` (convergencia de M) |
| 3. Evaluación y gráficos | ✅ Listo para auditar | `src/evaluation.py`, `src/pipeline.py`, `notebooks/03_evaluation_and_viz.ipynb`, tablas `17`–`24`, figuras `11`–`17` | Tablas `18` (test), `19`/`19b` (Monte Carlo), `21`/`22` (robustez), `23`/`24` (pares) |
| 4. Informe y cierre | 🟢 v00 | `report/Reporte v00.md` y `report/Reporte v00.pdf` (2a–2e) | Autor y código incluidos en informe, notebooks y código; pendiente la revisión final de Grok |

## Controles anti-*leakage* implementados (criterio 1 de la guía)

| Parámetro | Dónde se estima | Evidencia |
| :--- | :--- | :--- |
| β (hedge ratio) | OLS solo con fechas ≤ `TRAIN_END` (2022-12-31) | `features.estimate_hedge_ratio`, tabla `03` (`fit_end` = 2022-12-30) |
| β móvil (robustez) | Ventana `[t-252, t-1]` (`shift(1)`) | `features.rolling_beta` |
| Media/desvío del z-score | Ventana `[t-59, t]` | `features.causal_zscore` |
| Features de LightGBM | Solo observaciones ≤ t | `features.assert_no_lookahead`: recalcula truncando en t (40 fechas al azar) |
| Objetivo de LightGBM | `S_{t+h} − S_t` con purga de las últimas h filas de cada tramo de ajuste | `models.training_rows` |
| Hiperparámetros de LightGBM | *Early stopping* en validation, sin *shuffle*; test no interviene | `models.LGBMForecaster.tune`, tabla `11` |
| Órdenes ARIMA | BIC en train; se mantienen en la fase test (solo se re-estiman parámetros) | `models.arima_order_search`, tabla `08` |
| Pronóstico ARIMA | Parámetros fijos + filtro de Kalman (`apply(refit=False)`) | tabla `13` |
| Monte Carlo (backtest) | Historia ≤ t; residuos del tramo de ajuste; volatilidad FHS en `[t-59, t]` | `evaluation.mc_backtest` |
| Escaladores | No se usan (árboles y modelos en niveles/diferencias) | — |

## Resultados clave a contrastar

- Par **no cointegrado** (Engle-Granger p = 0,41 en train); spread I(1); d = 1.
- BIC/AIC eligen **ARIMA(0,1,0) + constante** (≡ RW con deriva). Variante d = 0: AR(1) con φ = 0,991 → 0,9999.
- **Test:** RMSE/RW = 1,000 (ARIMA) y 1,008 / 1,043 (LightGBM h = 1 / 5); ningún DM significativo.
- **Monte Carlo:** el bootstrap simple queda subdisperso (cobertura P5–P95 = 0,62). FHS: cobertura 0,87,
  CRPS −6,8 % vs. el nulo, DM p = 0,012.
- **Robustez:** permutación de LightGBM con p = 1,0; en el mundo sintético el RMSE relativo queda entre 0,994 y 1,039.
- **Control positivo y otros pares (tablas `23`/`24`, figura `17`, `pipeline.compare_pairs`):**
  GOOGL/GOOG con β = 1 a priori supera al RW (ARIMA 0,943, LightGBM 0,949, CRPS −16 %, todos con p < 0,01).
  Con β OLS (0,974) la media del spread se desplaza 3,9 d.e. en test y los modelos anclados fallan. KO/PEP está
  cointegrado en train pero se rompe en test. AMAT/LRCX no está cointegrado y nadie supera al RW.

## Puntos donde se pide especial atención del auditor

1. **Decisión de diseño:** β queda fijo en train también para la fase test. ¿Conviene re-estimarlo con
   train+validation (y recalcular spread y features) para la fase test?
2. **Variante d = 0:** se incluyó como contraste de la hipótesis de *pairs trading*, aunque el protocolo (ADF)
   elige d = 1. ¿Es adecuada su presentación en el informe?
3. **ADF sobre el spread con β móvil (p = 0,018):** se interpreta como sesgado hacia el rechazo por el ajuste
   móvil. ¿Se requiere una prueba adicional (p. ej. Phillips-Ouliaris o Johansen rolling)?
4. **Backtest de Monte Carlo:** orígenes cada 5 ruedas con H = 20 (errores solapados); el DM sobre el CRPS usa
   4 rezagos (Newey-West). ¿Alcanza esta corrección?
5. **β = 1 a priori en GOOGL/GOOG:** se justifica como identidad económica conocida ex ante (dos clases de acción
   de la misma empresa). ¿Es aceptable como control positivo o debe considerarse información externa?
6. **Selección de pares:** KO/PEP y AMAT/LRCX se eligieron por criterio económico antes de ver resultados y se
   reportan todos (no hay selección *ex post*). Verificar que el texto no sugiera lo contrario.
7. **Rúbrica:** verificar la cobertura de `1a`, `1b`, `1c` y `2a`–`2e` y la identificación de integrantes.

## Reproducción completa

```bash
bash setup.sh --run     # ≈ 12 min: pipeline + tres notebooks con el kernel avgo-mrvl
```
