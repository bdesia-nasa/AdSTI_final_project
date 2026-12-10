| serie                 | lag   |   estadistico |   p_valor | conclusion                                              |
|:----------------------|:------|--------------:|----------:|:--------------------------------------------------------|
| residuos ARIMA(0,1,0) | 5     |         5.933 | 0.3128    | sin autocorrelación                                     |
| residuos ARIMA(0,1,0) | 10    |         9.162 | 0.5168    | sin autocorrelación                                     |
| residuos ARIMA(0,1,0) | 20    |        24.17  | 0.2352    | sin autocorrelación                                     |
| residuos ARIMA(0,1,0) | -     |      5883     | 0         | Jarque-Bera: no normal (asimetría -0.96, curtosis 11.7) |
| residuos ARIMA(0,1,0) | 10    |        57.45  | 1.099e-08 | ARCH-LM: heterocedasticidad condicional                 |
| residuos ARIMA(1,0,0) | 5     |         4.114 | 0.3907    | sin autocorrelación                                     |
| residuos ARIMA(1,0,0) | 10    |         7.095 | 0.6273    | sin autocorrelación                                     |
| residuos ARIMA(1,0,0) | 20    |        21.24  | 0.3238    | sin autocorrelación                                     |
| residuos ARIMA(1,0,0) | -     |      5976     | 0         | Jarque-Bera: no normal (asimetría -0.98, curtosis 11.8) |
| residuos ARIMA(1,0,0) | 10    |        56.74  | 1.493e-08 | ARCH-LM: heterocedasticidad condicional                 |