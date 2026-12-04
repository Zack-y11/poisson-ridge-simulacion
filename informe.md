# ¿Cuándo mejora Ridge la predicción de conteos con regresión de Poisson?

## Pregunta de investigación

¿Qué ganancia predictiva aporta la penalización Ridge al estimar la media condicional de un conteo, y cuánto cambia esa ganancia con el tamaño muestral y la sobredispersión? La hipótesis de trabajo fue que Ridge aportaría más con muestras pequeñas y que esa ventaja aumentaría cuando los conteos tuvieran mayor varianza condicional. Como resultado secundario, se evaluó la recuperación de los coeficientes verdaderos.

El Poisson sin penalización estima los coeficientes maximizando la verosimilitud. Ridge usa la misma media con enlace logarítmico y penaliza la magnitud de las pendientes. La contracción puede reducir la variabilidad de las estimaciones a cambio de introducir sesgo. La regularización de modelos lineales generalizados y sus aplicaciones a regresión de Poisson cuentan con antecedentes directos. [Friedman, Hastie y Tibshirani, 2010](https://doi.org/10.18637/jss.v033.i01), [Månsson y Shukur, 2011](https://ideas.repec.org/a/eee/ecmode/v28y2011i4p1475-1481.html)

## Método

Se cruzaron tres tamaños de entrenamiento, 100, 400 y 1.600 observaciones, con dos distribuciones condicionales. En Poisson, la varianza condicional fue $\mu$. En binomial negativa NB2, fue $\mu+\mu^2$. En ambos casos la media condicional fue $\mu=\exp(\beta_0+X\beta)$. El diseño mantuvo así la misma relación media-predictores al cambiar la dispersión. La igualdad entre media y varianza en la regresión de Poisson se refiere a cantidades condicionadas en los predictores. [Cameron y Trivedi, 1990](https://faculty.econ.ucdavis.edu/faculty/cameron/research/je90.html)

Se usaron 20 predictores normales con media cero, varianza uno y correlación $0,7^{|i-j|}$ entre las columnas $i$ y $j$. Las posiciones 1, 4, 8, 12 y 16 tuvieron coeficientes $0,35$, $-0,25$, $0,20$, $0,15$ y $-0,10$. Los demás fueron cero. Se fijó $\beta_0=\log(2)-\beta^\top\Sigma\beta/2$ para obtener un conteo esperado marginal de 2. Se generaron 200 réplicas por escenario y 4.000 observaciones independientes de prueba por réplica. Para cada tamaño y réplica, las dos distribuciones compartieron las matrices de predictores, con flujos aleatorios separados para sus conteos. La semilla maestra fue 2026.

La comparación usó `PoissonRegressor` con intercepto libre para ambos ajustes. El primero fijó $\alpha=0$. El segundo eligió $\alpha$ entre 13 valores equiespaciados en escala logarítmica de $10^{-4}$ a $10^2$, por menor devianza media en validación cruzada de cinco pliegues barajados sobre entrenamiento. En cada ajuste el escalado se estimó dentro del flujo de entrenamiento, también durante la validación. Ridge se volvió a ajustar con todo el conjunto de entrenamiento después de seleccionar la penalización. [Documentación de PoissonRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.PoissonRegressor.html)

En cada réplica se calculó la devianza media sobre los mismos conteos de prueba para ambos ajustes. La ganancia se definió como la devianza sin penalización menos la devianza Ridge. Un valor positivo indica menor error predictivo con Ridge. Los intervalos de Monte Carlo del 95 % usan la media de esas diferencias pareadas y su error estándar entre réplicas, con cuantiles de Student. Para estimar el cambio de ganancia por sobredispersión, se restó la ganancia Poisson de la ganancia NB2 dentro de cada réplica del mismo tamaño. Se calculó además el RMSE de las 20 pendientes en su escala de generación y se promedió ese RMSE entre réplicas.

## Resultados

| Entrenamiento | Generador | Devianza sin penalización | Devianza Ridge | Ganancia de Ridge (IC 95 %) | RMSE sin penalización | RMSE Ridge |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 100 | Poisson | 1,42399 | 1,29649 | 0,12750 [0,11247; 0,14253] | 0,13743 | 0,08260 |
| 100 | NB2 | 3,64049 | 3,03307 | 0,60743 [0,55975; 0,65511] | 0,24572 | 0,10830 |
| 400 | Poisson | 1,18954 | 1,17969 | 0,00985 [0,00814; 0,01156] | 0,06023 | 0,05170 |
| 400 | NB2 | 2,88778 | 2,81724 | 0,07054 [0,06326; 0,07783] | 0,11220 | 0,07531 |
| 1600 | Poisson | 1,14419 | 1,14397 | 0,00022 [−0,00009; 0,00053] | 0,02944 | 0,02888 |
| 1600 | NB2 | 2,73545 | 2,73007 | 0,00539 [0,00369; 0,00709] | 0,05493 | 0,04839 |

**Con 100 observaciones, Ridge redujo la devianza media un 9,0 % cuando los conteos eran Poisson y un 16,7 % con sobredispersión NB2.** En estos escenarios mejoró la devianza en el 89,5 % y el 99,5 % de las réplicas, respectivamente. Con NB2, la reducción relativa bajó al 2,4 % con 400 observaciones y al 0,2 % con 1.600. Con 1.600 observaciones Poisson, la ganancia estimada fue de 0,00022 unidades y el intervalo incluyó cero. Con NB2 para ese tamaño, el intervalo quedó por encima de cero y la magnitud estimada fue pequeña.

El contraste directo corroboró que la ganancia media fue mayor bajo NB2 para los tres tamaños. La diferencia de ganancias NB2 menos Poisson fue 0,47993 [0,42988 a 0,52997] con 100 observaciones, 0,06070 [0,05313 a 0,06826] con 400, y 0,00517 [0,00346 a 0,00688] con 1.600. Ridge también redujo el RMSE promedio de las pendientes en los seis escenarios. El descenso más marcado fue de 0,246 a 0,108 con 100 observaciones y sobredispersión.

![Ganancia de devianza y recuperación de coeficientes por tamaño muestral y distribución](resultados/efecto_ridge.png)

Se obtuvieron las 1.200 comparaciones. El optimizador Newton–Cholesky fue la primera opción y un ajuste completo por L-BFGS con tolerancia de $10^{-6}$ fue el respaldo. Se usó ese respaldo en una comparación. El máximo de la grilla se eligió en 2 de 200 réplicas Poisson y en 33 de 200 réplicas NB2 con 100 observaciones. En esos casos, la búsqueda solo identifica la mejor penalización dentro del rango evaluado.

## Discusión y conclusión

En este diseño, Ridge aportó su mayor ganancia predictiva cuando había pocas observaciones y alta varianza condicional. Al crecer el entrenamiento, la mejora se achicó incluso en el escenario sobredisperso. El menor error de los coeficientes es compatible con una estabilización de las estimaciones por contracción. El diseño no estima cuánto corresponde a sesgo y cuánto a varianza.

La devianza se usó para evaluar la predicción de la **media** de conteos nuevos. Una devianza menor no indica que Ridge corrija la dispersión condicional ni que los intervalos predictivos de una distribución Poisson estén calibrados bajo NB2. Las magnitudes dependen del patrón de coeficientes, la correlación, la intensidad de la señal y los dos niveles de dispersión fijados. Los intervalos cuantifican la precisión de la ganancia media estimada para cada escenario simulado.

Se pueden inspeccionar las [réplicas](resultados/replicas.csv), el [resumen](resultados/resumen.csv), el [contraste por dispersión](resultados/contraste_dispersion.csv) y el [script de simulación](simulacion.py).
