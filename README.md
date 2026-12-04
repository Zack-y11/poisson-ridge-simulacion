# Regresión de Poisson y regularización Ridge

Estudio de simulación sobre el efecto del tamaño muestral y la sobredispersión en la predicción de conteos con Ridge. El experimento usa datos generados localmente con una semilla fija.

- [Informe de investigación en PDF](docs/informe.pdf) · [Fuente LaTeX](docs/informe.tex)
- [Cuaderno ejecutado](poisson_ridge.ipynb) · [Exportación a PDF](docs/cuaderno-poisson-ridge.pdf) · [PDF con código completo de la simulación](docs/cuaderno-poisson-ridge-completo.pdf)
- [Notebook original con todas sus salidas guardadas en PDF](docs/cuaderno-original-completo.pdf)
- [Resumen del estudio en Markdown](informe.md)
- [Resumen de los seis escenarios](resultados/resumen.csv)
- [Resultados por réplica](resultados/replicas.csv)
- [Contraste entre niveles de dispersión](resultados/contraste_dispersion.csv)
- [Figura de resultados](resultados/efecto_ridge.png)

## Reproducir

Con Python 3.12, desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
python simulacion.py
```

El comando ejecuta 200 réplicas por escenario y genera los CSV y la figura en `resultados/`. `--jobs` controla los procesos y `--salida` permite elegir otro directorio. Para verificar la instalación con una corrida corta:

```bash
python simulacion.py --replicas 2 --salida resultados-prueba
```

El [cuaderno sobre incidentes de ciberseguridad](investigacion_poisson_regularizada.ipynb) y su `requirement.txt` forman parte del proyecto original. El CSV que usa ese cuaderno se gestionaba fuera del repositorio. La simulación actual usa `requirements.txt`.


## Compilar los documentos

Desde la raíz, compila el informe con LaTeXmk y pdfLaTeX. Para volver a ejecutar el cuaderno y exportarlo, instala también IPykernel y nbconvert en el mismo entorno de Python. La exportación usa Pandoc y una distribución de XeLaTeX con los paquetes ulem y soul.

```bash
latexmk -pdf -outdir=build/latex docs/informe.tex
cp build/latex/informe.pdf docs/informe.pdf

python -m pip install ipykernel nbconvert
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=420 poisson_ridge.ipynb
python -m nbconvert --to pdf --template=latex --template-file=docs/cuaderno.tex.j2 --output-dir=docs --output=cuaderno-poisson-ridge poisson_ridge.ipynb
```
