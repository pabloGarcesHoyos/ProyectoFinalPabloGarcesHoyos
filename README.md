# Predicción de riesgo de ACV

Análisis de datos y modelo de clasificación que estima el riesgo de accidente cerebrovascular (ACV) a partir de datos clínicos y hábitos, con una aplicación web en Streamlit.

> **Proyecto universitario con fines académicos.** El resultado no es un diagnóstico y no debe usarse para tomar decisiones de salud.

![Aplicación con el formulario y el puntaje del modelo](docs/app.png)

## Qué hace

- El notebook `StrokePipeline.ipynb` explora los datos, prepara las variables y compara tres modelos.
- La aplicación `app.py` entrena el modelo elegido al arrancar, recibe diez variables y muestra un puntaje, la clasificación y las métricas de validación.

## Stack

Python 3.11, pandas, NumPy, scikit-learn, Streamlit, Matplotlib, Seaborn y pytest.

## Datos

`HealthAnalytics.csv` tiene 43.400 registros y 12 columnas: un identificador, diez variables y el objetivo `stroke`. No incluye nombres ni datos de contacto.

- Solo el 1,8 % de los registros es positivo.
- Faltan 13.292 valores en tabaquismo y 1.462 en IMC, además de unos pocos en género y enfermedad cardíaca.

**Origen.** Es la versión ampliada de un conjunto público de Kaggle: contiene los 5.110 registros del [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset), con los mismos identificadores. Los derechos son de sus autores; conviene revisar sus condiciones antes de reutilizarlo.

## Decisiones

- **Un solo pipeline.** Imputación, escalado, codificación y modelo van juntos en un `Pipeline` de scikit-learn. Se ajusta solo con los datos de entrenamiento y evita filtrar información de la prueba.
- **Pesos de clase.** Con tan pocos positivos, un modelo sin ajuste acierta mucho y no detecta casi ningún caso. La regresión logística usa pesos balanceados.
- **Regresión logística.** Tuvo el mejor F1 y un ROC-AUC casi igual al de Gradient Boosting; además es rápida y fácil de interpretar.
- **Umbral de 0,2.** Prioriza no dejar pasar casos positivos, a cambio de más falsas alarmas.

## Resultados

Prueba con el 20 % de los datos (8.680 registros, 157 positivos), división estratificada y semilla 42.

| Modelo | Umbral | Exactitud | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Regresión logística | 0,5 | 0,744 | 0,054 | 0,803 | 0,102 | 0,840 |
| Gradient Boosting | 0,5 | 0,981 | 0,167 | 0,006 | 0,012 | 0,839 |
| Random Forest | 0,5 | 0,977 | 0,045 | 0,013 | 0,020 | 0,800 |
| **Regresión logística (elegida)** | **0,2** | **0,493** | **0,033** | **0,955** | **0,064** | **0,840** |

Con el umbral de 0,2 el modelo detecta 150 de los 157 casos y deja pasar 7. También marca como alto riesgo a 4.391 personas sin ACV: de cada 100 alertas, unas 3 son correctas.

## Cómo ejecutarlo

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

La aplicación abre en `http://localhost:8501`.

Para volver a ejecutar el notebook:

```bash
pip install -r requirements-dev.txt
jupyter nbconvert --to notebook --execute --inplace StrokePipeline.ipynb
```

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest
```

Son 4 pruebas sobre la aplicación: el aviso académico, un perfil de bajo riesgo, uno de alto riesgo y la entrada con datos desconocidos.

## Estructura

```text
├── app.py                  aplicación en Streamlit
├── StrokePipeline.ipynb    exploración, modelos y evaluación
├── HealthAnalytics.csv     datos
├── tests/test_app.py       pruebas de la aplicación
├── requirements.txt        dependencias de la aplicación
└── requirements-dev.txt    dependencias del notebook y las pruebas
```

## Alcance

- El puntaje no es una probabilidad clínica: los pesos de clase elevan los valores y el modelo no está calibrado.
- El umbral se eligió mirando el mismo conjunto de prueba. Una evaluación más estricta usaría validación cruzada o un tercer conjunto.
- No tiene validación clínica y se ejecuta en local.
