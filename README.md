# Adopción de IA en profesionales de datos

## Problema de negocio

Una empresa quiere estimar qué proporción de su plantilla de profesionales de datos todavía no usa herramientas de IA, con el fin de presupuestar formación sin depender de una encuesta interna. El modelo prioriza la detección de ese colectivo, no la precisión global.

## Datos

La fuente es la **Stack Overflow Developer Survey 2025**. El proyecto trabaja únicamente con estos roles: Data engineer, AI/ML engineer, Data scientist, Data or business analyst, Database administrator or engineer y Applied scientist.

Coloca el CSV de trabajo en:

```text
data_sample/develop_dataset_2025.csv
```

Los CSV están excluidos de Git por tamaño; no deben subirse al repositorio.

## Target y prevención de leakage

`use_AI` vale `1` para quien declara usar IA a diario, semanalmente o de forma mensual/infrecuente; vale `0` solo para quien responde “No, and I don't plan to”. Las respuestas “No, but I plan to soon” y los targets nulos se excluyen.

Se descartan `AISelect`, `AISent`, `AIThreat`, `AIOpen`, `AIHuman`, `LearnCodeAI` y `AILearnHow`, porque revelan o presuponen uso de IA y producirían *data leakage*. También se excluyen `EmploymentAddl`, `LearnCode` y `JobSat` por complejidad/bajo beneficio, y `YearsCode` por multicolinealidad con `WorkExp`.

## Metodología

- Split estratificado train/test (80/20).
- Agrupación de países poco frecuentes ajustada únicamente con train.
- `ColumnTransformer`: log + mediana para compensación anual, mediana para experiencia, orden real para edad y one-hot para el resto de variables categóricas.
- Comparativa mediante `StratifiedKFold` de Dummy, Logistic Regression, Random Forest, Gradient Boosting, KNN y SVM.
- Ajuste de los tres mejores modelos con `RandomizedSearchCV` exclusivamente sobre train.
- Evaluación final única sobre test, matriz de confusión e interpretación de variables.

La métrica primaria es el **recall de la clase 0**. Es el porcentaje de personas que no usan IA que se detectan correctamente. Accuracy no es apropiada como criterio principal por el desbalanceo de clases. Como salvaguarda, se descartan en CV los modelos con recall de clase 1 inferior a 0,50, para evitar soluciones degeneradas que predicen una única clase.

## Estructura

```text
src/notebooks/
├── 01_eda.ipynb             # Exploración y decisiones de variables
├── 02_preprocessing.ipynb   # Transformaciones y baselines
└── 03_modeling.ipynb        # CV, tuning, test final y persistencia
models/                      # Se genera al ejecutar 03_modeling.ipynb
main.ipynb                   # Resumen ejecutivo del proyecto
```

## Reproducción

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Ejecuta los notebooks en orden. Antes de ejecutar `03_modeling.ipynb`, asegúrate de que el CSV está presente en `data_sample/develop_dataset_2025.csv`.

Al terminar el notebook de modelado se generan:

```text
models/modelo_final.joblib
models/preprocessor_fitted.joblib
```

## Resultados

El modelo seleccionado es **Logistic Regression** (`C=0.5`, `class_weight='balanced'`).

| Métrica | Resultado |
| --- | ---: |
| Recall clase 0 en CV | 0,598 |
| Recall clase 0 en test | 0,579 |
| F1 clase 0 en test | 0,340 |
| Recall clase 1 en test | 0,700 |
| Accuracy en test | 0,680 |

En el test, el modelo identifica correctamente el 57,9% de profesionales que no usan IA. Su precisión para esa clase es 0,24: se prioriza no dejar fuera a posibles candidatos a formación, aceptando que parte de las personas señaladas sí usan IA. El notebook realiza una única evaluación final en test; esos valores no se usan para volver a ajustar el modelo.
