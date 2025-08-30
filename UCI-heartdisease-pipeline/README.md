# 🫀 Heart Disease Prediction - ML Pipeline

## 📌 Descripción

Este proyecto implementa un **pipeline de Machine Learning** para predecir la presencia de **enfermedad cardíaca** en pacientes utilizando el **dataset UCI Heart Disease**.
Incluye desde la exploración inicial, preprocesamiento, modelado y evaluación, hasta la exportación del modelo final y un script de predicción en Python.

## 📂 Estructura del proyecto

```
aws-heartdisease-pipeline/
│
├── data/
│   ├── raw/                # Datos originales
│   └── processed/          # Datos procesados y listos para modelar
│
├── notebooks/              # Notebooks organizados en etapas
│   ├── 0.0-initial-exploration.ipynb
│   ├── 2.0-cleaning-processing.ipynb
│   ├── 3.0-modeling-baseline.ipynb
│   ├── 3.1-modeling-no_imputation.ipynb
│   └── 4.0-final-model.ipynb
│
├── models/                 # Modelos entrenados
│   └── model_final.joblib
│
├── reports/                # Resultados, métricas y figuras
│   ├── figures/
│   │   ├── curvas_roc_*.png
│   │   ├── cm_modelo_final.png
│   │   └── roc_modelo_final.png
│   ├── resultados_modelos_*.csv
│   └── predicciones_test.csv
│
├── src/
│   └── model_predict.py          # Script de predicciones
│   └── model_train.py            # Script de entrenamiento
│
├── README.md
└── requirements.txt
```

---

## ⚙️ Instalación

1. Clonar el repositorio:

   ```bash
   git clone <repo-url>
   cd aws-heartdisease-pipeline
   ```
2. Crear y activar un entorno virtual:

   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```
3. Instalar dependencias:

   ```bash
   pip install -r requirements.txt
   ```

---

## 📊 Flujo del proyecto

1. **Exploración inicial** (`0.0`)

   - Análisis general del dataset crudo.
   - Revisión de variables, tipos y valores nulos.
2. **Procesamiento** (`2.0`)

   - Limpieza de datos.
   - Transformaciones y codificación categórica.
   - Guardado de datasets listos en `processed/`.
3. **Modelado** (`3.0` y `3.1`)

   - Entrenamiento de modelos baseline:
     - Regresión Logística
     - Random Forest
     - HistGradientBoosting
   - Evaluación con métricas: Accuracy, Precision, Recall, F1-score, ROC-AUC.
   - Comparación de curvas ROC.
4. **Modelo final** (`4.0`)

   - Entrenamiento definitivo.
   - Exportación del modelo (`model_final.joblib`).
   - Evaluación en test (matriz de confusión + curva ROC).
   - Guardado de predicciones en `reports/predicciones_test.csv`.
5. **Predicción en script** (`predict.py`)

   - Ejecución directa con ejemplos de pacientes.
   - Puede importarse en otros proyectos.

---

## ▶️ Uso del modelo final

### 1. Desde el script

Ejecutar:

```bash
python src/predict.py
```

Salida esperada:

```
Paciente 1 → Predicción: 1 | Probabilidad: 0.754
Paciente 2 → Predicción: 0 | Probabilidad: 0.132
Paciente 3 → Predicción: 1 | Probabilidad: 0.892
```

### 2. Importando la función `predecir`

```python
from src.predict import predecir

paciente = {
    "age": 52, "sex": "Male", "dataset": "Cleveland",
    "cp": "asymptomatic", "trestbps": 130, "chol": 250,
    "fbs": False, "restecg": "normal", "thalch": 150,
    "exang": False, "oldpeak": 1.0, "slope": "flat"
}

pred, prob = predecir(paciente)
print(pred, prob)
```

---

## 📁 Requisitos del modelo

- El modelo espera **todas las siguientes variables** como input:

  ```
  ["age", "sex", "dataset", "cp", "trestbps", "chol",
   "fbs", "restecg", "thalch", "exang", "oldpeak", "slope"]
  ```
- Variables categóricas deben coincidir con los valores originales del dataset.

---

## 🔑 Notas adicionales

- El entrenamiento del modelo se documenta en los notebooks.
- Para regenerar el modelo, basta con ejecutar `4.0-final-model.ipynb`.
- El proyecto puede adaptarse a despliegues en **AWS EC2** u otros entornos de cloud.
- Si necesitas conectar por **SSH a tu instancia en AWS**, recuerda configurar tu `~/.ssh/config` correctamente para evitar errores de conexión (ver documentación oficial de AWS).

---

## 👨‍💻 Autor

- **Jhoan Sebastián Mora Colorado**
  Bioingeniero | Machine Learning & Data Science
