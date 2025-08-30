"""
Script Name: predict.py
Description: Script para realizar predicciones de enfermedad cardíaca utilizando 
             el modelo entrenado (Regresión Logística sobre UCI Heart Disease).
             
Author: Jhoan Mora
Date: 27 August, 2025
Version: 1.0

Usage:
    $ python src/predict.py

Parameters:
    - No requiere parámetros por CLI.
    - El script carga el modelo entrenado desde `models/model_final.joblib` 
      y ejecuta ejemplos de predicción.

Example:
    $ python src/predict.py
    Paciente 1 → Predicción: 1 | Probabilidad: 0.754

Notes:
    - El modelo debe estar previamente entrenado y guardado en la ruta indicada.
    - Las variables de entrada esperadas son:
      ["age", "sex", "dataset", "cp", "trestbps", "chol",
       "fbs", "restecg", "thalch", "exang", "oldpeak", "slope"]
    - La función `predecir()` puede ser importada en otros scripts para uso personalizado.
"""

import joblib
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Any

# ================================
# Configuración
# ================================
MODEL_PATH = Path("models/model_final.joblib")
FEATURES = [
    "age", "sex", "dataset", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalch", "exang", "oldpeak", "slope"
]

# Cargar modelo entrenado
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError as e:
    raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}. "
                       "Ejecute el notebook 4.0 para entrenarlo.") from e


# ================================
# Función principal
# ================================
def predecir(datos_paciente: Dict[str, Any]) -> Tuple[int, float]:
    """
    Realiza la predicción para un paciente.

    Parameters
    ----------
    datos_paciente : dict
        Diccionario con los datos del paciente. Debe incluir TODAS las variables en FEATURES.

    Returns
    -------
    Tuple[int, float]
        - pred: 0 (sano) o 1 (enfermedad).
        - prob: probabilidad de enfermedad.
    """
    # Validación de columnas
    missing = set(FEATURES) - set(datos_paciente.keys())
    if missing:
        raise ValueError(f"Faltan columnas en el input: {missing}")

    X = pd.DataFrame([datos_paciente], columns=FEATURES)

    if X.isnull().any().any():
        raise ValueError("El input contiene valores nulos.")

    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0, 1])

    return pred, prob


# ================================
# Ejecución directa
# ================================
if __name__ == "__main__":
    ejemplos = [
        {
            "age": 52, "sex": "Male", "dataset": "Cleveland",
            "cp": "asymptomatic", "trestbps": 130, "chol": 250,
            "fbs": False, "restecg": "normal", "thalch": 150,
            "exang": False, "oldpeak": 1.0, "slope": "flat"
        },
        {
            "age": 40, "sex": "Female", "dataset": "Cleveland",
            "cp": "typical angina", "trestbps": 120, "chol": 190,
            "fbs": False, "restecg": "normal", "thalch": 170,
            "exang": False, "oldpeak": 0.2, "slope": "upsloping"
        },
        {
            "age": 65, "sex": "Male", "dataset": "Cleveland",
            "cp": "non-anginal pain", "trestbps": 145, "chol": 300,
            "fbs": True, "restecg": "lv hypertrophy", "thalch": 130,
            "exang": True, "oldpeak": 2.5, "slope": "downsloping"
        }
    ]

    for i, paciente in enumerate(ejemplos, start=1):
        pred, prob = predecir(paciente)
        print(f"Paciente {i} → Predicción: {pred} | Probabilidad: {prob:.3f}")