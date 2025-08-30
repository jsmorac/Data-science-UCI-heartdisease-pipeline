"""
Script Name: train_model.py
Description: Script para entrenar un modelo de predicción de enfermedad cardíaca
             utilizando el dataset procesado de UCI Heart Disease.

Author: Jhoan Mora
Date: 27 August, 2025
Version: 1.0

Usage:
    $ python src/train_model.py

Parameters:
    - No requiere parámetros por CLI.
    - El script carga los datos desde `data/processed/heart_disease_uci_ready.csv`
      y entrena el modelo final.
    - Guarda el modelo entrenado en `models/model_final.joblib`.
    - Exporta métricas y gráficas en `reports/`.

Example:
    $ python src/train_model.py
    Modelo entrenado y guardado en models/model_final.joblib

Notes:
    - Las columnas "ca" y "thal" se eliminan por alta cantidad de valores faltantes.
    - El preprocesamiento incluye imputación, escalado y codificación one-hot.
    - Modelo final: Logistic Regression (se puede cambiar en la sección MAIN).
"""

import joblib
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve, auc, confusion_matrix
)


# ================================
# Configuración de rutas
# ================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports"
FIGURES_DIR = RESULTS_DIR / "figures"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ================================
# Función de entrenamiento
# ================================
def train_and_evaluate(model=None):
    """
    Entrena y evalúa un modelo de ML sobre el dataset UCI Heart Disease.

    Parameters
    ----------
    model : sklearn estimator, optional
        Modelo a entrenar. Por defecto LogisticRegression.

    Returns
    -------
    model : sklearn Pipeline
        Modelo entrenado listo para predicciones.
    """

    # ----------------------------
    # 1. Cargar y preparar datos
    # ----------------------------
    df = pd.read_csv(DATA_DIR / "heart_disease_uci_ready.csv")

    # Eliminar columnas con muchos NaN
    df = df.drop(columns=["ca", "thal"])
    # Eliminar filas con slope vacío
    df = df.dropna(subset=["slope"]).copy()

    num_cols = ["age", "trestbps", "chol", "thalch", "oldpeak"]
    cat_cols = ["sex", "dataset", "cp", "fbs", "restecg", "exang", "slope"]

    X = df[num_cols + cat_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ----------------------------
    # 2. Preprocesamiento
    # ----------------------------
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols)
        ]
    )

    # ----------------------------
    # 3. Modelo
    # ----------------------------
    if model is None:
        model = LogisticRegression(max_iter=500, random_state=42)

    final_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", model)
    ])

    final_model.fit(X_train, y_train)

    # ----------------------------
    # 4. Evaluación
    # ----------------------------
    y_pred = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]

    # Reporte
    report = classification_report(y_test, y_pred, output_dict=True)
    roc = roc_auc_score(y_test, y_proba)
    print("ROC AUC:", roc)

    # Guardar métricas en CSV
    df_report = pd.DataFrame(report).transpose()
    df_report["roc_auc"] = roc
    df_report.to_csv(RESULTS_DIR / "metrics_model_final.csv")

    # ----------------------------
    # 5. Gráficas
    # ----------------------------
    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curva ROC - Modelo Final")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(FIGURES_DIR / "roc_modelo_final.png", dpi=300)
    plt.close()

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicho")
    plt.ylabel("Real")
    plt.title("Matriz de Confusión - Modelo Final")
    plt.savefig(FIGURES_DIR / "cm_modelo_final.png", dpi=300)
    plt.close()

    # ----------------------------
    # 6. Guardar modelo
    # ----------------------------
    joblib.dump(final_model, MODELS_DIR / "model_final.joblib")
    print(f"Modelo entrenado y guardado en {MODELS_DIR / 'model_final.joblib'}")

    return final_model


# ================================
# MAIN
# ================================
if __name__ == "__main__":
    train_and_evaluate()
