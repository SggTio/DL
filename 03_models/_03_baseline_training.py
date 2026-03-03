"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Entrenar modelos base (Perceptrón y MLP simple) y generar sus matrices de confusión.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import os

def entrenar_evaluar_baselines(dir_datos='datos/processed/', dir_reportes='reports/figures/'):
    """
    Entrena modelos base y guarda la matriz de confusión del mejor modelo base.

    Args:
        dir_datos (str): Carpeta con datos procesados.
        dir_reportes (str): Carpeta para guardar gráficos.

    Returns:
        dict: Métricas de los modelos.
    """
    os.makedirs(dir_reportes, exist_ok=True)
    X_train = pd.read_csv(os.path.join(dir_datos, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(dir_datos, "y_train.csv")).values.ravel()
    X_test = pd.read_csv(os.path.join(dir_datos, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(dir_datos, "y_test.csv")).values.ravel()

    modelos = {
        "Perceptron": Perceptron(random_state=42),
        "MLP_Simple": MLPClassifier(hidden_layer_sizes=(11,), max_iter=500, random_state=42)
    }

    resultados = {}

    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        preds = modelo.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average='macro')
        resultados[nombre] = {'acc': acc, 'f1': f1}

        # Guardar matriz de confusión para MLP_Simple (considerado el mejor baseline)
        if nombre == "MLP_Simple":
            cm = confusion_matrix(y_test, preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Matriz de Confusión - {nombre}')
            plt.ylabel('Real')
            plt.xlabel('Predicho')
            plt.savefig(os.path.join(dir_reportes, "03_cm_best_baseline.png"))
            plt.close()

    print("Entrenamiento de baselines finalizado.")
    return resultados

if __name__ == "__main__":
    entrenar_evaluar_baselines()
