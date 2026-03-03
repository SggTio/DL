"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Entrenar el modelo MLP optimizado, generar su matriz de confusión y comparar 
           su rendimiento con los modelos base en un gráfico de barras.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import os
import sys

# Añadir el directorio actual al path para importar el script de baselines
sys.path.append(os.path.dirname(__file__))
from _03_baseline_training import entrenar_evaluar_baselines

def entrenar_modelo_optimizado(dir_datos='datos/processed/', dir_reportes='reports/figures/'):
    """
    Entrena un MLP con arquitectura profunda y genera visualizaciones comparativas.

    Args:
        dir_datos (str): Carpeta con datos procesados.
        dir_reportes (str): Carpeta para guardar gráficos.

    Returns:
        tuple: (accuracy, f1_score) del modelo optimizado.
    """
    os.makedirs(dir_reportes, exist_ok=True)
    X_train = pd.read_csv(os.path.join(dir_datos, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(dir_datos, "y_train.csv")).values.ravel()
    X_test = pd.read_csv(os.path.join(dir_datos, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(dir_datos, "y_test.csv")).values.ravel()

    # Hiperparámetros optimizados
    mlp_opt = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=1000,
        early_stopping=True,
        random_state=42
    )

    mlp_opt.fit(X_train, y_train)
    preds = mlp_opt.predict(X_test)

    # Métricas
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')

    # Matriz de Confusión
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    plt.title('Matriz de Confusión - MLP Optimizado')
    plt.ylabel('Real')
    plt.xlabel('Predicho')
    plt.savefig(os.path.join(dir_reportes, "04_cm_optimized.png"))
    plt.close()

    print(f"Modelo Optimizado entrenado. Acc: {acc:.4f}, F1: {f1:.4f}")
    return acc, f1

def generar_reporte_comparativo(baselines, opt_acc, opt_f1, dir_reportes='reports/figures/'):
    """
    Crea un gráfico de barras comparando Accuracy y F1 de todos los modelos.

    Args:
        baselines (dict): Resultados de modelos base.
        opt_acc (float): Accuracy modelo optimizado.
        opt_f1 (float): F1 modelo optimizado.
        dir_reportes (str): Carpeta para guardar gráficos.
    """
    modelos = list(baselines.keys()) + ['MLP_Optimizado']
    accuracies = [baselines[m]['acc'] for m in baselines.keys()] + [opt_acc]
    f1_scores = [baselines[m]['f1'] for m in baselines.keys()] + [opt_f1]

    x = np.arange(len(modelos))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracies, width, label='Accuracy', color='skyblue')
    ax.bar(x + width/2, f1_scores, width, label='F1-Score', color='salmon')

    ax.set_ylabel('Puntuación')
    ax.set_title('Comparativa de Rendimiento de Modelos')
    ax.set_xticks(x)
    ax.set_xticklabels(modelos)
    ax.legend()
    ax.set_ylim(0, 1)

    plt.savefig(os.path.join(dir_reportes, "05_comparativa_modelos.png"))
    plt.close()
    print("Gráfico comparativo guardado.")

if __name__ == "__main__":
    # 1. Obtener métricas base
    met_base = entrenar_evaluar_baselines()
    
    # 2. Entrenar optimizado
    acc_o, f1_o = entrenar_modelo_optimizado()
    
    # 3. Comparar
    generar_reporte_comparativo(met_base, acc_o, f1_o)
