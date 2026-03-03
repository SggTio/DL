"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Realizar el análisis exploratorio de datos (EDA) inicial, 
           visualizando distribuciones y correlaciones para entender la calidad del dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def cargar_datos(ruta_archivo):
    """
    Carga el dataset original manejando posibles errores de codificación.

    Args:
        ruta_archivo (str): Ruta al archivo CSV.

    Returns:
        pd.DataFrame: DataFrame cargado.

    Example:
        df = cargar_datos('datos/gender_classifier_twitter.csv')
    """
    try:
        return pd.read_csv(ruta_archivo, encoding='latin1')
    except Exception:
        return pd.read_csv(ruta_archivo)

def generar_visualizaciones_eda(df, carpeta_salida='reports/figures/'):
    """
    Genera y guarda gráficos de distribución y correlación.

    Args:
        df (pd.DataFrame): DataFrame con los datos.
        carpeta_salida (str): Carpeta donde se guardarán los .png.

    Returns:
        None

    Example:
        generar_visualizaciones_eda(df)
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    
    # Filtrar columnas numéricas relevantes
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                if 'id' not in c.lower() and 'confidence' not in c.lower()]

    # 1. Distribuciones
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(num_cols[:6]):
        plt.subplot(2, 3, i + 1)
        sns.histplot(df[col].dropna(), kde=True, color='skyblue')
        plt.title(f'Distribución de {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta_salida, '01_distribuciones_numericas.png'))
    plt.close()

    # 2. Correlación
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Matriz de Correlación')
    plt.savefig(os.path.join(carpeta_salida, '02_matriz_correlacion.png'))
    plt.close()
    print(f"Visualizaciones guardadas en {carpeta_salida}")

if __name__ == "__main__":
    df_raw = cargar_datos('datos/gender_classifier_twitter.csv')
    generar_visualizaciones_eda(df_raw)
