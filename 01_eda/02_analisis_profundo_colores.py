"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Analizar en profundidad si los componentes RGB extraídos de los colores de Twitter
           tienen poder discriminativo entre los géneros (male, female, brand).
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np

def cargar_datos_procesados(ruta_x, ruta_y):
    """
    Carga y combina las características y etiquetas de los conjuntos de entrenamiento.

    Args:
        ruta_x (str): Ruta al archivo CSV con las características (X_train.csv).
        ruta_y (str): Ruta al archivo CSV con las etiquetas (y_train.csv).

    Returns:
        pd.DataFrame: DataFrame combinado con características y target.

    Ejemplo:
        df = cargar_datos_procesados('datos/processed/X_train.csv', 'datos/processed/y_train.csv')
    """
    X = pd.read_csv(ruta_x)
    y = pd.read_csv(ruta_y)
    # Concatenamos horizontalmente asegurando que coincidan los índices
    df = pd.concat([X, y], axis=1)
    return df

def generar_violin_plots_rgb(df, carpeta_salida='reports/figures/'):
    """
    Genera gráficos de violín para los componentes RGB agrupados por género.

    Args:
        df (pd.DataFrame): DataFrame que contiene las columnas RGB y el target 'gender'.
        carpeta_salida (str): Carpeta donde se guardará la imagen final.

    Returns:
        str: Ruta del archivo guardado.

    Ejemplo:
        ruta = generar_violin_plots_rgb(df)
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    
    # Identificar columnas RGB
    color_cols = [c for c in df.columns if '_R' in c or '_G' in c or '_B' in c]
    
    if not color_cols:
        print("No se encontraron columnas RGB en el dataset.")
        return None

    # Configuración de la figura
    plt.figure(figsize=(20, 12))
    plt.suptitle('Distribución de Componentes RGB por Género (Datos Escalados)', fontsize=18)

    for i, col in enumerate(color_cols):
        plt.subplot(2, 3, i + 1)
        # Usamos paleta de colores para distinguir géneros
        # 0: brand, 1: female, 2: male (supuesto por LabelEncoder alfabético)
        sns.violinplot(x='gender', y=col, data=df, inner="quartile", palette="Set2")
        plt.title(f'Distribución de {col}')
        plt.xlabel('Género (Codificado: 0=Brand, 1=Female, 2=Male)')
        plt.ylabel('Valor Estandarizado')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    ruta_guardado = os.path.join(carpeta_salida, '06_distribucion_rgb_por_genero.png')
    plt.savefig(ruta_guardado, dpi=300)
    plt.close()
    
    print(f"Éxito: Visualizaciones guardadas en {ruta_guardado}")
    return ruta_guardado

def imprimir_resumen_estadistico(df):
    """
    Imprime un resumen de las medias por género y analiza el solapamiento.

    Args:
        df (pd.DataFrame): DataFrame con los datos de entrenamiento.

    Returns:
        None

    Ejemplo:
        imprimir_resumen_estadistico(df)
    """
    color_cols = [c for c in df.columns if '_R' in c or '_G' in c or '_B' in c]
    
    # Agrupar por género y calcular media
    medias_por_genero = df.groupby('gender')[color_cols].mean()
    
    print("\n" + "="*60)
    print("RESUMEN ESTADÍSTICO: MEDIAS DE COMPONENTES RGB POR GÉNERO")
    print("="*60)
    print(medias_por_genero)
    print("-" * 60)
    
    # Calcular la diferencia máxima entre grupos para cada componente
    max_diff = medias_por_genero.max() - medias_por_genero.min()
    print("\nDIFERENCIA MÁXIMA ENTRE MEDIAS DE GRUPOS:")
    print(max_diff)
    
    # Conclusión basada en la desviación estándar (los datos están escalados, 
    # por lo que una diferencia > 0.1 es notable)
    if max_diff.max() < 0.15:
        print("\nANÁLISIS: Las distribuciones están altamente solapadas.")
        print("Las variables de color tienen un bajo poder discriminativo individual.")
    else:
        print("\nANÁLISIS: Se detectan ligeras diferencias en las distribuciones.")
        print("Ciertas combinaciones de colores podrían ayudar al modelo a distinguir clases.")
    print("="*60 + "\n")

if __name__ == "__main__":
    # Rutas relativas
    ruta_x = 'datos/processed/X_train.csv'
    ruta_y = 'datos/processed/y_train.csv'
    
    # Cambiamos al directorio de trabajo correcto si es necesario
    # (El script asume ejecutarse desde la carpeta 'taller_1')
    
    if os.path.exists(ruta_x) and os.path.exists(ruta_y):
        try:
            df_full = cargar_datos_procesados(ruta_x, ruta_y)
            generar_violin_plots_rgb(df_full)
            imprimir_resumen_estadistico(df_full)
        except Exception as e:
            print(f"Error durante el procesamiento: {e}")
    else:
        print(f"Error: No se encontraron los archivos en {ruta_x} o {ruta_y}.")
        print("Por favor, ejecute 02_preprocessing/02_data_prep.py primero.")
