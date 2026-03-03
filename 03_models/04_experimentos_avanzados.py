"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Ejecutar una rejilla de experimentos (3 arquitecturas x 3 métodos de escalado)
           para identificar la combinación óptima de preprocesamiento y diseño de red neuronal.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

def cargar_datos_experimento(metodo, base_path='datos/processed/'):
    """
    Carga los conjuntos de entrenamiento y prueba para un método de escalado específico.

    Args:
        metodo (str): Nombre de la subcarpeta (standard, robust, power).
        base_path (str): Ruta base donde residen las subcarpetas de datos.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)

    Ejemplo:
        X_tr, X_ts, y_tr, y_ts = cargar_datos_experimento('robust')
    """
    ruta = os.path.join(base_path, metodo)
    X_train = pd.read_csv(os.path.join(ruta, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(ruta, 'X_test.csv'))
    # y_train y y_test suelen ser Series, usamos squeeze para asegurar 1D si es necesario
    y_train = pd.read_csv(os.path.join(ruta, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(ruta, 'y_test.csv')).values.ravel()
    
    return X_train, X_test, y_train, y_test

def ejecutar_malla_experimentos(arquitecturas, metodos_escalado):
    """
    Entrena y evalúa todas las combinaciones de arquitectura y escalado.

    Args:
        arquitecturas (dict): Diccionario con nombres de modelos y sus hiperparámetros.
        metodos_escalado (list): Lista de strings con los métodos a probar.

    Returns:
        list: Lista de diccionarios con los resultados de cada experimento.

    Ejemplo:
        res = ejecutar_malla_experimentos(arqs, ['standard', 'robust'])
    """
    resultados = []
    
    for metodo in metodos_escalado:
        print(f"\n--- Cargando datos con escalado: {metodo} ---")
        X_train, X_test, y_train, y_test = cargar_datos_experimento(metodo)
        
        for nombre_arq, params in arquitecturas.items():
            print(f"Entrenando {nombre_arq}...")
            
            # Inicializar MLP con parámetros base y específicos de la arquitectura
            mlp = MLPClassifier(
                early_stopping=True,
                max_iter=1500,
                random_state=42,
                **params
            )
            
            # Entrenamiento
            mlp.fit(X_train, y_train)
            
            # Predicción y Evaluación
            y_pred = mlp.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            
            resultados.append({
                'Escalado': metodo,
                'Arquitectura': nombre_arq,
                'Accuracy': acc,
                'F1_Macro': f1
            })
            
    return resultados

def generar_reporte_visual(resultados, ruta_figura='reports/figures/07_malla_experimentos_bono.png'):
    """
    Crea un gráfico de barras comparativo de Accuracy por arquitectura y escalado.

    Args:
        resultados (list): Lista de diccionarios con métricas.
        ruta_figura (str): Ruta donde se guardará la imagen.

    Returns:
        None

    Ejemplo:
        generar_reporte_visual(lista_resultados)
    """
    df_res = pd.DataFrame(resultados)
    os.makedirs(os.path.dirname(ruta_figura), exist_ok=True)
    
    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")
    
    # Gráfico agrupado por Arquitectura, comparando métodos de Escalado
    ax = sns.barplot(
        x='Arquitectura', 
        y='Accuracy', 
        hue='Escalado', 
        data=df_res, 
        palette='viridis'
    )
    
    plt.title('Comparativa de Accuracy: Arquitecturas vs Métodos de Escalado', fontsize=15)
    plt.ylim(0, df_res['Accuracy'].max() * 1.1) # Ajustar límite Y para legibilidad
    plt.ylabel('Accuracy (Test Set)')
    plt.xlabel('Arquitectura de Red Neuronal')
    
    # Añadir etiquetas de valor sobre las barras
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.3f}', 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha='center', va='center', 
                   xytext=(0, 9), 
                   textcoords='offset points',
                   fontsize=10)

    plt.tight_layout()
    plt.savefig(ruta_figura, dpi=300)
    plt.close()
    print(f"\nÉxito: Gráfico guardado en {ruta_figura}")

def imprimir_tabla_resultados(resultados):
    """
    Muestra los resultados finales en formato de tabla Markdown para la consola.

    Args:
        resultados (list): Lista de diccionarios con métricas.

    Returns:
        None

    Ejemplo:
        imprimir_tabla_resultados(resultados)
    """
    df = pd.DataFrame(resultados)
    print("\n" + "="*80)
    print("TABLA DE RESULTADOS DE EXPERIMENTOS AVANZADOS")
    print("="*80)
    # Formatear como Markdown simple
    header = "| Escalado | Arquitectura | Accuracy | F1-Macro |"
    separator = "|----------|--------------|----------|----------|"
    print(header)
    print(separator)
    for res in resultados:
        print(f"| {res['Escalado']:8} | {res['Arquitectura']:12} | {res['Accuracy']:.4f}   | {res['F1_Macro']:.4f}   |")
    print("="*80 + "\n")

if __name__ == "__main__":
    # Definición de arquitecturas según requerimientos
    dicc_arquitecturas = {
        'MLP_Ancho': {
            'hidden_layer_sizes': (256,), 
            'activation': 'relu', 
            'solver': 'adam'
        },
        'MLP_Profundo': {
            'hidden_layer_sizes': (64, 64, 32), 
            'activation': 'relu', 
            'solver': 'adam'
        },
        'MLP_Tanh': {
            'hidden_layer_sizes': (128, 64), 
            'activation': 'tanh', 
            'solver': 'sgd', 
            'momentum': 0.9
        }
    }
    
    metodos = ['standard', 'robust', 'power']
    
    # Verificar que existen los datos procesados antes de iniciar
    if os.path.exists('datos/processed/standard/X_train.csv'):
        try:
            res_totales = ejecutar_malla_experimentos(dicc_arquitecturas, metodos)
            generar_reporte_visual(res_totales)
            imprimir_tabla_resultados(res_totales)
        except Exception as e:
            print(f"Error crítico durante la ejecución: {e}")
    else:
        print("Error: No se detectaron los datos escalados. Ejecute '02_preprocessing/02_transformaciones_avanzadas.py' primero.")
