"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Limpiar el dataset, realizar ingeniería de variables, 
           codificar etiquetas y dividir los datos en conjuntos de entrenamiento, validación y prueba.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

def hex_to_rgb(hex_str):
    """
    Convierte una cadena hexadecimal de color a una tupla RGB.

    Args:
        hex_str (str): Valor hexadecimal (ej. 'FFFFFF').

    Returns:
        tuple: (R, G, B) como enteros.

    Example:
        r, g, b = hex_to_rgb('FF0000')
    """
    try:
        if pd.isna(hex_str) or not isinstance(hex_str, str):
            return 0, 0, 0
        hex_str = hex_str.lstrip('#')
        if len(hex_str) != 6: return 0, 0, 0
        return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))
    except:
        return 0, 0, 0

def preprocesar_y_dividir(ruta_entrada, ruta_salida='datos/processed/'):
    """
    Ejecuta el pipeline completo de limpieza y división de datos.

    Args:
        ruta_entrada (str): Ruta al CSV original.
        ruta_salida (str): Carpeta para guardar los archivos procesados.

    Returns:
        dict: Diccionario con las rutas de los archivos generados.
    """
    os.makedirs(ruta_salida, exist_ok=True)
    try:
        df = pd.read_csv(ruta_entrada, encoding='latin1')
    except Exception:
        df = pd.read_csv(ruta_entrada)

    # Limpieza básica
    df = df.dropna(subset=['gender'])
    df = df[df['gender'] != 'unknown']
    
    # Selección de columnas (metadatos)
    cols_interes = ['gender', 'gender:confidence', 'profile_yn:confidence', 'fav_number', 
                    'retweet_count', 'tweet_count', 'link_color', 'sidebar_color']
    df = df[cols_interes].copy()

    # Ingeniería de colores
    for col in ['link_color', 'sidebar_color']:
        rgb = df[col].apply(hex_to_rgb)
        df[f'{col}_R'], df[f'{col}_G'], df[f'{col}_B'] = zip(*rgb)
    
    df.drop(columns=['link_color', 'sidebar_color'], inplace=True)

    # Codificación de Target
    le = LabelEncoder()
    df['gender'] = le.fit_transform(df['gender'])

    # División (70% Train, 15% Val, 15% Test)
    X = df.drop(columns=['gender'])
    y = df['gender']
    
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    # Escalamiento
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Guardar archivos
    pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(os.path.join(ruta_salida, "X_train.csv"), index=False)
    pd.DataFrame(X_val_scaled, columns=X.columns).to_csv(os.path.join(ruta_salida, "X_val.csv"), index=False)
    pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(os.path.join(ruta_salida, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(ruta_salida, "y_train.csv"), index=False)
    y_val.to_csv(os.path.join(ruta_salida, "y_val.csv"), index=False)
    y_test.to_csv(os.path.join(ruta_salida, "y_test.csv"), index=False)
    
    print("Preprocesamiento completado. Archivos guardados en:", ruta_salida)

if __name__ == "__main__":
    preprocesar_y_dividir('datos/gender_classifier_twitter.csv')
