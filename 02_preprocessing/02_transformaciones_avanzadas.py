"""
Autores: Santiago Gil Gallego y Mauricio Morales Osorio
Propósito: Implementar transformaciones avanzadas de datos (RobustScaler y PowerTransformer)
           para manejar valores atípicos y distribuciones no gaussianas. 
           Se utiliza una división 70/15/15 (Train/Val/Test) para una evaluación robusta.
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler, PowerTransformer

def hex_to_rgb(hex_str):
    """
    Convierte una cadena hexadecimal de color a una tupla RGB.

    Args:
        hex_str (str): Valor hexadecimal (ej. 'FFFFFF').

    Returns:
        tuple: (R, G, B) como enteros.

    Ejemplo:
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

def cargar_y_limpiar_base(ruta_entrada):
    """
    Carga el dataset original, limpia nulos, transforma colores a RGB y codifica el target.

    Args:
        ruta_entrada (str): Ruta al archivo CSV original.

    Returns:
        pd.DataFrame: DataFrame limpio con ingeniería de variables básica.

    Ejemplo:
        df = cargar_y_limpiar_base('datos/gender_classifier_twitter.csv')
    """
    try:
        df = pd.read_csv(ruta_entrada, encoding='latin1')
    except Exception:
        df = pd.read_csv(ruta_entrada)

    # Limpieza básica siguiendo criterios previos
    df = df.dropna(subset=['gender'])
    df = df[df['gender'] != 'unknown']
    
    # Selección de columnas de interés
    cols_interes = ['gender', 'gender:confidence', 'profile_yn:confidence', 'fav_number', 
                    'retweet_count', 'tweet_count', 'link_color', 'sidebar_color']
    df = df[cols_interes].copy()

    # Ingeniería de colores: Hex -> RGB
    for col in ['link_color', 'sidebar_color']:
        rgb = df[col].apply(hex_to_rgb)
        df[f'{col}_R'], df[f'{col}_G'], df[f'{col}_B'] = zip(*rgb)
    
    df.drop(columns=['link_color', 'sidebar_color'], inplace=True)

    # Codificación de Target (0=brand, 1=female, 2=male)
    le = LabelEncoder()
    df['gender'] = le.fit_transform(df['gender'])
    
    return df

def dividir_datos_estratificado(df):
    """
    Divide el DataFrame en conjuntos de entrenamiento, validación y prueba (70/15/15).

    Args:
        df (pd.DataFrame): DataFrame completo.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)

    Ejemplo:
        X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos_estratificado(df)
    """
    X = df.drop(columns=['gender'])
    y = df['gender']
    
    # Primera división: 70% Train, 30% Temporal
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    
    # Segunda división: Dividir el 30% temporal en dos partes iguales (15% Val, 15% Test)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def procesar_y_guardar_escalado(X_sets, y_sets, scaler, nombre_carpeta, base_path='datos/processed/'):
    """
    Aplica un escalador a los conjuntos de datos y guarda los resultados en CSV.

    Args:
        X_sets (tuple): (X_train, X_val, X_test) sin escalar.
        y_sets (tuple): (y_train, y_val, y_test).
        scaler (object): Instancia del escalador de sklearn.
        nombre_carpeta (str): Nombre de la subcarpeta (standard, robust, power).
        base_path (str): Ruta base para guardar.

    Returns:
        None

    Ejemplo:
        procesar_y_guardar_escalado((X_train, X_val, X_test), (y_train, y_val, y_test), StandardScaler(), 'standard')
    """
    X_train, X_val, X_test = X_sets
    y_train, y_val, y_test = y_sets
    
    ruta_salida = os.path.join(base_path, nombre_carpeta)
    os.makedirs(ruta_salida, exist_ok=True)
    
    # AJUSTE CRÍTICO: Fit solo en Train, transformar en todos
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convertir a DataFrame para guardar con nombres de columnas
    cols = X_train.columns
    pd.DataFrame(X_train_scaled, columns=cols).to_csv(os.path.join(ruta_salida, "X_train.csv"), index=False)
    pd.DataFrame(X_val_scaled, columns=cols).to_csv(os.path.join(ruta_salida, "X_val.csv"), index=False)
    pd.DataFrame(X_test_scaled, columns=cols).to_csv(os.path.join(ruta_salida, "X_test.csv"), index=False)
    
    # Guardar targets (y) en la misma carpeta para independencia de experimentos
    y_train.to_csv(os.path.join(ruta_salida, "y_train.csv"), index=False)
    y_val.to_csv(os.path.join(ruta_salida, "y_val.csv"), index=False)
    y_test.to_csv(os.path.join(ruta_salida, "y_test.csv"), index=False)
    
    print(f"Pipeline '{nombre_carpeta}' completado:")
    print(f"  - X_train shape: {X_train_scaled.shape}")
    print(f"  - Guardado en: {ruta_salida}\n")

if __name__ == "__main__":
    ruta_dataset = 'datos/gender_classifier_twitter.csv'
    
    if os.path.exists(ruta_dataset):
        # 1. Cargar y limpiar (Base unscaled)
        df_base = cargar_y_limpiar_base(ruta_dataset)
        
        # 2. División única (Estratificada 70/15/15)
        X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos_estratificado(df_base)
        
        X_sets = (X_train, X_val, X_test)
        y_sets = (y_train, y_val, y_test)
        
        print("Iniciando generación de tensores escalados...\n")
        
        # 3. Pipeline 1: StandardScaler
        procesar_y_guardar_escalado(X_sets, y_sets, StandardScaler(), 'standard')
        
        # 4. Pipeline 2: RobustScaler
        procesar_y_guardar_escalado(X_sets, y_sets, RobustScaler(), 'robust')
        
        # 5. Pipeline 3: PowerTransformer (Yeo-Johnson)
        procesar_y_guardar_escalado(X_sets, y_sets, PowerTransformer(method='yeo-johnson'), 'power')
        
        print("Todas las transformaciones avanzadas se han completado con éxito.")
    else:
        print(f"Error: No se encontró el dataset en {ruta_dataset}")
