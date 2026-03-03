# Clasificación de Género en Twitter mediante Redes Neuronales (FFNN)

Este proyecto tiene como objetivo la clasificación de género en perfiles de Twitter utilizando únicamente metadatos numéricos y estéticos, sin emplear técnicas de Procesamiento de Lenguaje Natural (NLP). El desarrollo sigue un enfoque académico y profesional, estructurado en fases modulares.

## Requisitos

Se require tener instalado:
*   [Python 3.11+](https://www.python.org/)
*   [Poetry](https://python-poetry.org/docs/#installation) (opcional, para gestión de entorno virtual)
*   [Git](https://git-scm.com/)

## Instalación y Configuración

### 1. Clonar el repositorio
```bash
git clone <url-del-repositorio>
cd twitter-gender-classification
```

### 2. Configurar el entorno virtual

#### Opción A: Usando Poetry (Recomendado)
```bash
poetry install
poetry shell
```

#### Opción B: Usando Pip y venv
```bash
python -m venv .venv
# En Windows:
.venv\Scripts\activate
# En macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Estructura del Proyecto

*   `01_eda/`: Análisis Exploratorio de Datos inicial y visualizaciones.
*   `02_preprocessing/`: Limpieza de datos, ingeniería de variables (HEX a RGB) y división de datasets.
*   `03_models/`: Entrenamiento de modelos base y modelo optimizado.
*   `datos/`: Contiene el dataset original (`gender_classifier_twitter.csv`) y los datos procesados en `datos/processed/`.
*   `reports/figures/`: Gráficos, matrices de confusión y comparativas de rendimiento.
*   `informe.md`: Informe técnico detallado con hallazgos y conclusiones.

## Cómo ejecutar el proyecto

Para reproducir el flujo completo del proyecto, ejecuta los scripts en el siguiente orden:

### Paso 1: Análisis Exploratorio (EDA)
Genera gráficos de distribución y matrices de correlación iniciales.
```bash
python 01_eda/01_eda_analysis.py
```

### Paso 2: Preprocesamiento y División de Datos
Limpia el dataset, realiza ingeniería de características y crea los conjuntos de entrenamiento, validación y prueba.
```bash
python 02_preprocessing/02_data_prep.py
```

### Paso 3: Entrenamiento y Optimización de Modelos
Entrena los modelos base (Perceptrón y MLP simple) y el modelo optimizado (profundo), generando comparativas finales.
```bash
python 03_models/04_optimized_training.py
```

## Resultados Visuales
Tras la ejecución, consulta la carpeta `reports/figures/` para ver:
*   **03_cm_best_baseline.png**: Matriz de confusión del mejor modelo base.
*   **04_cm_optimized.png**: Matriz de confusión del modelo optimizado.
*   **05_comparativa_modelos.png**: Comparativa de Accuracy y F1-Score.

## Autores
*   **Santiago Gil Gallego** - *Estudiante de curso Aprendizaje Profundo*
*   **Mauricio Morales Osorio** - *Estudiante de curso Aprendizaje Profundo*
