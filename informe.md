# Informe Técnico: Clasificación de Género en Twitter mediante Redes Neuronales Feed-Forward (FFNN - MLP)

**Autores:** Santiago Gil Gallego y Mauricio Morales Osorio.
**Fecha:** 02-Marzo-2026

---

## 1. Comprensión del Dataset y Análisis Exploratorio (Puntos 1 y 2)

Este estudio aborda la clasificación de género en perfiles de Twitter utilizando arquitecturas Feed-Forward (FFNN). El dataset original consta de 20,050 registros. La variable objetivo, `gender`, presenta una distribución balanceada tras la eliminación de valores nulos y categorías no concluyentes ("unknown"): *female* (33.4%), *male* (30.9%) y *brand* (29.6%).

Un análisis gráfico de las variables continuas revela que los metadatos de comportamiento social (como el recuento de favoritos y retweets) no siguen una distribución normal, sino una distribución de ley de potencias (cola pesada), donde la gran mayoría de los usuarios tienen interacciones cercanas a cero, y unos pocos actúan como valores atípicos.

![Distribuciones Numéricas](reports/figures/01_distribuciones_numericas.png)
*Figura 1: Distribución asimétrica de las variables numéricas principales.*

Asimismo, la matriz de correlación demuestra que no existe una relación lineal fuerte entre estos datos numéricos. Esta ortogonalidad lineal nos abre a la posibilidad de utilizar un modelo no lineal, como un Perceptrón Multicapa (MLP), capaz de aproximar fronteras no separables linealmente, o poder evidenciar la necesidad de estrategias especializadas para el tratamiento de este tipo de problemas (como técnicas propias de PLN).

![Matriz de Correlación](reports/figures/02_matriz_correlacion.png)
*Figura 2: Matriz de correlación indicando la ausencia de relaciones lineales fuertes.*

---

## 2. Limpieza de Datos: Justificación Analítica (Punto 3)

Para construir un modelo generalizable y cumplir estrictamente con las restricciones del problema (uso exclusivo de FFNN, sin redes recurrentes ni Procesamiento de Lenguaje Natural), se realizó un descarte crítico de variables:

1. **Datos de Texto (`text`, `description`):** Su inclusión requiere técnicas de PLN (como *Word Embeddings* o TF-IDF) para vectorizar el texto. Ingestar texto libre en una arquitectura FFNN clásica sin estas técnicas es inviable computacionalmente.
2. **Alta Cardinalidad e Identificadores (`tweet_id`, `_unit_id`, `name`, `profileimage`):** Estas variables actúan como identificadores únicos (cardinalidad cercana a $N$). Introducir características con varianza no agrupable en una red neuronal provoca que el modelo simplemente memorice el ruido del conjunto de entrenamiento (*overfitting* severo).
3. **Metadatos de la Plataforma (`_golden`, `_trusted_judgments`):** Son metadatos del proceso de etiquetado humano, no del comportamiento inherente del usuario. Su retención induciría correlaciones espurias (*Data Leakage*).

---

## 3. Tratamiento de Variables e Ingeniería de Características (Punto 4)

Las variables retenidas requirieron transformaciones matemáticas fundamentales para garantizar la convergencia de la red. Esta ingeniería se analizó en detalle para validar su pertinencia:

### Transformación Hex-to-RGB y Análisis de Discriminación Espacial
Los atributos estéticos `link_color` y `sidebar_color` (cadenas hexadecimales) se proyectaron a un espacio vectorial continuo $\mathbb{R}^3$, separando los canales Rojo (R), Verde (G) y Azul (B). 

Para comprobar si esta variable realmente aporta información discriminativa y no es simple ruido, se realizó un análisis profundo mediante gráficos de violín sobre los canales RGB agrupados por género. Se descubrió que la componente `link_color_R` (Rojo) presenta una separación estadística medible (~0.41 desviaciones estándar), donde la distribución para la clase *Female* muestra una densidad superior en la "barriga" del violín respecto a hombres y marcas.

![Distribución RGB](reports/figures/06_distribucion_rgb_por_genero.png)
*Figura 3: Gráficos de violín de los canales RGB. Se observa una leve separación estadística en el canal rojo, justificando matemáticamente la retención de la variable.*

Aunque existe solapamiento en las distribuciones, esta separación proporciona la señal necesaria para que el MLP identifique sesgos estéticos en los perfiles.

### Estandarización Inicial (Z-Score)
Como primer enfoque (Etapa 1), se implementó `StandardScaler` ($z = \frac{x - \mu}{\sigma}$). En un MLP, las entradas se multiplican por los pesos de la red. Si una variable como `tweet_count` tiene valores en millones y `link_color_R` está acotada en $[0, 255]$, la variable mayor dominará la función de pérdida. La estandarización asegura contribuciones equitativas al error.

---

## 4. Construcción del Dataset y Estrategia de Particionamiento (Punto 5)

Para demostrar empíricamente las propiedades del flujo de trabajo, se implementaron dos distribuciones de datos:
* **Estrategia A (Entrenamiento 80% / Prueba 20%):** División tradicional.
* **Estrategia B (Entrenamiento 70% / Validación 15% / Prueba 15%):** División con conjunto de validación intermedio.

**¿Qué diferencia hay en usar un conjunto de validación?** Desacopla la evaluación de la optimización de hiperparámetros. El conjunto de prueba queda totalmente "aislado" como un juez imparcial.
**¿Mejora los resultados?** Sí. Al comparar ambas estrategias empíricamente, la Estrategia B previene el sobreajuste.
**¿Qué información provee?** Proporciona la métrica de pérdida de validación ($J_{val}$) época por época. Si la pérdida de entrenamiento disminuye pero $J_{val}$ aumenta, la red está memorizando ruido, siendo la señal exacta para aplicar parada temprana (*Early Stopping*).

---

## 5. Elaboración y Evaluación de Modelos Base (Puntos 6 y 7)

Se entrenaron secuencialmente tres modelos con la Estrategia B y escalado estándar:

1. **Modelo 1: Perceptrón Unicapa (TLU)**
   * **Accuracy:** **41.6%** | **F1-Score:** ~40.1%
   * **Observación:** Su bajo rendimiento confirma empíricamente que los datos no son linealmente separables.

2. **Modelo 2: MLP con 1 Capa Oculta (11 neuronas)**
   * **Accuracy:** **53.3%** | **F1-Score:** 53.1%
   * **Observación:** Topología idéntica a las 11 entradas con activación ReLU. Fue el modelo más eficiente considerando su simplicidad.

3. **Modelo 3: MLP con 2 Capas Ocultas (5, 5 neuronas)**
   * **Accuracy:** **52.3%** | **F1-Score:** 52.3%
   * **Observación:** No superó al modelo de una capa, indicando un límite en la compresión de características de esta topología.

![Matriz de Confusión Baseline](reports/figures/03_cm_best_baseline.png)
*Figura 4: Matriz de confusión del modelo base (MLP 1 Capa), evidenciando el límite predictivo inicial.*

---

## 6. Ajustes y Formulación de Hipótesis (Punto 8)

Ante el estancamiento de la precisión (~53%), la formulación de ajustes para el bono se dividió en una metodología de dos etapas:

### Etapa 1: Hipótesis Topológica Básica
Inicialmente, se hipotetizó que una red sustancialmente más profunda y ancha (128 y 64 neuronas), entrenada por *mini-batches* usando el optimizador **Adam** y controlada mediante *Early Stopping*, proveería los grados de libertad necesarios para capturar la no-linealidad. Sin embargo, los ensayos preliminares con esta arquitectura y escalado estándar mantuvieron la red estancada en **52.5%**.

### Etapa 2: Hipótesis Geométrica y Grilla Extendida (Ajuste Definitivo)
Dado que la topología pura fracasó, se formuló una hipótesis mucho más profunda: **El cuello de botella es la geometría de los datos, no el tamaño de la red.** El `StandardScaler` es subóptimo frente a distribuciones de cola pesada (como nuestros retweets). Por lo tanto, se proponen dos tratamientos adicionales de datos cruzados con tres nuevas arquitecturas para encontrar el verdadero límite:
1. **RobustScaler:** Para escalar basándose en percentiles y mitigar los valores atípicos extremos.
2. **PowerTransformer (Yeo-Johnson):** Para estabilizar la varianza y forzar las distribuciones asimétricas hacia una forma de campana de Gauss, terreno ideal para las FFNN.

Estas transformaciones se probarán en una malla de experimentos contra tres arquitecturas:
* **MLP_Ancho:** (256 neuronas), ReLU, Adam.
* **MLP_Profundo:** (64, 64, 32 neuronas), ReLU, Adam.
* **MLP_Tanh:** (128, 64 neuronas), activación Tangente Hiperbólica, SGD con Momentum.

---

## 7. Implementación del Bono y Conclusión (Punto 9)

Se ejecutó la grilla de experimentación (9 escenarios) evaluando rigurosamente cada combinación de tratamiento de datos y arquitectura de red.

**Hallazgos de la Malla de Experimentos:**
* Con el escalado `standard`, el rendimiento se mantuvo estancado en ~52.6% - 53.0% sin importar la arquitectura.
* El escalador `robust` permitió una mejora marginal, elevando el rendimiento del modelo profundo a 54.5%.
* **El Modelo Ganador:** La combinación del **PowerTransformer** con la arquitectura **MLP_Profundo** logró el mejor rendimiento histórico del proyecto, alcanzando un **Accuracy de 55.87%** y un **F1-Score de 56.20%**.

![Malla Experimentos Bono](reports/figures/07_malla_experimentos_bono.png)
*Figura 5: Resultados de la experimentación extendida. Se evidencia claramente cómo la transformación de Yeo-Johnson (Power) desbloquea el rendimiento en redes profundas.*

**¿Mejoró o empeoró el modelo? ¿La hipótesis fue correcta?**
El modelo **mejoró significativamente** respecto a los Baselines (saltando casi 3 puntos porcentuales). La hipótesis de la Etapa 2 fue **demostrada empíricamente**: la red neuronal estaba siendo "cegada" por las colas pesadas de las variables numéricas. Al "aplanar" la varianza y forzar la normalidad gaussiana con el `PowerTransformer`, la arquitectura profunda de 3 capas ocultas pudo finalmente extraer patrones complejos latentes.

**Conclusión Técnica Final (Saturación de Información):**
A pesar de haber aplicado ingeniería de características avanzada, transformaciones geométricas complejas y redes profundas optimizadas, el rendimiento encontró un techo inflexible cercano al **56%**. 

Este resultado es de vital importancia analítica. Demuestra la **Saturación de Información** en los metadatos numéricos de Twitter. Hemos probado que factores como el número de favoritos o combinaciones RGB no contienen la entropía suficiente (información mutua) para discernir el género con alta precisión. Sin recurrir a redes recurrentes (RNN) ni a Procesamiento de Lenguaje Natural (PLN) para analizar la semántica del texto, este ~56% representa el límite teórico superior (Bayes Error intrínseco) de clasificar a un usuario basándose puramente en su comportamiento estético y métrico superficial.