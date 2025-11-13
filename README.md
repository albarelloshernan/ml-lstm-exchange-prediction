# 📈 Predicción de Tipo de Cambio USD/ARS con LSTM

Un proyecto de Machine Learning basado en series de tiempo para predecir el valor del **Tipo de Cambio (dólar mayorista)** en Argentina, utilizando una red neuronal **LSTM (Long Short-Term Memory)** de Keras/TensorFlow.

## 🎯 Objetivo

El objetivo principal es entrenar un modelo robusto de series de tiempo para predecir el precio del dólar (tipo de cambio A3500) a un paso futuro (predicción del día siguiente) basándose en la historia reciente de los datos.

-----

## 🏗️ Arquitectura del Proyecto

El proyecto sigue un flujo estándar de *Machine Learning* para series de tiempo, desde la adquisición de datos hasta la predicción y evaluación.

### Diagrama de Flujo del Modelo

A continuación se muestra el esquema del proceso de entrenamiento y predicción:

```mermaid
graph TD
    A[Datos Históricos - CSV] --> B(Limpieza y Preprocesamiento);
    B --> C{Normalización MinMaxScaler};
    C --> D[Ventaneo Secuencias de 30 días];
    D --> E(División Train/Validation 95/5);
    E --> F[Modelo LSTM 64 capas + Dropout + Dense];
    F --> G(Entrenamiento con Early Stopping);
    G --> H{Evaluación y Predicción};
    H --> I(Inversión de Normalización);
    I --> J[Resultados y Visualización];
```

### 🧠 Modelo LSTM

El modelo se define con una arquitectura simple y optimizada para la tarea univariante:

  * **Capa de Entrada:** `Input(shape=(30, 1))` - Recibe la ventana de 30 días.
  * **Capa LSTM:** `LSTM(64, return_sequences=False)` - La capa central para capturar dependencias a largo plazo.
  * **Capa de Regularización:** `Dropout(0.1)` - Para prevenir el sobreajuste (*overfitting*).
  * **Capas Densas:** `Dense(32, 'relu')` y `Dense(1)` - Para mapear la salida de la LSTM a la predicción final.
  * **Compilación:** Optimizador **Adam** con *learning rate* de 0.001 y función de pérdida **MSE** (Error Cuadrático Medio).

-----

## 🛠️ Tecnologías y Librerías

| Componente | Librería / Herramienta | Uso Principal |
| :--- | :--- | :--- |
| **Data Science** | `pandas`, `numpy`, `math` | Manejo de datos, operaciones numéricas. |
| **Descarga de Datos** | `requests` | Acceso a la API para obtener el CSV. |
| **Modelado ML** | `tensorflow`, `keras` | Construcción y entrenamiento de la red LSTM. |
| **Preprocesamiento** | `sklearn.preprocessing.MinMaxScaler` | Normalización de la serie de tiempo. |
| **Visualización** | `matplotlib.pyplot` | Graficar la serie, curvas de aprendizaje y resultados. |

-----

## ⚙️ Configuración y Ejecución

### 1\. Requisitos

Asegúrate de tener Python 3.x instalado, luego instala las dependencias necesarias:

```bash
pip install pandas numpy requests tensorflow matplotlib scikit-learn
```

### 2\. Estructura de Archivos

El proyecto espera la siguiente estructura (que será creada automáticamente):

```
.
├── Predicción Tipo de Cambio con Fechas.ipynb
└── input_files/
    └── datos-tipo-cambio-usd-futuro-dolar-frecuencia-diaria.csv
```

### 3\. Ejecución

Simplemente ejecuta el *notebook* **`Predicción Tipo de Cambio con Fechas.ipynb`** en un entorno como Google Colab, Jupyter Notebook, o VS Code.

El *notebook* realizará automáticamente los siguientes pasos:

1.  **Descarga de Datos:** Obtiene el historial del tipo de cambio desde la API de Datos.gob.ar.
2.  **Preparación de Datos:** Realiza el manejo de valores nulos (usando `ffill` y `bfill`), normalización y ventaneo (secuencias de 30 días).
3.  **Entrenamiento:** Entrena el modelo LSTM con 95% de los datos históricos.
4.  **Predicción y Evaluación:** Predice el 5% restante del conjunto de datos e imprime las métricas de error (**MAE** y **RMSE**) en la escala de pesos argentinos (ARS).

-----

## 📊 Resultados

El *notebook* genera un gráfico que compara el valor real con las predicciones del modelo en el conjunto de validación, junto con una tabla de las últimas 10 predicciones y las métricas de error.

### Métricas de Validación

Las métricas son calculadas después de invertir la normalización, presentando el error en la unidad de moneda original (ARS):

| Métrica | Valor (Ejemplo) |
| :--- | :--- |
| **MAE** (Error Medio Absoluto) | 0.XX ARS |
| **RMSE** (Raíz del Error Cuadrático Medio) | 0.XX ARS |

> **Nota:** Los valores exactos de MAE y RMSE variarán según el *epoch* en que se detenga el entrenamiento.

### Ejemplo de Salida (Últimas 10 Predicciones)

```
--- Últimas 10 predicciones del conjunto de validación ---
                Valor Real  Valor Predicho  Diferencia
Fecha
202X-XX-XX        XXXX.XX         XXXX.XX      XX.XX
...
202X-XX-XX        XXXX.XX         XXXX.XX      XX.XX
```

# Copyright (c) 2025 Hernán Albarellos.