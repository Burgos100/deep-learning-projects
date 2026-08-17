import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ==============================================================================
# 1. CARGA DEL CONJUNTO DE DATOS (DATASET)
# ==============================================================================
# Utilizamos fetch_openml para descargar el dataset "Pima Indians Diabetes".
# Este dataset contiene información de pacientes (como nivel de glucosa, presión
# arterial, índice de masa corporal, edad, etc.) y una etiqueta que indica si 
# la persona desarrolló diabetes o no.
print("Descargando el dataset de Diabetes desde OpenML...")
diabetes = fetch_openml(name='diabetes', version=1, as_frame=True, parser='auto')

# 'diabetes.data' contiene las variables independientes (características o 'features').
X = diabetes.data
# 'diabetes.target' contiene la variable dependiente (lo que queremos predecir).
# Viene con valores de texto: 'tested_positive' o 'tested_negative'.
Y_raw = diabetes.target

# Las redes neuronales y los algoritmos matemáticos no entienden de palabras, 
# solo de números. Por eso, mapeamos los valores a formato binario:
# 1 = Positivo (Tiene diabetes)
# 0 = Negativo (No tiene diabetes)
Y = Y_raw.map({'tested_positive': 1, 'tested_negative': 0}).values

# ==============================================================================
# 2. DIVISIÓN DE DATOS (ENTRENAMIENTO Y PRUEBAS)
# ==============================================================================
# Para saber si nuestro modelo realmente aprende (y no solo memoriza), dividimos 
# los datos en dos grupos:
# - Datos de Entrenamiento (X_train, y_train): El 75% de los datos que el modelo 
#   usará para aprender.
# - Datos de Prueba (X_test, y_test): El 25% de los datos que el modelo NUNCA ha 
#   visto, que usaremos al final para ponerlo a prueba (testearlo).
# El parámetro 'stratify=Y' asegura que la proporción de positivos y negativos 
# sea igual en ambos grupos.
X_train, X_test, y_train, y_test = train_test_split(X, Y, stratify=Y, random_state=42)

print(f"\nPacientes para entrenar el modelo: {len(X_train)}")
print(f"Pacientes para probar el modelo: {len(X_test)}")

# ==============================================================================
# 3. BINARIZACIÓN DE LAS CARACTERÍSTICAS
# ==============================================================================
# IMPORTANTE: La Neurona de McCulloch-Pitts (MPNeuron) es un modelo muy antiguo 
# y simple (1943). SOLO funciona si TODAS sus entradas son ceros (0) o unos (1).
# Como nuestros datos tienen valores continuos (ej. glucosa en 120, edad en 45), 
# necesitamos convertirlos.

X_train_bin = X_train.copy()
X_test_bin = X_test.copy()

# Recorremos cada columna (ej: glucosa, presión)
for col in X_train.columns:
    # Calculamos la media (promedio) de esa columna usando SOLO los datos de entrenamiento
    media_col = X_train[col].mean()
    
    # Si el valor del paciente es MAYOR al promedio, le asignamos un 1.
    # Si es MENOR o IGUAL al promedio, le asignamos un 0.
    # .astype(int) convierte el resultado True/False en 1/0.
    X_train_bin[col] = (X_train[col] > media_col).astype(int)
    X_test_bin[col] = (X_test[col] > media_col).astype(int)

# Convertimos las tablas (DataFrames) a arreglos matemáticos de NumPy 
# para que el cálculo en la neurona sea más rápido.
X_train_bin = X_train_bin.values
X_test_bin = X_test_bin.values

# ==============================================================================
# 4. DEFINICIÓN DE LA NEURONA DE McCULLOCH-PITTS
# ==============================================================================
class MPNeuron:
    def __init__(self):
        # El "threshold" (umbral) es el número mágico que la neurona debe descubrir.
        # Es la cantidad mínima de características positivas (los "unos") que 
        # se necesitan sumar para decir "¡Alerta! Este paciente tiene diabetes".
        self.threshold = None

    def model(self, x):
        # Esta es la lógica central de la neurona.
        # sum(x) suma cuántos "unos" tiene el paciente actual.
        # Si la suma es mayor o igual al umbral, la neurona se "dispara" 
        # y devuelve True (1). Si no, devuelve False (0).
        return (sum(x) >= self.threshold)

    def predict(self, X):
        # Esta función recibe a muchos pacientes y hace predicciones para cada uno.
        Y_pred = []
        for x in X: # Por cada paciente 'x' en la lista 'X'
            result = self.model(x) # Predecir
            Y_pred.append(result)  # Guardar la predicción en la lista
        return np.array(Y_pred)    # Devolver todas las predicciones juntas

    def fit(self, X, Y):
        # "fit" significa "entrenar" o "ajustar". Aquí la neurona aprende.
        accuracy = {}
        
        # El umbral puede ser cualquier número desde 0 hasta el total de características.
        # Si tenemos 8 características de salud, prueba umbrales del 0 al 8.
        for th in range(X.shape[1] + 1):
            self.threshold = th # Prueba un umbral
            Y_pred = self.predict(X) # Hace las predicciones de prueba
            
            # Compara sus predicciones (Y_pred) con las respuestas reales (Y)
            # y guarda la nota (accuracy) que obtuvo con ese umbral.
            accuracy[th] = accuracy_score(Y, Y_pred)
            
        # Busca en su diccionario de notas y se queda definitivamente con el 
        # umbral que le dio la puntuación más alta.
        self.threshold = max(accuracy, key=accuracy.get)
        print(f"\n¡Entrenamiento completado!")
        print(f"El umbral (threshold) óptimo aprendido por la neurona es: {self.threshold}")
        print(f"Es decir, si un paciente supera el promedio en al menos {self.threshold} indicadores, la neurona predecirá diabetes.")
        print(f"Precisión durante el entrenamiento: {accuracy[self.threshold]:.4f}")

# ==============================================================================
# 5. ENTRENAMIENTO Y EVALUACIÓN FINAL
# ==============================================================================
# Creamos (instanciamos) una neurona
mp_neuron = MPNeuron()

# La entrenamos usando los datos que separamos para entrenar
print("\nIniciando entrenamiento de la Neurona MP...")
mp_neuron.fit(X_train_bin, y_train)

# La ponemos a prueba usando los datos de prueba (X_test_bin)
y_pred_test = mp_neuron.predict(X_test_bin)

# Calculamos qué porcentaje de veces acertó
accuracy_test = accuracy_score(y_test, y_pred_test)
print(f"\nPrecisión en el conjunto de pruebas (Datos nunca vistos): {accuracy_test:.4f}")

# ==============================================================================
# 6. MATRIZ DE CONFUSIÓN
# ==============================================================================
# La precisión global no cuenta toda la historia. La Matriz de Confusión nos 
# desglosa EXACTAMENTE en qué se equivocó el modelo y en qué acertó.
cm = confusion_matrix(y_test, y_pred_test)

print("\n--- MATRIZ DE CONFUSIÓN ---")
print(f"Verdaderos Negativos (VN): {cm[0][0]} -> No tenían diabetes y el modelo acertó.")
print(f"Falsos Positivos   (FP): {cm[0][1]} -> No tenían diabetes pero el modelo se equivocó y dijo que SÍ.")
print(f"Falsos Negativos   (FN): {cm[1][0]} -> SÍ tenían diabetes pero el modelo se equivocó y dijo que NO.")
print(f"Verdaderos Positivos (VP): {cm[1][1]} -> SÍ tenían diabetes y el modelo acertó.")
print("---------------------------")
