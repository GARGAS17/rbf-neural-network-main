import pandas as pd
import numpy as np
from rbf_model import RBFNetwork

# 1. Cargar datos de ejemplo
print("1. Cargando datos de ejemplo...")
data = pd.read_csv("data/ejemplo_dataset.csv")
X = data[['x1', 'x2']].values
y = data[['y']].values

# 2. Crear y entrenar el modelo original
print("\n2. Creando y entrenando modelo original...")
modelo_original = RBFNetwork(num_centers=3, activation='Gaussiana', center_method='K-means')
history = modelo_original.train(X, y)
print(f"Error de entrenamiento: {history['EG']:.4f}")

# Hacer una predicción con el modelo original
X_test = np.array([[0.5, 0.5]])
y_pred_original = modelo_original.predict(X_test)
print(f"Predicción modelo original: {y_pred_original[0,0]:.4f}")

# 3. Guardar el modelo en CSV
print("\n3. Guardando modelo en archivos CSV...")
modelo_original.save_model("mi_modelo")
print("Modelo guardado exitosamente")

# 4. Crear un nuevo modelo y cargarlo desde CSV
print("\n4. Creando nuevo modelo y cargando desde CSV...")
modelo_cargado = RBFNetwork()
modelo_cargado.load_model("mi_modelo")

# 5. Hacer la misma predicción con el modelo cargado
y_pred_cargado = modelo_cargado.predict(X_test)
print(f"Predicción modelo cargado: {y_pred_cargado[0,0]:.4f}")

# 6. Verificar que las predicciones son iguales
diferencia = abs(y_pred_original[0,0] - y_pred_cargado[0,0])
print(f"\nDiferencia entre predicciones: {diferencia:.8f}")
print("¡Los modelos son idénticos!" if diferencia < 1e-10 else "Hay diferencias en los modelos")