"""
Funciones auxiliares para la aplicación RBF
Incluye normalización, guardado, carga, visualización y reportes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import re

from sklearn.preprocessing import MinMaxScaler, StandardScaler

def normalize_data(data, method="None"):
    """
    Normaliza un conjunto de datos (solo columnas numéricas).
    Devuelve los datos normalizados y el scaler utilizado.
    """
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    import numpy as np

    # Convertir a DataFrame si es numpy array
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    # Seleccionar solo columnas numéricas
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        print("⚠️ No hay columnas numéricas para normalizar.")
        return data, None

    # Aplicar normalización solo sobre columnas numéricas
    if method == "MinMax":
        scaler = MinMaxScaler()
    elif method == "Estandarizar":
        scaler = StandardScaler()
    else:
        return data, None  # No se aplica normalización

    # Ajustar y transformar solo columnas numéricas
    data_scaled = data.copy()
    data_scaled[numeric_cols] = scaler.fit_transform(data[numeric_cols])

    return data_scaled, scaler

def denormalize_data(data, scaler):
    """
    Desnormaliza los datos usando el scaler proporcionado
    
    Parámetros:
    -----------
    data : array-like
        Datos normalizados
    scaler : objeto
        Objeto scaler usado en la normalización
    
    Retorna:
    --------
    denormalized_data : array-like
        Datos desnormalizados
    """
    if scaler is None:
        return data
    
    return scaler.inverse_transform(data)


def save_model(model, filename):
    """
    Guarda el modelo en un archivo pickle
    
    Parámetros:
    -----------
    model : RBFNetwork
        Modelo a guardar
    filename : str
        Ruta del archivo
    """
    try:
        # Verificar que el modelo tiene los atributos necesarios
        required_attrs = ['num_centers', 'activation', 'center_method', 'error_optimo', 
                         'centers', 'weights', 'trained']
        for attr in required_attrs:
            if not hasattr(model, attr):
                raise ValueError(f"El modelo no tiene el atributo requerido: {attr}")
        
        # Crear el directorio si no existe
        import os
        dirname = os.path.dirname(filename)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
        # Crear una copia de seguridad temporal
        temp_filename = filename + '.temp'
        
        # Guardar primero en archivo temporal
        with open(temp_filename, 'wb') as f:
            pickle.dump(model, f, protocol=4)  # Usar protocolo 4 para mejor compatibilidad
        
        # Verificar que el archivo temporal se guardó correctamente
        if not os.path.exists(temp_filename) or os.path.getsize(temp_filename) == 0:
            raise ValueError("Error al guardar el archivo temporal")
        
        # Si todo está bien, mover el archivo temporal al nombre final
        if os.path.exists(filename):
            os.remove(filename)  # Eliminar archivo existente si existe
        os.rename(temp_filename, filename)
        
        print(f"✅ Modelo guardado exitosamente en {filename}")
        return True
    
    except Exception as e:
        print(f"❌ Error al guardar modelo: {str(e)}")
        # Limpiar archivos temporales si hubo error
        import os
        temp_filename = filename + '.temp'
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        return False


def load_model(filename):
    """
    Carga un modelo desde un archivo pickle y verifica su consistencia
    
    Parámetros:
    -----------
    filename : str
        Ruta del archivo
    
    Retorna:
    --------
    model : RBFNetwork
        Modelo cargado
    """
    try:
        # Verificar que el archivo existe y no está vacío
        import os
        if not os.path.exists(filename):
            raise FileNotFoundError(f"❌ El archivo {filename} no existe")
        if os.path.getsize(filename) == 0:
            raise ValueError(f"❌ El archivo {filename} está vacío")
        
        print(f"📂 Cargando modelo desde {filename}...")
        
        # Cargar el modelo
        with open(filename, 'rb') as f:
            model = pickle.load(f)
        
        # Verificar que el modelo tiene los atributos necesarios
        required_attrs = ['num_centers', 'activation', 'center_method', 'error_optimo', 
                         'centers', 'weights', 'trained']
        for attr in required_attrs:
            if not hasattr(model, attr):
                raise ValueError(f"❌ El modelo no tiene el atributo requerido: {attr}")
        
        # Verificar que el modelo está entrenado
        if not model.trained:
            raise ValueError("❌ El modelo no está entrenado")
        
        # Verificar la consistencia de los pesos y centros
        if model.centers is None or model.weights is None:
            raise ValueError("❌ El modelo no tiene pesos o centros definidos")
        
        # Verificar las dimensiones
        n_features = model.centers.shape[1]
        n_outputs = model.weights.shape[1] if len(model.weights.shape) > 1 else 1
        
        print("✅ Verificación del modelo:")
        print(f"   • Número de características: {n_features}")
        print(f"   • Número de salidas: {n_outputs}")
        print(f"   • Número de centros: {model.num_centers}")
        print(f"   • Función de activación: {model.activation}")
        print(f"   • Método de centros: {model.center_method}")
        
        return model
    
    except Exception as e:
        print(f"❌ Error al cargar modelo: {str(e)}")
        return None


def plot_error_vs_epoch(history, error_optimo):
    """
    Genera gráfico de error vs época
    
    Parámetros:
    -----------
    history : list
        Lista de diccionarios con métricas por época
    error_optimo : float
        Error de aproximación óptimo
    
    Retorna:
    --------
    fig : matplotlib.figure.Figure
        Figura del gráfico
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = list(range(1, len(history) + 1))
    eg_values = [h['EG'] for h in history]
    
    ax.plot(epochs, eg_values, 'o-', linewidth=2, markersize=8, label='Error General (EG)')
    ax.axhline(y=error_optimo, color='r', linestyle='--', linewidth=2, 
               label=f'Error Óptimo ({error_optimo})')
    
    ax.set_xlabel('Época', fontsize=12)
    ax.set_ylabel('Error', fontsize=12)
    ax.set_title('Evolución del Error General vs Época', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_yd_vs_yr(y_true, y_pred, dataset_name=''):
    """
    Genera gráfico de salidas deseadas vs predichas
    
    Parámetros:
    -----------
    y_true : array-like
        Salidas deseadas
    y_pred : array-like
        Salidas predichas
    dataset_name : str
        Nombre del conjunto de datos
    
    Retorna:
    --------
    fig : matplotlib.figure.Figure
        Figura del gráfico
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfico 1: Líneas
    patterns = np.arange(len(y_true))
    ax1.plot(patterns, y_true, 'o-', label='Salida Deseada (Yd)', linewidth=2, markersize=6)
    ax1.plot(patterns, y_pred, 's-', label='Salida Predicha (Yr)', linewidth=2, markersize=6)
    ax1.set_xlabel('Patrón', fontsize=12)
    ax1.set_ylabel('Salida', fontsize=12)
    ax1.set_title(f'Yd vs Yr - {dataset_name}', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Dispersión
    ax2.scatter(y_true, y_pred, alpha=0.6, s=100)
    
    # Línea diagonal perfecta
    # Convertir a arrays numpy si son series de pandas
    y_true_np = y_true.to_numpy() if hasattr(y_true, 'to_numpy') else np.array(y_true)
    y_pred_np = y_pred.to_numpy() if hasattr(y_pred, 'to_numpy') else np.array(y_pred)
    
    min_val = min(np.min(y_true_np), np.min(y_pred_np))
    max_val = max(np.max(y_true_np), np.max(y_pred_np))
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Predicción Perfecta')
    
    ax2.set_xlabel('Salida Deseada (Yd)', fontsize=12)
    ax2.set_ylabel('Salida Predicha (Yr)', fontsize=12)
    ax2.set_title(f'Dispersión - {dataset_name}', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_interpolation_matrix(phi_matrix):
    """
    Genera heatmap de la matriz de interpolación
    
    Parámetros:
    -----------
    phi_matrix : array-like
        Matriz de interpolación
    
    Retorna:
    --------
    fig : matplotlib.figure.Figure
        Figura del gráfico
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    sns.heatmap(phi_matrix, annot=False, cmap='coolwarm', center=0, 
                cbar_kws={'label': 'Valor de Activación'}, ax=ax)
    
    ax.set_xlabel('Columnas (Umbral + Activaciones)', fontsize=12)
    ax.set_ylabel('Patrones', fontsize=12)
    ax.set_title('Mapa de Calor - Matriz de Interpolación (Φ)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def generate_report(model, history, error_optimo, eg_train, eg_test=None):
    """
    Genera análisis textual automático del modelo
    
    Parámetros:
    -----------
    model : RBFNetwork
        Modelo entrenado
    history : list
        Historial de entrenamiento
    error_optimo : float
        Error óptimo configurado
    eg_train : float
        Error general en entrenamiento
    eg_test : float, opcional
        Error general en prueba
    
    Retorna:
    --------
    report : str
        Texto del análisis
    """
    num_epochs = len(history)
    converged = eg_train <= error_optimo
    
    report = f"""
    **Análisis del Modelo RBF:**
    
    La red neuronal RBF {'convergió' if converged else 'no convergió'} después de {num_epochs} época(s) de entrenamiento.
    
    El error general final en el conjunto de entrenamiento fue de {eg_train:.4f}, 
    {'por debajo' if converged else 'por encima'} del error óptimo establecido ({error_optimo}).
    """
    
    if eg_test is not None:
        report += f"""
    En el conjunto de prueba, el error general fue de {eg_test:.4f}.
    """
    
    if converged:
        report += """
    
    **Recomendaciones:**
    - ✅ El modelo ha alcanzado el criterio de convergencia
    - Se recomienda mantener los centros radiales actuales para futuras simulaciones
    - El modelo está listo para realizar predicciones en datos nuevos
    """
    else:
        report += f"""
    
    **Recomendaciones:**
    - ⚠️ El modelo no ha convergido completamente
    - Se recomienda aumentar el número de centros radiales (actualmente: {model.num_centers})
    - Considere probar con {model.num_centers + 2} o más centros radiales
    - Verifique la calidad y normalización de los datos de entrada
    """
    
    return report.strip()


def detect_inputs_outputs(df):
    """
    Detecta automáticamente las columnas de entrada y salida
    
    Reglas:
    - Columnas numéricas son candidatas
    - La última columna numérica o columnas categóricas son salidas
    - El resto son entradas
    
    Parámetros:
    -----------
    df : pandas.DataFrame
        DataFrame con los datos
    
    Retorna:
    --------
    input_cols : list
        Lista de columnas de entrada
    output_cols : list
        Lista de columnas de salida
    """
    # Identificar columnas numéricas y categóricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Si hay columnas categóricas, son salidas
    if categorical_cols:
        output_cols = categorical_cols
        input_cols = numeric_cols
    else:
        # Si solo hay numéricas, la última es salida
        if len(numeric_cols) > 1:
            output_cols = [numeric_cols[-1]]
            input_cols = numeric_cols[:-1]
        else:
            # Si solo hay una columna, no se puede determinar
            output_cols = []
            input_cols = numeric_cols
    
    return input_cols, output_cols


def load_from_google_drive(url):
    """
    Carga un archivo CSV desde Google Drive
    
    Parámetros:
    -----------
    url : str
        URL de Google Drive
    
    Retorna:
    --------
    df : pandas.DataFrame
        DataFrame con los datos
    """
    try:
        # Extraer el ID del archivo de la URL
        file_id = None
        
        # Formato: https://drive.google.com/file/d/FILE_ID/view
        match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', url)
        if match:
            file_id = match.group(1)
        
        # Formato: https://drive.google.com/open?id=FILE_ID
        if not file_id:
            match = re.search(r'[?&]id=([a-zA-Z0-9_-]+)', url)
            if match:
                file_id = match.group(1)
        
        if not file_id:
            print("No se pudo extraer el ID del archivo de la URL")
            return None
        
        # Construir URL de descarga directa
        download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        
        # Cargar el CSV
        df = pd.read_csv(download_url)
        return df
    
    except Exception as e:
        print(f"Error al cargar desde Google Drive: {str(e)}")
        return None
