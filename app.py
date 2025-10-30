"""
Aplicación Web de Red Neuronal de Función de Base Radial (RBF)
Interfaz interactiva tipo dashboard con Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
from datetime import datetime
import time
import os
from pathlib import Path

# Importar módulos propios
from rbf_model import RBFNetwork
from utils import (
    normalize_data,
    denormalize_data,
    save_model,
    load_model,
    plot_error_vs_epoch,
    plot_yd_vs_yr,
    plot_interpolation_matrix,
    generate_report,
    detect_inputs_outputs,
    load_from_google_drive
)

# Configuración de la página
st.set_page_config(
    page_title="Red Neuronal RBF",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Crear directorios necesarios
Path("data").mkdir(exist_ok=True)
Path("resultados").mkdir(exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)
Path("assets").mkdir(exist_ok=True)

# Inicializar estado de sesión
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'training' not in st.session_state:
    st.session_state.training = False
if 'paused' not in st.session_state:
    st.session_state.paused = False
if 'rbf_model' not in st.session_state:
    st.session_state.rbf_model = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'scaler_X' not in st.session_state:
    st.session_state.scaler_X = None
if 'scaler_y' not in st.session_state:
    st.session_state.scaler_y = None
if 'input_cols' not in st.session_state:
    st.session_state.input_cols = []
if 'output_cols' not in st.session_state:
    st.session_state.output_cols = []

# Título principal
st.title("🧠 Red Neuronal de Función de Base Radial (RBF)")
st.markdown("---")

# ==================== BARRA LATERAL ====================
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # Sección de carga de datos
    st.subheader("📁 Carga de Datos")
    
    data_source = st.radio(
        "Fuente de datos:",
        ["Archivo Local", "Google Drive", "Dataset de Ejemplo"]
    )
    
    if data_source == "Archivo Local":
        uploaded_file = st.file_uploader(
            "Seleccionar archivo CSV",
            type=['csv'],
            help="Cargar un archivo CSV con datos de entrenamiento"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.df = df
                st.success(f"✅ Archivo cargado: {uploaded_file.name}")
                st.info(f"📊 Filas: {len(df)} | Columnas: {len(df.columns)}")
            except Exception as e:
                st.error(f"❌ Error al cargar archivo: {str(e)}")
    
    elif data_source == "Google Drive":
        gdrive_url = st.text_input(
            "URL de Google Drive:",
            placeholder="https://drive.google.com/file/d/..."
        )
        
        if st.button("📥 Cargar desde Google Drive"):
            if gdrive_url:
                with st.spinner("Descargando desde Google Drive..."):
                    df = load_from_google_drive(gdrive_url)
                    if df is not None:
                        st.session_state.df = df
                        st.success("✅ Datos cargados desde Google Drive")
                        st.info(f"📊 Filas: {len(df)} | Columnas: {len(df.columns)}")
                    else:
                        st.error("❌ Error al cargar desde Google Drive")
            else:
                st.warning("⚠️ Por favor ingrese una URL válida")
    
    else:  # Dataset de Ejemplo
        example_datasets = {
            "Ejemplo Simple (4 patrones)": "data/ejemplo_dataset.csv",
            "IoT Agricultura": "data/dataset_iot_agricultura.csv",
            "Ganadero": "data/dataset_ganadero.csv"
        }
        
        selected_example = st.selectbox(
            "Seleccionar dataset:",
            list(example_datasets.keys())
        )
        
        if st.button("📂 Cargar Dataset de Ejemplo"):
            try:
                df = pd.read_csv(example_datasets[selected_example])
                st.session_state.df = df
                st.success(f"✅ Dataset cargado: {selected_example}")
                st.info(f"📊 Filas: {len(df)} | Columnas: {len(df.columns)}")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    st.markdown("---")
    
    # Detección automática de entradas/salidas
    if st.session_state.df is not None:
        st.subheader("🎯 Detección Automática")
        
        if st.button("🔍 Detectar Entradas/Salidas"):
            input_cols, output_cols = detect_inputs_outputs(st.session_state.df)
            st.session_state.input_cols = input_cols
            st.session_state.output_cols = output_cols
            st.success("✅ Detección completada")
        
        if st.session_state.input_cols:
            st.info(f"**Entradas ({len(st.session_state.input_cols)}):**")
            for col in st.session_state.input_cols:
                st.text(f"  • {col}")
            
            st.info(f"**Salidas ({len(st.session_state.output_cols)}):**")
            for col in st.session_state.output_cols:
                st.text(f"  • {col}")
    
    st.markdown("---")
    
    # Configuración de la red
    st.subheader("🔧 Configuración de Red RBF")
    
    num_inputs = len(st.session_state.input_cols) if st.session_state.input_cols else 2
    min_centers = max(num_inputs, 2)
    
    num_centers = st.number_input(
        "Número de centros radiales:",
        min_value=min_centers,
        max_value=50,
        value=min_centers,
        help=f"Mínimo requerido: {min_centers} (número de entradas)"
    )
    
    activation_function = st.selectbox(
        "Función de activación:",
        ["d² * ln(d)", "Gaussiana"],
        help="Función de base radial a utilizar"
    )
    
    error_optimo = st.number_input(
        "Error de aproximación óptimo:",
        min_value=0.001,
        max_value=1.0,
        value=0.1,
        step=0.01,
        format="%.3f"
    )
    
    center_method = st.selectbox(
        "Método de selección de centros:",
        ["Aleatorio", "K-means"],
        help="Método para inicializar los centros radiales"
    )
    
    train_split = st.slider(
        "División Entrenamiento/Prueba (%):",
        min_value=50,
        max_value=90,
        value=70,
        step=5
    )
    
    normalization = st.selectbox(
        "Normalización de datos:",
        ["MinMax", "Estandarizar", "Ninguna"]
    )
    
    st.markdown("---")
    
    # Parámetros de ejecución
    st.subheader("⚡ Parámetros de Ejecución")
    
    execution_mode = st.radio(
        "Modo de ejecución:",
        ["Rápido", "Lento", "Paso a paso"]
    )
    
    if execution_mode in ["Lento", "Paso a paso"]:
        delay_ms = st.slider(
            "Delay entre épocas (ms):",
            min_value=100,
            max_value=2000,
            value=500,
            step=100
        )
    else:
        delay_ms = 0
    
    st.markdown("---")
    
    # Botones de control
    st.subheader("🎮 Control de Entrenamiento")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("▶️ Entrenar", use_container_width=True, disabled=st.session_state.training):
            if st.session_state.df is not None and st.session_state.input_cols:
                st.session_state.training = True
                st.session_state.paused = False
                st.rerun()
            else:
                st.error("⚠️ Primero cargue datos y detecte entradas/salidas")
    
    with col2:
        if st.button("⏸️ Pausar", use_container_width=True, disabled=not st.session_state.training):
            st.session_state.paused = not st.session_state.paused
            st.rerun()
    
    col3, col4 = st.columns(2)
    
    with col3:
        if st.button("⏹️ Graficas", use_container_width=True, disabled=not st.session_state.training):
            st.session_state.training = False
            st.session_state.paused = False
            st.rerun()
    
    with col4:
        if st.button("🔄 Reiniciar", use_container_width=True):
            st.session_state.trained = False
            st.session_state.training = False
            st.session_state.rbf_model = None
            st.session_state.training_history = []
            st.rerun()
    
    st.markdown("---")
    
    # Gestión de modelos
    st.subheader("💾 Gestión de Modelos")
    
    # Pestañas para diferentes formatos de guardado/carga
    save_tab1, save_tab2 = st.tabs(["CSV (Nuevo)", "PKL (Antiguo)"])
    
    with save_tab1:
        st.write("### 📊 Formato CSV")
        # Guardar en CSV
        if st.button("💾 Guardar Modelo CSV", use_container_width=True, disabled=not st.session_state.trained):
            if st.session_state.rbf_model is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_name = f"modelo_{timestamp}"
                st.session_state.rbf_model.save_model(model_name)
                st.success(f"✅ Modelo guardado en CSV: {model_name}")
        
        # Cargar desde CSV
        csv_models = list(Path("modelos_guardados").glob("*_config.csv"))
        if csv_models:
            model_names = list(set([f.name.replace('_config.csv', '') for f in csv_models]))
            selected_csv_model = st.selectbox(
                "Seleccionar modelo CSV:",
                [""] + model_names
            )
            
            if selected_csv_model and st.button("📂 Cargar Modelo CSV", use_container_width=True):
                try:
                    nuevo_modelo = RBFNetwork()
                    nuevo_modelo.load_model(selected_csv_model)
                    st.session_state.rbf_model = nuevo_modelo
                    st.session_state.trained = True
                    
                    # Configurar las columnas de entrada/salida y datos para el modelo cargado
                    if st.session_state.df is None:
                        # Cargar el dataset de ejemplo si no hay datos cargados
                        st.session_state.df = pd.read_csv("data/ejemplo_dataset.csv")
                    
                    # Detectar columnas si no están configuradas
                    if 'input_cols' not in st.session_state or not st.session_state.input_cols:
                        from utils import detect_inputs_outputs
                        input_cols, output_cols = detect_inputs_outputs(st.session_state.df)
                        st.session_state.input_cols = input_cols
                        st.session_state.output_cols = output_cols
                    
                    # Preparar datos de entrenamiento
                    df = st.session_state.df
                    
                    # Convertir a float64 para mayor precisión
                    for col in st.session_state.input_cols + st.session_state.output_cols:
                        df[col] = df[col].astype(np.float64)
                    
                    X = df[st.session_state.input_cols].values
                    y = df[st.session_state.output_cols].values
                    
                    # Verificar y limpiar datos
                    X = np.nan_to_num(X, 0)  # Reemplazar NaN con 0
                    y = np.nan_to_num(y, 0)  # Reemplazar NaN con 0
                    
                    # Asegurarse de que los datos estén en el formato correcto
                    X = X.astype(np.float64)
                    y = y.astype(np.float64)
                    
                    # División entrenamiento/prueba
                    split_idx = int(len(X) * 70 / 100)  # 70% para entrenamiento por defecto
                    st.session_state.X_train = X[:split_idx]
                    st.session_state.y_train = y[:split_idx]
                    st.session_state.X_test = X[split_idx:]
                    st.session_state.y_test = y[split_idx:]
                    
                    # Guardar rangos de los datos para validación
                    st.session_state.input_ranges = {
                        col: (df[col].min(), df[col].max()) 
                        for col in st.session_state.input_cols
                    }
                    st.session_state.output_ranges = {
                        col: (df[col].min(), df[col].max()) 
                        for col in st.session_state.output_cols
                    }
                    
                    st.success(f"✅ Modelo CSV cargado: {selected_csv_model}")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error al cargar el modelo: {str(e)}")
                except Exception as e:
                    st.error(f"❌ Error al cargar el modelo: {str(e)}")
    
    with save_tab2:
        st.write("### 📦 Formato PKL")
        # Guardar en PKL (formato antiguo)
        if st.button("💾 Guardar Modelo PKL", use_container_width=True, disabled=not st.session_state.trained):
            if st.session_state.rbf_model is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"checkpoints/modelo_{timestamp}.pkl"
                save_model(st.session_state.rbf_model, filename)
                st.success(f"✅ Modelo guardado: {filename}")
        
        # Cargar desde PKL
        model_files = list(Path("checkpoints").glob("*.pkl"))
        if model_files:
            selected_model = st.selectbox(
                "Cargar modelo PKL existente:",
                [""] + [f.name for f in model_files]
            )
            
            if selected_model and st.button("📂 Cargar Modelo PKL", use_container_width=True):
                model_path = f"checkpoints/{selected_model}"
                loaded_model = load_model(model_path)
                if loaded_model:
                    st.session_state.rbf_model = loaded_model
                    st.session_state.trained = True
                    st.success(f"✅ Modelo cargado: {selected_model}")
                    st.rerun()

# ==================== CONTENIDO PRINCIPAL ====================

# Crear pestañas
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Dataset",
    "⚙️ Entrenamiento",
    "🤖 Simulación",
    "🔢 Matriz de Interpolación",
    "📈 Reportes",
    "ℹ️ Información"
])

# ==================== PESTAÑA 1: DATASET ====================
with tab1:
    st.header("📊 Análisis del Dataset")
    
    if st.session_state.df is not None:
        df = st.session_state.df
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total de Patrones", len(df))
        with col2:
            st.metric("Número de Entradas", len(st.session_state.input_cols) if st.session_state.input_cols else 0)
        with col3:
            st.metric("Número de Salidas", len(st.session_state.output_cols) if st.session_state.output_cols else 0)
        with col4:
            st.metric("Columnas Totales", len(df.columns))
        
        st.subheader("Vista del Dataset")
        st.dataframe(df, use_container_width=True, height=300)
        
        st.subheader("📈 Estadísticas Descriptivas")
        st.dataframe(df.describe(), use_container_width=True)
        
        # Verificación de datos
        st.subheader("✅ Validación de Datos")
        col1, col2 = st.columns(2)
        
        with col1:
            missing_values = df.isnull().sum().sum()
            if missing_values > 0:
                st.warning(f"⚠️ Valores faltantes: {missing_values}")
                st.dataframe(df.isnull().sum()[df.isnull().sum() > 0])
            else:
                st.success("✅ No hay valores faltantes")
        
        with col2:
            duplicates = df.duplicated().sum()
            if duplicates > 0:
                st.warning(f"⚠️ Filas duplicadas: {duplicates}")
            else:
                st.success("✅ No hay filas duplicadas")
    else:
        st.info("👈 Por favor, cargue un dataset desde la barra lateral")

# ==================== PESTAÑA 2: ENTRENAMIENTO ====================
with tab2:
    st.header("⚙️ Entrenamiento de la Red RBF")
    
    if st.session_state.training:
        # Preparar datos
        if st.session_state.X_train is None:
            df = st.session_state.df
            # Asegurarse de que X e y sean arrays numpy
            X = df[st.session_state.input_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy()
            y = df[st.session_state.output_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy()
            
            # Normalizar datos
            if normalization != "Ninguna":
                X, scaler_X = normalize_data(X, method=normalization)
                y, scaler_y = normalize_data(y, method=normalization)
                st.session_state.scaler_X = scaler_X
                st.session_state.scaler_y = scaler_y
            
            # Dividir datos
            split_idx = int(len(X) * train_split / 100)
            st.session_state.X_train = X[:split_idx]
            st.session_state.y_train = y[:split_idx]
            st.session_state.X_test = X[split_idx:]
            st.session_state.y_test = y[split_idx:]
            
            # Crear modelo
            st.session_state.rbf_model = RBFNetwork(
                num_centers=num_centers,
                activation=activation_function,
                center_method=center_method,
                error_optimo=error_optimo
            )
        
        # Entrenar
        status_placeholder = st.empty()
        metrics_placeholder = st.empty()
        chart_placeholder = st.empty()
        log_placeholder = st.empty()
        
        with status_placeholder.container():
            st.info("✅ Entrenamiento terminado...")
        
        # Entrenar el modelo
        history = st.session_state.rbf_model.train(
            st.session_state.X_train,
            st.session_state.y_train,
            max_iterations=1
        )
        
        st.session_state.training_history.append(history)
        
        # Actualizar métricas
        with metrics_placeholder.container():
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Época", 1)
            with col2:
                st.metric("EG", f"{history['EG']:.4f}")
            with col3:
                st.metric("MAE", f"{history['MAE']:.4f}")
            with col4:
                st.metric("RMSE", f"{history['RMSE']:.4f}")
        
        # Gráfico de error
        with chart_placeholder.container():
            fig = plot_error_vs_epoch(st.session_state.training_history, error_optimo)
            st.pyplot(fig)
        
        # Log
        with log_placeholder.container():
            st.text_area(
                "📝 Log de Entrenamiento",
                f"Época 1 — EG={history['EG']:.4f} — Estado: Entrenado",
                height=100
            )
        
        # Verificar convergencia
        if history['EG'] <= error_optimo:
            st.session_state.training = False
            st.session_state.trained = True
            st.success("✅ ¡La red ha convergido!")
            st.balloons()
        else:
            time.sleep(delay_ms / 1000)
            if not st.session_state.paused:
                st.rerun()
    
    elif st.session_state.trained:
        st.success("✅ Entrenamiento completado")
        
        # Mostrar resultados finales
        if st.session_state.training_history:
            last_history = st.session_state.training_history[-1]
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Épocas Totales", len(st.session_state.training_history))
            with col2:
                st.metric("EG Final", f"{last_history['EG']:.4f}")
            with col3:
                st.metric("MAE Final", f"{last_history['MAE']:.4f}")
            with col4:
                st.metric("RMSE Final", f"{last_history['RMSE']:.4f}")
            
            # Gráfico de error
            st.subheader("📉 Evolución del Error")
            fig = plot_error_vs_epoch(st.session_state.training_history, error_optimo)
            st.pyplot(fig)
            
            # Tabla de pesos y centros
            st.subheader("⚖️ Pesos y Centros Radiales")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Pesos (W):**")
                weights_df = pd.DataFrame({
                    'Peso': [f'W{i}' for i in range(len(st.session_state.rbf_model.weights))],
                    'Valor': st.session_state.rbf_model.weights.flatten()
                })
                st.dataframe(weights_df, use_container_width=True)
            
            with col2:
                st.write("**Centros Radiales (R):**")
                centers_df = pd.DataFrame(
                    st.session_state.rbf_model.centers,
                    columns=[f'Entrada_{i+1}' for i in range(st.session_state.rbf_model.centers.shape[1])]
                )
                centers_df.index = [f'Centro_{i+1}' for i in range(len(centers_df))]
                st.dataframe(centers_df, use_container_width=True)
            
            # Comparación Yd vs Yr
            st.subheader("📊 Comparación: Salidas Deseadas vs Predichas")
            
            # Predicciones en entrenamiento
            y_pred_train = st.session_state.rbf_model.predict(st.session_state.X_train)
            fig_train = plot_yd_vs_yr(st.session_state.y_train, y_pred_train, "Entrenamiento")
            st.pyplot(fig_train)
            
            # Predicciones en prueba
            if st.session_state.X_test is not None and len(st.session_state.X_test) > 0:
                y_pred_test = st.session_state.rbf_model.predict(st.session_state.X_test)
                fig_test = plot_yd_vs_yr(st.session_state.y_test, y_pred_test, "Prueba")
                st.pyplot(fig_test)
    
    else:
        st.info("👈 Configure los parámetros y presione 'Entrenar' para comenzar")

# ==================== PESTAÑA 3: SIMULACIÓN ====================
with tab3:
    st.header("🤖 Simulación y Predicción")
    
    if st.session_state.trained and st.session_state.rbf_model is not None:
        st.subheader("📝 Ingresar Patrón Manualmente")
        
        input_values = []
        cols = st.columns(len(st.session_state.input_cols))
        
        for i, col_name in enumerate(st.session_state.input_cols):
            with cols[i]:
                val = st.number_input(
                    f"{col_name}:",
                    value=0.0,
                    format="%.4f",
                    key=f"input_{i}"
                )
                input_values.append(val)
        
        if st.button("🔮 Predecir"):
            # Crear DataFrame con los inputs para asegurar el orden correcto de las columnas
            input_dict = {col: [val] for col, val in zip(st.session_state.input_cols, input_values)}
            X_input = pd.DataFrame(input_dict)
            X_input = X_input[st.session_state.input_cols].values  # Asegurar el orden correcto
            
            # Normalizar si es necesario
            if st.session_state.scaler_X is not None:
                X_input = st.session_state.scaler_X.transform(X_input)
            
            try:
                # Asegurarse de que los datos de entrada estén en el formato correcto
                X_input = X_input.astype(np.float64)
                
                # Verificar el rango de los datos de entrada
                for i, col_name in enumerate(st.session_state.input_cols):
                    min_val = st.session_state.df[col_name].min()
                    max_val = st.session_state.df[col_name].max()
                    X_input[0, i] = np.clip(X_input[0, i], min_val, max_val)
                
                # Predecir
                y_pred = st.session_state.rbf_model.predict(X_input)
                
                # Asegurarse de que las predicciones estén en el rango correcto
                for i, col_name in enumerate(st.session_state.output_cols):
                    min_val = st.session_state.df[col_name].min()
                    max_val = st.session_state.df[col_name].max()
                    y_pred[0, i] = np.clip(y_pred[0, i], min_val, max_val)
                
                st.success("✅ Predicción completada")
                
                for i, col_name in enumerate(st.session_state.output_cols):
                    st.metric(f"Salida predicha ({col_name}):", f"{y_pred[0, i]:.4f}")
                    
                # Mostrar rango válido para cada salida
                st.info("📊 Rangos válidos de salida:")
                for col_name in st.session_state.output_cols:
                    min_val = st.session_state.df[col_name].min()
                    max_val = st.session_state.df[col_name].max()
                    st.write(f"{col_name}: [{min_val:.2f} - {max_val:.2f}]")
                    
            except Exception as e:
                st.error(f"❌ Error en la predicción: {str(e)}")
        
        st.markdown("---")
        
        # Cargar CSV de prueba
        st.subheader("📂 Cargar CSV de Prueba")
        
        test_file = st.file_uploader(
            "Seleccionar archivo CSV con patrones de prueba",
            type=['csv'],
            key="test_file"
        )
        
        if test_file is not None:
            try:
                test_df = pd.read_csv(test_file)
                st.dataframe(test_df, use_container_width=True)
                
                if st.button("🔮 Predecir Todo"):
                    X_test = test_df[st.session_state.input_cols].values
                    
                    # Normalizar si es necesario
                    if st.session_state.scaler_X is not None:
                        X_test = st.session_state.scaler_X.transform(X_test)
                    
                    # Predecir
                    y_pred = st.session_state.rbf_model.predict(X_test)
                    
                    # Desnormalizar si es necesario
                    if st.session_state.scaler_y is not None:
                        y_pred = st.session_state.scaler_y.inverse_transform(y_pred)
                    
                    # Crear DataFrame de resultados
                    results_df = test_df.copy()
                    for i, col_name in enumerate(st.session_state.output_cols):
                        results_df[f'{col_name}_Predicho'] = y_pred[:, i]
                    
                    st.success("✅ Predicciones completadas")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Calcular métricas si hay valores deseados
                    if all(col in test_df.columns for col in st.session_state.output_cols):
                        y_true = test_df[st.session_state.output_cols].values
                        
                        from sklearn.metrics import mean_absolute_error, mean_squared_error
                        
                        # Convertir a arrays numpy y aplanar
                        y_true = np.ravel(y_true)
                        y_pred = np.ravel(y_pred)
                        
                        # Calcular el rango de los valores reales
                        rango = np.max(y_true) - np.min(y_true)
                        
                        # Calcular métricas en proporción al rango
                        error_abs = np.abs(y_true - y_pred)
                        eg = np.mean(error_abs) / rango if rango != 0 else np.mean(error_abs)
                        mae = mean_absolute_error(y_true, y_pred) / rango if rango != 0 else mean_absolute_error(y_true, y_pred)
                        rmse = np.sqrt(mean_squared_error(y_true, y_pred)) / rango if rango != 0 else np.sqrt(mean_squared_error(y_true, y_pred))
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("EG", f"{eg:.4f}")
                        with col2:
                            st.metric("MAE", f"{mae:.4f}")
                        with col3:
                            st.metric("RMSE", f"{rmse:.4f}")
                    
                    # Descargar resultados
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Descargar Resultados CSV",
                        data=csv,
                        file_name="predicciones.csv",
                        mime="text/csv"
                    )
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    
    else:
        st.info("⚠️ Primero debe entrenar un modelo")

# ==================== PESTAÑA 4: MATRIZ DE INTERPOLACIÓN ====================
with tab4:
    st.header("🔢 Matriz de Interpolación (Φ)")
    
    if (st.session_state.trained and st.session_state.rbf_model is not None and 
        st.session_state.X_train is not None):
        st.write("La matriz de interpolación contiene las activaciones de las funciones de base radial.")
        
        try:
            # Obtener matriz Φ
            phi_matrix = st.session_state.rbf_model.get_interpolation_matrix(st.session_state.X_train)
        except Exception as e:
            st.error(f"Error al calcular la matriz de interpolación: {str(e)}")
            st.stop()
        
        st.subheader("📊 Visualización de la Matriz")
        
        # Mostrar como tabla
        phi_df = pd.DataFrame(
            phi_matrix,
            columns=['Umbral'] + [f'FA(D{i+1})' for i in range(phi_matrix.shape[1]-1)]
        )
        phi_df.index = [f'Patrón_{i+1}' for i in range(len(phi_df))]
        
        st.dataframe(phi_df, use_container_width=True, height=400)
        
        # Heatmap
        st.subheader("🔥 Mapa de Calor")
        fig = plot_interpolation_matrix(phi_matrix)
        st.pyplot(fig)
        
        # Estadísticas
        st.subheader("📈 Estadísticas de la Matriz")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Dimensiones", f"{phi_matrix.shape[0]} × {phi_matrix.shape[1]}")
        with col2:
            st.metric("Valor Mínimo", f"{phi_matrix.min():.4f}")
        with col3:
            st.metric("Valor Máximo", f"{phi_matrix.max():.4f}")
        with col4:
            st.metric("Media", f"{phi_matrix.mean():.4f}")
        
        # Exportar
        csv = phi_df.to_csv()
        st.download_button(
            label="📥 Exportar Matriz CSV",
            data=csv,
            file_name="matriz_interpolacion.csv",
            mime="text/csv"
        )
    
    else:
        st.info("⚠️ Primero debe entrenar un modelo")

# ==================== PESTAÑA 5: REPORTES ====================
with tab5:
    st.header("📈 Reportes y Análisis")
    
    if st.session_state.trained and st.session_state.rbf_model is not None:
        st.subheader("📋 Resumen del Modelo")
        
        # Configuración
        config_data = {
            "Parámetro": [
                "Número de Centros Radiales",
                "Función de Activación",
                "Método de Selección",
                "Error Óptimo",
                "Normalización",
                "División Train/Test"
            ],
                    "Valor": [
                str(num_centers),
                str(activation_function),
                str(center_method),
                str(error_optimo),
                str(normalization),
                f"{train_split}/{100-train_split}"
            ]
        }
        st.table(pd.DataFrame(config_data))
        
        # Métricas finales
        st.subheader("📊 Métricas de Evaluación")
        
        if st.session_state.training_history:
            last_history = st.session_state.training_history[-1]
            
            # Métricas de entrenamiento
            y_pred_train = st.session_state.rbf_model.predict(st.session_state.X_train)
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            
            mae_train = mean_absolute_error(st.session_state.y_train, y_pred_train)
            rmse_train = np.sqrt(mean_squared_error(st.session_state.y_train, y_pred_train))
            eg_train = np.mean(np.abs(st.session_state.y_train - y_pred_train))
            
            # Métricas de prueba
            if st.session_state.X_test is not None and len(st.session_state.X_test) > 0:
                y_pred_test = st.session_state.rbf_model.predict(st.session_state.X_test)
                mae_test = mean_absolute_error(st.session_state.y_test, y_pred_test)
                rmse_test = np.sqrt(mean_squared_error(st.session_state.y_test, y_pred_test))
                eg_test = np.mean(np.abs(st.session_state.y_test - y_pred_test))
            else:
                mae_test = rmse_test = eg_test = None
            
            metrics_data = {
                "Conjunto": ["Entrenamiento", "Prueba"],
                "EG": [f"{eg_train:.4f}", f"{eg_test:.4f}" if eg_test else "N/A"],
                "MAE": [f"{mae_train:.4f}", f"{mae_test:.4f}" if mae_test else "N/A"],
                "RMSE": [f"{rmse_train:.4f}", f"{rmse_test:.4f}" if rmse_test else "N/A"],
                "Convergencia": ["✅ Sí" if eg_train <= error_optimo else "❌ No", "—"]
            }
            st.table(pd.DataFrame(metrics_data))
        
        # Análisis textual automático
        st.subheader("📝 Análisis Automático")
        
        # Calcular métricas actualizadas
        if st.session_state.rbf_model is not None and st.session_state.X_train is not None:
            y_pred_train = st.session_state.rbf_model.predict(st.session_state.X_train)
            y_true_train = st.session_state.y_train
            
            # Calcular error general de entrenamiento
            error_abs_train = np.abs(y_true_train - y_pred_train)
            rango_train = np.max(y_true_train) - np.min(y_true_train)
            eg_train = np.mean(error_abs_train) / rango_train if rango_train != 0 else np.mean(error_abs_train)
            
            # Calcular error general de prueba si hay datos de prueba
            if st.session_state.X_test is not None and len(st.session_state.X_test) > 0:
                y_pred_test = st.session_state.rbf_model.predict(st.session_state.X_test)
                y_true_test = st.session_state.y_test
                error_abs_test = np.abs(y_true_test - y_pred_test)
                rango_test = np.max(y_true_test) - np.min(y_true_test)
                eg_test = np.mean(error_abs_test) / rango_test if rango_test != 0 else np.mean(error_abs_test)
            else:
                eg_test = None
            
            analysis = generate_report(
                st.session_state.rbf_model,
                st.session_state.training_history,
                error_optimo,
                eg_train,
                eg_test
            )
        else:
            analysis = "No hay suficientes datos para generar el análisis."
        
        st.info(analysis)
        
        # Botón para generar reporte completo
        if st.button("📄 Generar Reporte Completo"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Guardar métricas
            metrics_file = f"resultados/metricas_{timestamp}.json"
            metrics = {
                "configuracion": config_data,
                "metricas_entrenamiento": {
                    "EG": float(eg_train),
                    "MAE": float(mae_train),
                    "RMSE": float(rmse_train)
                },
                "metricas_prueba": {
                    "EG": float(eg_test) if eg_test else None,
                    "MAE": float(mae_test) if mae_test else None,
                    "RMSE": float(rmse_test) if rmse_test else None
                },
                "analisis": analysis
            }
            
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=4, ensure_ascii=False)
            
            # Guardar gráficos
            fig_error = plot_error_vs_epoch(st.session_state.training_history, error_optimo)
            fig_error.savefig(f"resultados/grafico_error_{timestamp}.png", dpi=300, bbox_inches='tight')
            
            fig_train = plot_yd_vs_yr(st.session_state.y_train, y_pred_train, "Entrenamiento")
            fig_train.savefig(f"resultados/grafico_yd_vs_yr_{timestamp}.png", dpi=300, bbox_inches='tight')
            
            # Guardar matriz
            phi_matrix = st.session_state.rbf_model.get_interpolation_matrix(st.session_state.X_train)
            phi_df = pd.DataFrame(phi_matrix)
            phi_df.to_csv(f"resultados/matriz_interpolacion_{timestamp}.csv", index=False)
            
            st.success(f"✅ Reporte generado en la carpeta 'resultados/' con timestamp {timestamp}")
    
    else:
        st.info("⚠️ Primero debe entrenar un modelo")

# ==================== PESTAÑA 6: INFORMACIÓN ====================
with tab6:
    st.header("ℹ️ Información del Sistema")
    
    st.markdown("""
    ### 🧠 Red Neuronal de Función de Base Radial (RBF)
    
    Esta aplicación implementa una red neuronal RBF completa con las siguientes características:
    
    #### 📚 Características Principales:
    - ✅ Detección automática de entradas y salidas
    - ✅ Múltiples funciones de activación (d² * ln(d), Gaussiana)
    - ✅ Métodos de inicialización de centros (Aleatorio, K-means)
    - ✅ Normalización de datos (MinMax, Estandarización)
    - ✅ División automática entrenamiento/prueba
    - ✅ Métricas de evaluación (EG, MAE, RMSE)
    - ✅ Visualizaciones en tiempo real
    - ✅ Guardado y carga de modelos
    - ✅ Exportación de reportes
    - ✅ Integración con Google Drive
    
    #### 🔬 Proceso de Entrenamiento:
    1. **Inicialización**: Selección de centros radiales dentro del rango de datos
    2. **Cálculo de Distancias**: Distancia euclidiana entre patrones y centros
    3. **Activaciones**: Aplicación de la función de base radial
    4. **Matriz de Interpolación**: Construcción de la matriz Φ
    5. **Cálculo de Pesos**: Resolución mediante mínimos cuadrados
    6. **Simulación**: Predicción de salidas
    7. **Evaluación**: Cálculo de métricas y verificación de convergencia
    
    #### 📐 Fórmulas Matemáticas:
    
    **Distancia Euclidiana:**
    """)
