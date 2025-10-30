# 🧠 Red Neuronal de Función de Base Radial (RBF)

Aplicación web completa para entrenar, simular y evaluar redes neuronales RBF con interfaz interactiva profesional.

## 📋 Requisitos Previos

- Python 3.10 o superior
- pip (gestor de paquetes de Python)

## 🚀 Instalación

1. **Clonar o descargar el proyecto**

2. **Instalar dependencias:**

\`\`\`bash
pip install -r requirements.txt
\`\`\`

## ▶️ Ejecución

Para iniciar la aplicación, ejecute:

\`\`\`bash
streamlit run app.py
\`\`\`

La aplicación se abrirá automáticamente en su navegador en `http://localhost:8501`

## 📚 Estructura del Proyecto

\`\`\`
rbf-neural-network/
├── app.py                          # Interfaz principal Streamlit
├── rbf_model.py                    # Implementación de la red RBF
├── utils.py                        # Funciones auxiliares
├── requirements.txt                # Dependencias
├── README.md                       # Este archivo
├── data/                           # Datasets de ejemplo
│   ├── ejemplo_dataset.csv
│   ├── dataset_iot_agricultura.csv
│   └── dataset_ganadero.csv
├── resultados/                     # Métricas y gráficos generados
├── checkpoints/                    # Modelos guardados
└── assets/                         # Recursos visuales
\`\`\`

## 🎯 Características Principales

### ✅ Funcionalidades Implementadas

- **Detección Automática**: Identifica automáticamente columnas de entrada y salida
- **Múltiples Fuentes de Datos**: Carga desde archivo local, Google Drive o datasets de ejemplo
- **Configuración Flexible**: 
  - Número de centros radiales (mínimo = número de entradas)
  - Funciones de activación: d² * ln(d) o Gaussiana
  - Métodos de inicialización: Aleatorio o K-means
  - Normalización: MinMax, Estandarización o Ninguna
- **Entrenamiento en Tiempo Real**: Visualización de métricas durante el entrenamiento
- **Métricas Completas**: EG, MAE, RMSE
- **Visualizaciones**:
  - Evolución del error vs época
  - Salidas deseadas vs predichas
  - Matriz de interpolación (heatmap)
- **Gestión de Modelos**: Guardar y cargar modelos entrenados
- **Simulación**: Predicción con patrones individuales o archivos CSV
- **Reportes**: Generación automática de análisis y exportación

## 📖 Guía de Uso

### 1. Cargar Dataset

**Opción A: Archivo Local**
- Seleccione "Archivo Local" en la barra lateral
- Haga clic en "Browse files" y seleccione su archivo CSV

**Opción B: Google Drive**
- Seleccione "Google Drive"
- Pegue la URL del archivo compartido
- Haga clic en "Cargar desde Google Drive"

**Opción C: Dataset de Ejemplo**
- Seleccione "Dataset de Ejemplo"
- Elija uno de los datasets disponibles
- Haga clic en "Cargar Dataset de Ejemplo"

### 2. Detectar Entradas/Salidas

- Haga clic en "🔍 Detectar Entradas/Salidas"
- El sistema identificará automáticamente las columnas
- **Importante**: No puede modificar esta selección (requisito del sistema)

### 3. Configurar la Red

- **Centros Radiales**: Mínimo igual al número de entradas
- **Función de Activación**: Seleccione d² * ln(d) o Gaussiana
- **Error Óptimo**: Por defecto 0.1
- **División de Datos**: Por defecto 70% entrenamiento, 30% prueba
- **Normalización**: Recomendado para datos con diferentes escalas

### 4. Entrenar

- Haga clic en "▶️ Entrenar"
- Observe la evolución del error en tiempo real
- El entrenamiento se detiene automáticamente al converger

### 5. Simular

- Vaya a la pestaña "🤖 Simulación"
- Ingrese valores manualmente o cargue un CSV
- Obtenga predicciones instantáneas

### 6. Generar Reportes

- Vaya a la pestaña "📈 Reportes"
- Revise las métricas y análisis automático
- Haga clic en "Generar Reporte Completo" para exportar

## 🧪 Casos de Prueba

### Prueba 1: Dataset Simple
\`\`\`bash
1. Cargar "Ejemplo Simple (4 patrones)"
2. Detectar entradas/salidas
3. Configurar 2 centros radiales
4. Entrenar y verificar convergencia
\`\`\`

### Prueba 2: Dataset IoT Agricultura
\`\`\`bash
1. Cargar "IoT Agricultura"
2. Detectar entradas/salidas (5 entradas, 1 salida)
3. Configurar 5 centros radiales (mínimo)
4. Normalización: MinMax
5. Entrenar y analizar resultados
\`\`\`

### Prueba 3: Guardar y Cargar Modelo
\`\`\`bash
1. Entrenar un modelo
2. Hacer clic en "💾 Guardar Modelo"
3. Reiniciar la aplicación
4. Cargar el modelo guardado
5. Realizar simulaciones
\`\`\`

### Prueba 4: Simulación con CSV
\`\`\`bash
1. Entrenar un modelo
2. Ir a pestaña "Simulación"
3. Cargar CSV de prueba
4. Obtener predicciones
5. Descargar resultados
\`\`\`

### Prueba 5: Visualización de Matriz
\`\`\`bash
1. Entrenar un modelo
2. Ir a pestaña "Matriz de Interpolación"
3. Visualizar matriz Φ
4. Exportar a CSV
\`\`\`

## 📐 Fundamentos Matemáticos

### Proceso de Entrenamiento

1. **Inicialización de Centros**
   - Aleatorio: dentro del rango [min(X), max(X)]
   - K-means: clustering óptimo

2. **Cálculo de Distancias**
   \`\`\`
   D_pj = √(Σ(X_p - R_j)²)
   \`\`\`

3. **Función de Activación**
   \`\`\`
   FA(D_pj) = (D_pj)² × ln(D_pj)
   \`\`\`

4. **Matriz de Interpolación**
   \`\`\`
   A = [1, FA(D_p1), FA(D_p2), ..., FA(D_ph)]
   \`\`\`

5. **Cálculo de Pesos**
   \`\`\`
   W = (A^T × A)^(-1) × A^T × Y
   \`\`\`

6. **Predicción**
   \`\`\`
   Y_r = A × W
   \`\`\`

### Métricas de Evaluación

- **EG (Error General)**: `Σ|Y_d - Y_r| / N`
- **MAE**: `(1/N) × Σ|Y_d - Y_r|`
- **RMSE**: `√((1/N) × Σ(Y_d - Y_r)²)`

### Criterio de Convergencia

La red converge cuando: **EG ≤ Error de Aproximación Óptimo**

## 💡 Consejos y Mejores Prácticas

### Selección de Centros Radiales

- **Mínimo**: Igual al número de entradas
- **Recomendado**: Entre n_entradas y 2×n_entradas
- **Máximo**: No exceder el 50% del número de patrones

### Normalización

- **MinMax**: Recomendado para datos con rangos muy diferentes
- **Estandarización**: Útil cuando los datos tienen distribución normal
- **Ninguna**: Solo si los datos ya están en escala similar

### División de Datos

- **70/30**: Estándar para datasets medianos (50-200 patrones)
- **80/20**: Para datasets grandes (>200 patrones)
- **60/40**: Para datasets pequeños (<50 patrones)

### Convergencia

Si el modelo no converge:
1. Aumentar el número de centros radiales
2. Verificar la calidad de los datos
3. Probar con normalización diferente
4. Considerar usar K-means para centros

## 🔧 Solución de Problemas

### Error: "No se pudo cargar el archivo"
- Verifique que el CSV esté bien formado
- Asegúrese de que tenga columnas numéricas
- Revise que no haya valores faltantes críticos

### Error: "El modelo no converge"
- Aumente el número de centros radiales
- Active la normalización de datos
- Verifique que los datos sean apropiados para RBF

### Error: "Dimensiones incompatibles"
- Asegúrese de que el CSV de simulación tenga las mismas columnas de entrada
- Verifique que los datos estén en el mismo formato

## 📊 Datasets de Ejemplo Incluidos

### 1. Ejemplo Simple (4 patrones)
- **Entradas**: 2 (X1, X2)
- **Salidas**: 1 (Y)
- **Uso**: Pruebas básicas y validación

### 2. IoT Agricultura (60 patrones)
- **Entradas**: 5 (Temperatura, Humedad Suelo, PH, Luminosidad, Humedad Ambiente)
- **Salidas**: 1 (Necesidad de Riego)
- **Uso**: Clasificación de necesidad de riego

### 3. Ganadero
- **Entradas**: 4 (Peso, Edad, Raza, Consumo)
- **Salidas**: 1 (Producción de Leche)
- **Uso**: Predicción de producción

## 📞 Soporte

Para problemas técnicos o preguntas:
- Revise la pestaña "ℹ️ Información" en la aplicación
- Consulte los apuntes del curso
- Verifique que todas las dependencias estén instaladas correctamente

## 📝 Notas Técnicas

- La aplicación usa Streamlit para la interfaz web
- Los cálculos se realizan con NumPy para máxima eficiencia
- Los modelos se guardan en formato pickle
- Las métricas se exportan en formato JSON
- Los gráficos se generan con Matplotlib

## 🎓 Referencias

- Apuntes del curso de Inteligencia Artificial
- Documentación de redes neuronales RBF
- Teoría de funciones de base radial

---

**Versión**: 1.0.0  
**Desarrollado con**: Python 3.10+, Streamlit, NumPy, Pandas, Matplotlib, Scikit-learn

¡Disfrute usando la aplicación de Red Neuronal RBF! 🧠✨
