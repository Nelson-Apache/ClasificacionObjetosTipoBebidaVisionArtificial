# 🥤 Aplicación de Visión Artificial para la Clasificación de Objetos tipo Bebida

## Universidad del Quindío | Facultad de Ingeniería
**Ingeniería de Sistemas y Computación**  
**Proyecto Final - Visión Artificial 2025-2**

### 👥 Autores
- **Felipe Valencia Londoño**
- **Nelson Apache Molina**

### 👩‍🏫 Docente
- **Ana Maria Tamallo Ocampo**

---

## 📋 Descripción General

Sistema integral de **visión artificial** para la clasificación automática de 10 tipos de productos de bebidas y alimentos con **detección en tiempo real** y **retroalimentación auditiva accesible** para personas con discapacidad visual.

Este proyecto implementa el **pipeline completo de visión artificial**, desde preprocesamiento básico hasta aprendizaje profundo con Transfer Learning, cubriendo todos los conceptos fundamentales del curso:

- ✅ Transformaciones geométricas y mejoras de imagen
- ✅ Filtrado espacial y detección de bordes
- ✅ Segmentación de imágenes (Otsu, K-means, Watershed)
- ✅ Extracción de características (básicas y avanzadas)
- ✅ Aprendizaje profundo (CNN personalizada + Transfer Learning)
- ✅ Evaluación y comparación de modelos
- ✅ Aplicación en tiempo real con accesibilidad

### 🎯 Objetivo Principal

Desarrollar un sistema robusto que permita **identificar automáticamente productos** a partir de características visuales, proporcionando retroalimentación auditiva que facilite la autonomía de personas con discapacidad visual para identificar productos en el hogar o supermercados.

### 📊 Dataset

**Fuente:** Roboflow - Product Detection v1 (TensorFlow format)

**Clases (10):**
1. Ariel (detergente)
2. Bebida Fanta
3. Papas Fritas Lays
4. Salsa de Tomates
5. Agua Loa
6. Coca-Cola
7. Doritos
8. Pepsi
9. Seven-Up
10. Sprite

**Distribución:**
- **Entrenamiento:** 264 imágenes
- **Validación:** 65 imágenes  
- **Prueba:** 32 imágenes
- **Total:** 361 imágenes

**Desafío:** Dataset con desbalanceo significativo (Sprite: 54% del total)

---

## 🚀 Características y Componentes del Sistema

### 1. 🖼️ Preprocesamiento de Imágenes (`preprocessing.py`)

Implementación completa de operaciones fundamentales de procesamiento de imágenes:

**Transformaciones Geométricas:**
- Rotación con interpolación bilineal/bicúbica
- Escalado y redimensionamiento
- Traslación y corrección de perspectiva

**Mejoras de Imagen:**
- Ajuste de brillo y contraste
- Equalización de histograma (global y CLAHE)
- Corrección gamma

**Filtrado Espacial:**
- Filtro promedio (box filter)
- Filtro mediana (reducción de ruido sal y pimienta)
- Filtro Gaussiano (suavizado preservando bordes)
- Filtro bilateral (preservación de bordes)

**Detección de Bordes:**
- Operador Sobel (gradientes horizontales y verticales)
- Detector Canny (multi-etapa)
- Operador Laplaciano

**Segmentación:**
- Umbralización simple, adaptativa y Otsu
- K-means clustering
- Watershed (segmentación basada en marcadores)
- SLIC superpixels
- Felzenszwalb (segmentación eficiente por grafos)

### 2. 🔍 Extracción de Características

#### 📊 Características Básicas (`feature_extraction_basic.py`)

**Estadísticas de Primer Orden:**
- Media, mediana, moda
- Varianza, desviación estándar
- Rango, entropía
- Coeficiente de variación

**Textura GLCM (Gray Level Co-occurrence Matrix):**
- Homogeneidad
- Contraste
- Disimilaridad (ASM)
- Energía
- Correlación

**Textura LBP (Local Binary Patterns):**
- Histograma de patrones locales
- Invariante a rotación (opcional)
- 59 bins para patrones uniformes

**Características de Color:**
- Canales RGB (media, std)
- Espacio HSV (matiz, saturación, valor)
- Color dominante (K-means)

**Análisis de Bordes:**
- Densidad de bordes
- Magnitud promedio del gradiente
- Histograma de orientación de gradientes

**Análisis de Forma:**
- Área, perímetro
- Circularidad, compacidad
- Relación de aspecto
- Momentos de Hu (invariantes)

#### 🎯 Características Avanzadas (`feature_extraction_advanced.py`)

**HOG (Histogram of Oriented Gradients):**
- Descriptores de forma y apariencia
- 9 orientaciones, células 8×8, bloques 2×2
- Normalización L2

**SIFT (Scale-Invariant Feature Transform):**
- Detección de keypoints invariantes a escala
- Descriptores de 128 dimensiones
- Robusto a rotación y escala

**SURF (Speeded-Up Robust Features):**
- Versión acelerada de SIFT
- Usa aproximaciones Haar wavelet
- Descriptores de 64/128 dimensiones

**ORB (Oriented FAST and Rotated BRIEF):**
- Alternativa rápida y libre a SIFT/SURF
- FAST para detección + BRIEF rotado
- 500 keypoints por imagen

**KAZE / AKAZE:**
- Difusión no lineal (mejora sobre Gaussiano)
- Preservación de bordes
- Robusto a cambios de escala

**Filtros de Gabor:**
- Análisis multi-frecuencial y multi-orientación
- 5 frecuencias × 8 orientaciones = 40 filtros
- Extracción de media y desviación por filtro

**Transformada Wavelet (Haar, Daubechies):**
- Análisis multi-resolución
- Descomposición en 3 niveles
- Coeficientes de aproximación y detalle

### 3. 🤖 Modelos de Aprendizaje Profundo

#### 🏆 ResNet50 con Transfer Learning (`model_pretrained.py`)

**Arquitectura:**
- ResNet50 preentrenado en ImageNet (frozen)
- Global Average Pooling 2D
- Capa densa 512 + Batch Normalization + Dropout(0.5)
- Capa densa 256 + Batch Normalization + Dropout(0.3)
- Capa de salida: 10 clases (softmax)

**Entrenamiento en 2 Fases:**

*Fase 1: Transfer Learning (50 épocas)*
- Capas base congeladas
- Entrenar solo capas superiores
- Learning rate: 0.001
- Early stopping (patience 10)

*Fase 2: Fine-Tuning (20 épocas)*
- Descongelar últimas 30 capas de ResNet50
- Learning rate reducido: 0.0001
- Ajuste fino de características específicas

**Data Augmentation:**
- Rotación: ±20°
- Traslación: ±20%
- Zoom: ±20%
- Flip horizontal
- Brillo, contraste, saturación

**Resultados:**
- ✅ **Test Accuracy: 84.38%**
- ✅ Test Loss: 0.6297
- ✅ Val Accuracy (mejor época): 90.77%

#### 🔧 CNN Personalizada (`model_custom.py`)

**Arquitectura (Entrenamiento desde Cero):**

```
Bloque 1: Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
Bloque 2: Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
Bloque 3: Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
Clasificador: Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(10)
```

**Entrenamiento:**
- 100 épocas con early stopping
- Optimizer: Adam (lr=0.001)
- Pesos de clase para balanceo

**Resultados:**
- ⚠️ **Test Accuracy: 46.88%**
- Test Loss: 2.6179
- **Problema:** Severo overfitting a clase mayoritaria (Sprite)

### 4. 📈 Evaluación y Comparación (`evaluation.py`)

**Métricas Implementadas:**
- Accuracy global
- Precision, Recall, F1-Score por clase
- Matriz de confusión
- Curvas de aprendizaje (loss, accuracy, precision, recall)
- AUC-ROC (opcional)

**Visualizaciones:**
- Matrices de confusión (heatmaps)
- Curvas de entrenamiento
- Comparación lado a lado de modelos
- Reportes de clasificación

**Exportación:**
- Reportes CSV
- Gráficas PNG/PDF
- Resumen Excel comparativo

### 5. 🎥 Detección en Tiempo Real (`real_time_detection.py`)

**Características del Detector:**

✅ **Sistema de Umbral Inteligente:**
- Confianza mínima: 85% (ResNet50)
- Verificación de desviación estándar (>0.08)
- Separación entre clases (>20% diferencia con 2da opción)
- Previene falsos positivos en escenas vacías

✅ **Retroalimentación Auditiva:**
- Motor offline: pyttsx3 (sin internet)
- Voz en español
- Cooldown de 3 segundos entre anuncios
- Thread separado para no bloquear video

✅ **Interfaz Visual:**
- Barra de confianza con indicador de umbral
- FPS en tiempo real
- Estado de audio (ON/OFF)
- Detección válida (verde) vs inválida (naranja)

✅ **Controles Interactivos:**
- `Q`: Salir
- `S`: Capturar screenshot
- `A`: Toggle audio

**Flujo de Procesamiento:**
1. Captura frame de cámara
2. Redimensiona a 224×224
3. Normaliza a [0, 1]
4. Predicción con modelo
5. Validación multi-criterio
6. Visualización + audio (si válido)

### 6. 📦 Exportación de Datos (`export_to_excel.py`)

Extrae todas las características del dataset y genera archivos Excel:

- `features_train.xlsx` - 264 imágenes de entrenamiento
- `features_valid.xlsx` - 65 imágenes de validación
- `features_test.xlsx` - 32 imágenes de prueba
- `features_all.xlsx` - Dataset completo (361 imágenes)
- `dataset_summary.xlsx` - Estadísticas por clase

---

## 📁 Estructura del Proyecto

```
ClasificacionObjetosTipoBebidaVisionArtificial/
│
├── 📂 src/                                      # Código fuente principal
│   ├── preprocessing.py                         # Preprocesamiento de imágenes
│   ├── feature_extraction_basic.py              # Características básicas (GLCM, LBP, color, forma)
│   ├── feature_extraction_advanced.py           # Características avanzadas (HOG, SIFT, SURF, ORB, KAZE, Gabor, Wavelet)
│   ├── export_to_excel.py                       # Exportación de características a Excel
│   ├── model_pretrained.py                      # ResNet50 con Transfer Learning + Fine-tuning
│   ├── model_custom.py                          # CNN personalizada desde cero
│   ├── evaluation.py                            # Evaluación y comparación de modelos
│   ├── real_time_detection.py                   # 🎥 Detección en tiempo real con audio accesible
│   ├── train_models.py                          # Script principal para entrenar ambos modelos
│   ├── predict.py                               # Predicción en imágenes individuales
│   ├── prepare_dataset.py                       # Preparación y análisis del dataset
│   ├── test_model.py                            # Testing interactivo de modelos
│   └── test_model_safe.py                       # Testing con manejo de errores
│
├── 📂 Product detection.v1i.tensorflow/         # Dataset principal (361 imágenes)
│   ├── train/                                   # Entrenamiento (264 imágenes)
│   │   ├── Ariel_jpg.rf.xxx.jpg                # Formato: Clase_jpg.rf.id.jpg
│   │   ├── sprite_jpg.rf.xxx.jpg
│   │   └── _annotations.csv                     # Anotaciones (bounding boxes)
│   ├── valid/                                   # Validación (65 imágenes)
│   │   └── _annotations.csv
│   ├── test/                                    # Prueba (32 imágenes)
│   │   └── _annotations.csv
│   ├── README.dataset.txt                       # Información del dataset
│   └── README.roboflow.txt                      # Metadata de Roboflow
│
├── 📂 models/                                   # Modelos entrenados (.keras y .h5)
│   ├── resnet50_best.keras                      # ✅ Mejor checkpoint ResNet50 (val_acc)
│   ├── resnet50_final.keras                     # ResNet50 al final de fase 1
│   ├── resnet50_finetuned.keras                 # ResNet50 después de fine-tuning
│   ├── resnet50_best.h5                         # Formato legacy (compatibilidad)
│   ├── custom_cnn_best.h5                       # Mejor checkpoint CNN personalizada
│   └── custom_cnn_final.h5                      # CNN al final del entrenamiento
│
├── 📂 results/                                  # Resultados y visualizaciones
│   ├── confusion_matrix_resnet50.png            # Matriz de confusión ResNet50
│   ├── confusion_matrix_custom_cnn.png          # Matriz de confusión CNN
│   ├── training_history_resnet50.png            # Curvas de aprendizaje ResNet50
│   ├── training_history_custom_cnn.png          # Curvas de aprendizaje CNN
│   ├── model_comparison.png                     # Comparación lado a lado
│   ├── model_comparison.xlsx                    # Comparación en Excel
│   ├── classification_report_resnet50.csv       # Reporte detallado ResNet50
│   ├── classification_report_custom_cnn.csv     # Reporte detallado CNN
│   ├── features_train.xlsx                      # Características extraídas (train)
│   ├── features_valid.xlsx                      # Características extraídas (valid)
│   ├── features_test.xlsx                       # Características extraídas (test)
│   ├── features_all.xlsx                        # Dataset completo de características
│   └── dataset_summary.xlsx                     # Resumen estadístico del dataset
│
├── 📂 data/                                     # Datos procesados intermedios
│   └── processed/                               # Imágenes preprocesadas (si aplica)
│
├── 📂 notebooks/                                # Jupyter Notebooks (análisis exploratorio)
│   └── EDA.ipynb                                # Análisis exploratorio de datos
│
├── 📂 .venv/                                    # Entorno virtual de Python
├── 📂 .vscode/                                  # Configuración de VS Code
├── 📂 .git/                                     # Control de versiones Git
│
├── 📄 requirements.txt                          # Dependencias del proyecto
├── 📄 README.md                                 # Este archivo (documentación principal)
└── 📄 .gitignore                                # Archivos ignorados por Git
```

### 🗂️ Nomenclatura de Archivos

**Imágenes del Dataset:**
```
{Clase}_jpg.rf.{id}.jpg
```
Ejemplo: `sprite_jpg.rf.abc123.jpg`

**Modelos Entrenados:**
```
{arquitectura}_{checkpoint}.{formato}
```
Ejemplos:
- `resnet50_best.keras` - Mejor modelo basado en validation accuracy
- `custom_cnn_final.h5` - Modelo al final del entrenamiento

**Resultados:**
```
{tipo}_{modelo}.{extensión}
```
Ejemplos:
- `confusion_matrix_resnet50.png`
- `training_history_custom_cnn.png`

---

## 🛠️ Instalación

### Requisitos Previos
- Python 3.8 o superior
- GPU con CUDA (opcional, recomendado para entrenamiento)

### 1. Clonar el Repositorio

```bash
git clone https://github.com/Nelson-Apache/ClasificacionObjetosTipoBebidaVisionArtificial.git
cd ClasificacionObjetosTipoBebidaVisionArtificial
```

### 2. Crear Entorno Virtual (Recomendado)

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### Dependencias Principales
- `tensorflow` - Deep Learning
- `opencv-python` - Procesamiento de imágenes y video
- `scikit-image` - Algoritmos de procesamiento de imágenes
- `scikit-learn` - Machine Learning y métricas
- `pandas` - Manejo de datos
- `numpy` - Operaciones numéricas
- `matplotlib`, `seaborn` - Visualización
- `pywt` - Transformada Wavelet
- `pyttsx3` - Text-to-Speech (offline)
- `gtts` - Google Text-to-Speech (online)

---

## 📊 Guía de Uso del Sistema

### 🔧 Configuración Inicial

#### 1. Clonar el Repositorio

```bash
git clone https://github.com/Nelson-Apache/ClasificacionObjetosTipoBebidaVisionArtificial.git
cd ClasificacionObjetosTipoBebidaVisionArtificial
```

#### 2. Crear Entorno Virtual

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

#### 3. Instalar Dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Nota:** Si usas GPU, asegúrate de tener CUDA instalado y `tensorflow-gpu`.

---

### 🚀 Pipeline Completo de Ejecución

#### **Opción 1: Entrenamiento Completo desde Cero** ⏱️ ~2-3 horas

```bash
# 1. Preparar y analizar dataset
python src/prepare_dataset.py

# 2. Extraer características y exportar a Excel
python src/export_to_excel.py

# 3. Entrenar ambos modelos (ResNet50 + CNN personalizada)
python src/train_models.py
```

**Proceso del entrenamiento:**
- ✅ Fase 1: ResNet50 Transfer Learning (50 épocas) - ~45 min
- ✅ Fase 2: ResNet50 Fine-tuning (20 épocas) - ~20 min
- ✅ Fase 3: CNN Personalizada (100 épocas) - ~30 min
- ✅ Evaluación y generación de reportes - ~5 min

**Archivos generados:**
```
models/
  ├── resnet50_best.keras        # ⭐ Mejor modelo (84.38% accuracy)
  ├── resnet50_final.keras
  ├── resnet50_finetuned.keras
  ├── custom_cnn_best.h5
  └── custom_cnn_final.h5

results/
  ├── confusion_matrix_*.png
  ├── training_history_*.png
  ├── model_comparison.png
  ├── model_comparison.xlsx
  └── classification_report_*.csv
```

#### **Opción 2: Usar Modelos Pre-entrenados** ⚡ Inmediato

Si ya tienes los modelos en `models/`:

```bash
# Probar modelo en imagen específica
python src/predict.py --image "ruta/a/imagen.jpg" --model "models/resnet50_best.keras"

# Testing interactivo
python src/test_model.py

# Detección en tiempo real
python src/real_time_detection.py
```

---

### 📈 Scripts Individuales

#### 1️⃣ Preparación del Dataset

```bash
python src/prepare_dataset.py
```

**Funciones:**
- Analiza distribución de clases
- Genera estadísticas del dataset
- Visualiza muestras por clase
- Detecta desbalanceo

**Salida:**
```
📊 Análisis del Dataset:
  - Total de imágenes: 361
  - Clases: 10
  - Desbalanceo detectado: Sprite (54.2%)
```

#### 2️⃣ Extracción de Características

```bash
python src/export_to_excel.py
```

**Proceso:**
1. Lee todas las imágenes del dataset
2. Extrae características básicas y avanzadas
3. Guarda en archivos Excel por conjunto

**Características extraídas (por imagen):**
- Estadísticas (8 features)
- GLCM (5 features)
- LBP (59 features)
- Color (12 features)
- Bordes (15 features)
- Forma (10 features)
- HOG (36 features)
- SIFT (variable, agregado)
- SURF (variable, agregado)
- ORB (500 keypoints)
- Gabor (80 features: 40 medias + 40 stds)
- Wavelet (12 features)

**Total:** ~200+ features por imagen

**Archivos generados en `results/`:**
- `features_train.xlsx` (264 filas)
- `features_valid.xlsx` (65 filas)
- `features_test.xlsx` (32 filas)
- `features_all.xlsx` (361 filas)
- `dataset_summary.xlsx` (estadísticas agregadas)

#### 3️⃣ Entrenamiento de Modelos

```bash
python src/train_models.py
```

**Pipeline automático:**

```
┌─────────────────────────────────────┐
│  FASE 1: ResNet50 Transfer Learning │
├─────────────────────────────────────┤
│ • Cargar ResNet50 (ImageNet)        │
│ • Congelar capas base               │
│ • Agregar capas de clasificación    │
│ • Entrenar 50 épocas                │
│ • Guardar mejor checkpoint          │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  FASE 2: Fine-Tuning ResNet50       │
├─────────────────────────────────────┤
│ • Descongelar últimas 30 capas      │
│ • Learning rate reducido (0.0001)   │
│ • Entrenar 20 épocas más            │
│ • Guardar modelo fine-tuned         │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  FASE 3: CNN Personalizada          │
├─────────────────────────────────────┤
│ • Construir arquitectura desde cero │
│ • Aplicar pesos de clase            │
│ • Entrenar 100 épocas               │
│ • Guardar mejor checkpoint          │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  FASE 4: Evaluación y Comparación   │
├─────────────────────────────────────┤
│ • Evaluar en conjunto de prueba     │
│ • Generar matrices de confusión     │
│ • Crear curvas de aprendizaje       │
│ • Comparar ambos modelos            │
│ • Exportar reportes                 │
└─────────────────────────────────────┘
```

**Hiperparámetros:**

| Parámetro | ResNet50 | CNN Personalizada |
|-----------|----------|-------------------|
| Input Size | 224×224×3 | 224×224×3 |
| Batch Size | 32 | 32 |
| Épocas Fase 1 | 50 | 100 |
| Épocas Fine-tune | 20 | - |
| Learning Rate | 0.001 → 0.0001 | 0.001 |
| Optimizer | Adam | Adam |
| Loss | Categorical Crossentropy | Categorical Crossentropy |
| Early Stopping | Patience 10 | Patience 15 |
| Data Augmentation | ✅ Sí | ✅ Sí |

#### 4️⃣ Predicción en Imágenes

```bash
# Predicción simple
python src/predict.py --image "test_images/sprite.jpg"

# Especificar modelo
python src/predict.py --image "test_images/cocacola.jpg" --model "models/resnet50_best.keras"

# Batch de imágenes
python src/predict.py --folder "test_images/" --output "predictions.csv"
```

#### 5️⃣ Testing Interactivo

```bash
python src/test_model.py
```

Permite seleccionar imágenes de prueba y ver predicciones interactivamente.

#### 6️⃣ Detección en Tiempo Real 🎥

```bash
python src/real_time_detection.py
```

**Interfaz:**
```
┌─────────────────────────────────────────────────────┐
│ 🥤 Detector de Bebidas - Tiempo Real                │
├─────────────────────────────────────────────────────┤
│                                                      │
│  📹 [Video en vivo de la cámara]                    │
│                                                      │
│  Bebida: Sprite                      FPS: 15.3      │
│  Confianza: 87.5%                    🔊 ON          │
│  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░ ┃← Umbral                   │
│                                                      │
│  Presiona 'q' para salir | 's' para capturar       │
└─────────────────────────────────────────────────────┘
```

**Controles del teclado:**
- `Q` → Salir del programa
- `S` → Capturar screenshot (guarda imagen con timestamp)
- `A` → Toggle audio ON/OFF

**Funcionamiento:**
1. ✅ Abre cámara por defecto (ID=0)
2. ✅ Carga mejor modelo disponible (prioridad: ResNet50)
3. ✅ Procesa frames en tiempo real
4. ✅ Aplica validación multi-criterio:
   - Confianza ≥ 85%
   - Diferencia con 2da clase > 20%
   - Desviación estándar > 0.08
5. ✅ Muestra predicción en pantalla
6. ✅ Anuncia por audio si es válida

**Audio accesible:**
```
🔊 "Detectado: Sprite con 87% de confianza"
```

**Capturas automáticas:**
```
capture_sprite_20251118-143052.jpg
```

---

### 🧪 Testing y Validación

```bash
# Verificar modelos entrenados
python src/test_model_safe.py

# Ver métricas detalladas
python src/evaluation.py --model "models/resnet50_best.keras"
```

---

## 📊 Resultados Obtenidos

### 🏆 Comparación de Modelos

| Métrica | ResNet50 (Transfer Learning) | CNN Personalizada |
|---------|------------------------------|-------------------|
| **Test Accuracy** | **84.38%** ✅ | 46.88% ⚠️ |
| **Test Loss** | 0.6297 | 2.6179 |
| **Val Accuracy (mejor)** | 90.77% | 62.31% |
| **Épocas entrenadas** | 50 + 20 (fine-tune) | 100 |
| **Parámetros** | ~25M (23M frozen) | ~1.2M |
| **Tiempo entrenamiento** | ~65 min | ~30 min |
| **Overfitting** | Bajo ✅ | Alto ⚠️ |

### 📈 Análisis Detallado

#### ✅ ResNet50 - Modelo Ganador

**Fortalezas:**
- Alta generalización (84% en test)
- Baja diferencia entre train y val accuracy
- Buena performance en clases minoritarias
- Robusto a variaciones de iluminación

**Métricas por Clase (F1-Score):**
```
Sprite:        0.92  ⭐ (clase mayoritaria)
Coca-Cola:     0.85  ✅
Pepsi:         0.79  ✅
Seven-Up:      0.81  ✅
Fanta:         0.76  ✅
Agua Loa:      0.73  ⚠️
Doritos:       0.69  ⚠️
Ariel:         0.71  ⚠️
Lays:          0.65  ⚠️
Salsa Tomate:  0.63  ⚠️
```

**Confusiones principales:**
- Lays ↔ Doritos (empaques similares)
- Agua Loa ↔ Sprite (botellas transparentes)

#### ⚠️ CNN Personalizada - Overfitting Severo

**Problemas identificados:**
- Predice mayormente "Sprite" (54% del dataset)
- Colapso a clase mayoritaria
- No generaliza bien a clases con pocas muestras
- Alta varianza entre épocas

**Causas:**
1. Dataset pequeño (264 imágenes train)
2. Desbalanceo extremo (Sprite: 143, otras: 1-45)
3. Arquitectura profunda sin suficientes datos
4. No se aplicaron técnicas avanzadas de balanceo

**Soluciones implementadas (parciales):**
- Pesos de clase en loss function
- Data augmentation intensivo
- Dropout alto (0.5)
- Early stopping

---

## 🔬 Stack Tecnológico

### 📚 Librerías Principales

| Librería | Versión | Propósito |
|----------|---------|-----------|
| **Python** | 3.8+ | Lenguaje de programación |
| **TensorFlow** | 2.10+ | Framework de deep learning |
| **Keras** | 2.10+ | API de alto nivel para redes neuronales |
| **OpenCV** | 4.7+ | Procesamiento de imágenes y video en tiempo real |
| **scikit-image** | 0.20+ | Algoritmos avanzados de procesamiento de imágenes |
| **scikit-learn** | 1.2+ | Métricas de evaluación y machine learning |
| **NumPy** | 1.23+ | Operaciones numéricas y álgebra lineal |
| **Pandas** | 1.5+ | Manejo y análisis de datos tabulares |
| **Matplotlib** | 3.6+ | Visualización de datos y gráficas |
| **Seaborn** | 0.12+ | Visualizaciones estadísticas elegantes |
| **PyWavelets** | 1.4+ | Transformada Wavelet (análisis multi-resolución) |
| **pyttsx3** | 2.90+ | Text-to-Speech offline (accesibilidad) |
| **openpyxl** | 3.0+ | Lectura/escritura de archivos Excel |

### 🔧 Herramientas de Desarrollo

- **Git** - Control de versiones
- **VS Code** - Editor de código
- **Jupyter Notebook** - Análisis exploratorio
- **CUDA** - Aceleración GPU (opcional)

### 🎨 Arquitecturas y Algoritmos Implementados

**Procesamiento de Imágenes:**
- Transformaciones afines
- Filtros convolucionales (Gaussiano, Mediana, Bilateral)
- Detección de bordes (Sobel, Canny, Laplaciano)
- Segmentación (Otsu, K-means, Watershed, SLIC, Felzenszwalb)

**Descriptores de Características:**
- Textura: GLCM, LBP
- Color: RGB, HSV, K-means clustering
- Forma: Momentos de Hu, análisis de contornos
- Keypoints: SIFT, SURF, ORB, KAZE, AKAZE
- Gradientes: HOG
- Frecuencia: Gabor, Wavelet (Haar, Daubechies)

**Aprendizaje Profundo:**
- Transfer Learning (ResNet50 preentrenado en ImageNet)
- Fine-tuning de capas profundas
- CNN personalizada (3 bloques convolucionales)
- Regularización: Dropout, Batch Normalization, L2
- Data Augmentation: Rotación, zoom, traslación, flip, ajustes de color

**Optimización:**
- Adam optimizer
- Learning rate scheduling
- Early stopping
- Model checkpointing

---

## 🎓 Conceptos del Curso Implementados

### ✅ Unidad 1: Introducción a Visión Artificial
- Adquisición de imágenes
- Representación digital
- Espacios de color

### ✅ Unidad 2: Preprocesamiento
- Transformaciones geométricas
- Mejoras de imagen (histograma, contraste)
- Filtrado espacial
- Reducción de ruido

### ✅ Unidad 3: Detección de Bordes
- Operadores de gradiente (Sobel, Prewitt)
- Detector Canny
- Laplaciano de Gaussiana

### ✅ Unidad 4: Segmentación
- Umbralización (simple, adaptativa, Otsu)
- Segmentación basada en regiones (K-means, Watershed)
- Superpixels (SLIC, Felzenszwalb)

### ✅ Unidad 5: Extracción de Características
- Características de textura (GLCM, LBP)
- Características de color
- Características de forma
- Descriptores avanzados (HOG, SIFT, SURF, ORB)

### ✅ Unidad 6: Aprendizaje Profundo
- Redes neuronales convolucionales
- Transfer Learning
- Fine-tuning
- Data augmentation
- Evaluación de modelos

### ✅ Unidad 7: Aplicaciones
- Clasificación de objetos
- Detección en tiempo real
- Sistemas accesibles

---

## 🚧 Limitaciones y Trabajo Futuro

### ⚠️ Limitaciones Actuales

1. **Dataset pequeño:** 361 imágenes total
2. **Desbalanceo severo:** Sprite representa 54% de los datos
3. **Clases con pocas muestras:** Algunas clases con solo 1-3 imágenes en test
4. **Iluminación:** Sensible a condiciones de iluminación extremas
5. **Ángulos:** Mejor performance con productos frontales
6. **Oclusión:** No maneja productos parcialmente ocultos

### 🔮 Mejoras Futuras

#### Corto Plazo
- [ ] Aumentar dataset a 1000+ imágenes por clase
- [ ] Aplicar oversampling (SMOTE) para balanceo
- [ ] Implementar detección de objetos (YOLO, Faster R-CNN)
- [ ] Agregar más data augmentation (mixup, cutout)
- [ ] Fine-tuning de hiperparámetros con Optuna

#### Mediano Plazo
- [ ] Sistema de ranking de confianza multi-modelo
- [ ] Detección de múltiples objetos simultáneos
- [ ] Base de datos para logging de predicciones
- [ ] API REST para integración con apps móviles
- [ ] Dashboard web interactivo

#### Largo Plazo
- [ ] App móvil Android/iOS
- [ ] Integración con bases de datos nutricionales
- [ ] Sistema de recomendaciones personalizadas
- [ ] Soporte multilenguaje (audio en varios idiomas)
- [ ] Detección en estantes de supermercado

---

## 📝 Licencia

Este proyecto es de código abierto bajo la licencia MIT. Consulta el archivo `LICENSE` para más detalles.

---

## 👥 Autores y Contacto

### Desarrolladores

**Nelson Apache Molina**
- GitHub: [@Nelson-Apache](https://github.com/Nelson-Apache)
- Universidad del Quindío - Ingeniería de Sistemas

**Felipe Valencia Londoño**
- Universidad del Quindío - Ingeniería de Sistemas

### Docente

**Ana Maria Tamallo Ocampo**
- Universidad del Quindío
- Facultad de Ingeniería
- Programa: Ingeniería de Sistemas y Computación

---

## 🙏 Agradecimientos

- **Universidad del Quindío** por proporcionar los recursos y formación académica
- **Profesora Ana Maria Tamallo Ocampo** por su guía, enseñanza y acompañamiento en el proyecto
- **Roboflow** por facilitar el dataset de detección de productos
- **Comunidad Open Source** por las herramientas y librerías utilizadas
- **TensorFlow/Keras Team** por el framework de deep learning
- **OpenCV Community** por la biblioteca de visión artificial

---

## 📚 Referencias

1. He, K., et al. (2016). "Deep Residual Learning for Image Recognition". CVPR.
2. Dalal, N., & Triggs, B. (2005). "Histograms of Oriented Gradients for Human Detection". CVPR.
3. Lowe, D. G. (2004). "Distinctive Image Features from Scale-Invariant Keypoints". IJCV.
4. Ojala, T., et al. (2002). "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns".
5. Canny, J. (1986). "A Computational Approach to Edge Detection". IEEE TPAMI.
6. Otsu, N. (1979). "A Threshold Selection Method from Gray-Level Histograms". IEEE SMC.

---

<div align="center">

**⭐ Si este proyecto te fue útil, considera darle una estrella en GitHub ⭐**

[![GitHub stars](https://img.shields.io/github/stars/Nelson-Apache/ClasificacionObjetosTipoBebidaVisionArtificial?style=social)](https://github.com/Nelson-Apache/ClasificacionObjetosTipoBebidaVisionArtificial)

</div>

