"""
Script mejorado para cargar y probar modelos
Reconstruye la arquitectura y carga los pesos
"""

import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


def build_resnet50_model(num_classes=10, input_shape=(224, 224, 3)):
    """Reconstruir arquitectura ResNet50"""
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights=None,  # Cargaremos los pesos después
        input_shape=input_shape
    )
    
    inputs = keras.Input(shape=input_shape)
    x = tf.keras.applications.resnet50.preprocess_input(inputs)
    
    # Guardar referencia al modelo base
    x = base_model(x, training=False)
    
    # Capas de clasificación personalizadas
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    return model


def build_custom_cnn_model(num_classes=10, input_shape=(224, 224, 3)):
    """Reconstruir arquitectura CNN personalizada"""
    model = keras.Sequential([
        # Input
        keras.Input(shape=input_shape),
        
        # Rescaling
        layers.Rescaling(1./255),
        
        # Block 1
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def load_model_safe(model_path, num_classes=10):
    """Cargar modelo de forma segura"""
    print(f"📦 Cargando modelo: {model_path}")
    
    # Determinar tipo de modelo por el nombre
    if 'resnet50' in model_path.lower():
        print("🔧 Reconstruyendo arquitectura ResNet50...")
        model = build_resnet50_model(num_classes)
    elif 'custom' in model_path.lower():
        print("🔧 Reconstruyendo arquitectura CNN Personalizada...")
        model = build_custom_cnn_model(num_classes)
    else:
        print("⚠️  Tipo de modelo desconocido, intentando carga directa...")
        try:
            return keras.models.load_model(model_path, compile=False)
        except Exception as e:
            print(f"❌ Error al cargar: {e}")
            return None
    
    # Cargar pesos
    try:
        model.load_weights(model_path)
        print("✓ Pesos cargados exitosamente")
        return model
    except Exception as e:
        print(f"❌ Error al cargar pesos: {e}")
        print("Intentando carga alternativa...")
        try:
            return keras.models.load_model(model_path, compile=False)
        except:
            return None


def test_model(model_path: str, test_image_path: str = None):
    """Probar el modelo entrenado"""
    print("\n" + "="*80)
    print("PRUEBA RÁPIDA DEL MODELO")
    print("="*80)
    
    if not os.path.exists(model_path):
        print(f"❌ ERROR: No se encontró el modelo en '{model_path}'")
        return
    
    # Obtener clases
    dataset_root = "dataset_classification"
    if os.path.exists(os.path.join(dataset_root, 'train')):
        class_names = sorted([d for d in os.listdir(os.path.join(dataset_root, 'train')) 
                             if os.path.isdir(os.path.join(dataset_root, 'train', d))])
        num_classes = len(class_names)
        print(f"\n📋 Clases detectadas: {num_classes}")
        for i, cls in enumerate(class_names):
            print(f"  {i}. {cls}")
    else:
        print("⚠️  No se encontró el dataset, usando 10 clases por defecto")
        class_names = []
        num_classes = 10
    
    # Cargar modelo
    model = load_model_safe(model_path, num_classes)
    if model is None:
        print("❌ No se pudo cargar el modelo")
        return
    
    # Si no hay imagen de prueba, buscar una
    if test_image_path is None:
        test_dir = os.path.join(dataset_root, 'test')
        if os.path.exists(test_dir) and class_names:
            for cls in class_names:
                cls_dir = os.path.join(test_dir, cls)
                if os.path.exists(cls_dir):
                    images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                    if images:
                        test_image_path = os.path.join(cls_dir, images[0])
                        print(f"\n📸 Usando imagen de ejemplo: {os.path.basename(test_image_path)}")
                        print(f"   Clase real: {cls}")
                        break
    
    if test_image_path is None or not os.path.exists(test_image_path):
        print("\n⚠️  No se encontró imagen de prueba")
        return
    
    # Cargar imagen
    print(f"\n🔍 Procesando imagen...")
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"❌ ERROR: No se pudo leer la imagen")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (224, 224))
    
    # Preprocesar según el tipo de modelo
    if 'resnet50' in model_path.lower():
        # ResNet usa su propio preprocesamiento
        image_normalized = image_resized  # El preprocesamiento está en el modelo
    else:
        # CNN personalizada usa rescaling 0-1
        image_normalized = image_resized / 255.0
    
    image_batch = np.expand_dims(image_normalized, axis=0)
    
    # Predicción
    print("🤖 Realizando predicción...")
    predictions = model.predict(image_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    # Resultados
    print("\n" + "="*80)
    print("RESULTADO DE LA PREDICCIÓN")
    print("="*80)
    
    if class_names:
        predicted_class = class_names[predicted_class_idx]
        print(f"\n🎯 Clase predicha: {predicted_class}")
        print(f"📊 Confianza: {confidence*100:.2f}%")
        
        print("\n📈 Top 5 predicciones:")
        top_indices = np.argsort(predictions[0])[-5:][::-1]
        for i, idx in enumerate(top_indices, 1):
            if idx < len(class_names):
                print(f"  {i}. {class_names[idx]:.<30} {predictions[0][idx]*100:>6.2f}%")
    else:
        print(f"\n🎯 Índice de clase: {predicted_class_idx}")
        print(f"📊 Confianza: {confidence*100:.2f}%")
    
    print("\n" + "="*80)
    print("✓ Prueba completada")
    print("="*80)


def main():
    """Función principal"""
    models_dir = "models"
    
    # Usar ResNet50 como modelo principal
    model_path = os.path.join(models_dir, "resnet50_final.h5")
    
    if not os.path.exists(model_path):
        # Buscar alternativa
        alternatives = [
            "resnet50_finetuned.h5",
            "resnet50_best.h5",
            "custom_cnn_final.h5"
        ]
        for alt in alternatives:
            alt_path = os.path.join(models_dir, alt)
            if os.path.exists(alt_path):
                model_path = alt_path
                break
    
    test_image = sys.argv[1] if len(sys.argv) > 1 else None
    test_model(model_path, test_image)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Prueba interrumpida")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
