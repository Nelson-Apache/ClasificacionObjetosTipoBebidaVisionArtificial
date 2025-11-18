"""
Script de Prueba Rápida
Prueba el mejor modelo entrenado con una imagen de ejemplo
"""

import os
import numpy as np
import cv2
from tensorflow import keras
import matplotlib.pyplot as plt


def test_model(model_path: str, test_image_path: str = None):
    """
    Probar el modelo entrenado con una imagen
    
    Args:
        model_path: Ruta al modelo .h5
        test_image_path: Ruta a imagen de prueba (opcional)
    """
    print("\n" + "="*80)
    print("PRUEBA RÁPIDA DEL MODELO")
    print("="*80)
    
    # Cargar modelo
    if not os.path.exists(model_path):
        print(f"❌ ERROR: No se encontró el modelo en '{model_path}'")
        print("\nPor favor, primero entrene el modelo ejecutando:")
        print("  python train_models.py")
        return
    
    print(f"\n📦 Cargando modelo: {model_path}")
    model = keras.models.load_model(model_path)
    print("✓ Modelo cargado exitosamente")
    
    # Obtener clases del dataset
    dataset_root = "dataset_classification"
    if os.path.exists(os.path.join(dataset_root, 'train')):
        class_names = sorted([d for d in os.listdir(os.path.join(dataset_root, 'train')) 
                             if os.path.isdir(os.path.join(dataset_root, 'train', d))])
        print(f"\n📋 Clases detectadas: {len(class_names)}")
        for i, cls in enumerate(class_names):
            print(f"  {i}. {cls}")
    else:
        print("⚠️  No se encontró el dataset")
        class_names = []
    
    # Si no se proporciona imagen, usar una del test set
    if test_image_path is None:
        test_dir = os.path.join(dataset_root, 'test')
        if os.path.exists(test_dir) and class_names:
            # Buscar primera imagen disponible
            for cls in class_names:
                cls_dir = os.path.join(test_dir, cls)
                if os.path.exists(cls_dir):
                    images = [f for f in os.listdir(cls_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                    if images:
                        test_image_path = os.path.join(cls_dir, images[0])
                        print(f"\n📸 Usando imagen de ejemplo: {test_image_path}")
                        print(f"   Clase real: {cls}")
                        break
    
    if test_image_path is None or not os.path.exists(test_image_path):
        print("\n⚠️  No se encontró imagen de prueba")
        print("Especifique una ruta de imagen como argumento")
        return
    
    # Cargar y preprocesar imagen
    print(f"\n🔍 Procesando imagen...")
    image = cv2.imread(test_image_path)
    if image is None:
        print(f"❌ ERROR: No se pudo leer la imagen '{test_image_path}'")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Redimensionar a tamaño esperado por el modelo
    input_size = (224, 224)
    image_resized = cv2.resize(image_rgb, input_size)
    image_normalized = image_resized / 255.0
    image_batch = np.expand_dims(image_normalized, axis=0)
    
    # Realizar predicción
    print("🤖 Realizando predicción...")
    predictions = model.predict(image_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    # Mostrar resultados
    print("\n" + "="*80)
    print("RESULTADO DE LA PREDICCIÓN")
    print("="*80)
    
    if class_names:
        predicted_class = class_names[predicted_class_idx]
        print(f"\n🎯 Clase predicha: {predicted_class}")
        print(f"📊 Confianza: {confidence*100:.2f}%")
        
        print("\n📈 Top 3 predicciones:")
        top_indices = np.argsort(predictions[0])[-3:][::-1]
        for i, idx in enumerate(top_indices, 1):
            print(f"  {i}. {class_names[idx]:.<30} {predictions[0][idx]*100:>6.2f}%")
    else:
        print(f"\n🎯 Índice de clase predicho: {predicted_class_idx}")
        print(f"📊 Confianza: {confidence*100:.2f}%")
    
    # Visualizar
    plt.figure(figsize=(10, 5))
    
    # Imagen original
    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title(f"Imagen Original\n{os.path.basename(test_image_path)}")
    plt.axis('off')
    
    # Gráfica de predicciones
    plt.subplot(1, 2, 2)
    if class_names and len(class_names) <= 10:
        y_pos = np.arange(len(class_names))
        plt.barh(y_pos, predictions[0])
        plt.yticks(y_pos, class_names)
        plt.xlabel('Confianza')
        plt.title('Predicciones del Modelo')
        plt.xlim(0, 1)
        
        # Destacar predicción principal
        plt.barh(predicted_class_idx, predictions[0][predicted_class_idx], color='green')
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*80)
    print("✓ Prueba completada")
    print("="*80)


def main():
    """Función principal"""
    import sys
    
    # Determinar mejor modelo
    models_dir = "models"
    model_path = os.path.join(models_dir, "resnet50_final.h5")
    
    # Verificar si existe el modelo alternativo
    if not os.path.exists(model_path):
        alt_path = os.path.join(models_dir, "custom_cnn_final.h5")
        if os.path.exists(alt_path):
            model_path = alt_path
    
    # Obtener ruta de imagen si se proporciona
    test_image = sys.argv[1] if len(sys.argv) > 1 else None
    
    test_model(model_path, test_image)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Prueba interrumpida por el usuario")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
