"""
Script de Predicción Simple
Usa directamente el código de entrenamiento para cargar el modelo correctamente
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Agregar src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model_pretrained import PretrainedModel
from model_custom import CustomCNN


def predict_image(image_path: str, use_custom: bool = False):
    """
    Realizar predicción en una imagen
    
    Args:
        image_path: Ruta a la imagen
        use_custom: Si True usa CNN personalizada, sino ResNet50
    """
    print("\n" + "="*80)
    print("PREDICCIÓN DE IMAGEN")
    print("="*80)
    
    # Verificar imagen (convertir a ruta absoluta si es relativa)
    if not os.path.isabs(image_path):
        image_path = os.path.abspath(image_path)
    
    if not os.path.exists(image_path):
        print(f"❌ ERROR: Imagen no encontrada: {image_path}")
        return
    
    # Obtener clases del dataset
    dataset_root = "dataset_classification"
    train_dir = os.path.join(dataset_root, 'train')
    
    if not os.path.exists(train_dir):
        print(f"❌ ERROR: Dataset no encontrado en {dataset_root}")
        return
    
    class_names = sorted([d for d in os.listdir(train_dir) 
                         if os.path.isdir(os.path.join(train_dir, d))])
    
    print(f"\n📋 Clases: {class_names}")
    print(f"📊 Total: {len(class_names)} clases")
    
    # Determinar modelo a usar
    if use_custom:
        print("\n🔧 Cargando CNN Personalizada...")
        models_dir = "models"
        model_path = os.path.join(models_dir, "custom_cnn_final.h5")
        
        if not os.path.exists(model_path):
            print(f"❌ Modelo no encontrado: {model_path}")
            print("Ejecute primero: python train_models.py")
            return
        
        # Crear instancia y cargar
        model_obj = CustomCNN(
            input_shape=(224, 224, 3),
            num_classes=len(class_names),
            learning_rate=0.001
        )
        model_obj.build_model()
        
        # Cargar pesos
        try:
            model_obj.model.load_weights(model_path)
            print("✓ Pesos cargados exitosamente")
        except Exception as e:
            print(f"⚠️ Error al cargar pesos: {e}")
            print("Intentando carga completa...")
            from tensorflow import keras
            model_obj.model = keras.models.load_model(model_path, compile=False)
            print("✓ Modelo cargado")
        
        model = model_obj.model
        preprocess_fn = lambda x: x / 255.0  # CNN usa normalización simple
        
    else:
        print("\n🔧 Cargando ResNet50...")
        models_dir = "models"
        model_path = os.path.join(models_dir, "resnet50_final.h5")
        
        if not os.path.exists(model_path):
            # Buscar alternativas
            alternatives = ["resnet50_finetuned.h5", "resnet50_best.h5"]
            for alt in alternatives:
                alt_path = os.path.join(models_dir, alt)
                if os.path.exists(alt_path):
                    model_path = alt_path
                    break
        
        if not os.path.exists(model_path):
            print(f"❌ Modelo no encontrado")
            print("Ejecute primero: python train_models.py")
            return
        
        # Crear instancia del modelo con número de clases
        model_obj = PretrainedModel(
            model_name='resnet50',
            input_shape=(224, 224, 3),
            num_classes=len(class_names),
            learning_rate=0.001
        )
        
        # Construir arquitectura
        model_obj.build_model(freeze_base=False)
        
        # Cargar pesos
        try:
            model_obj.model.load_weights(model_path)
            print("✓ Pesos cargados exitosamente")
        except Exception as e:
            print(f"⚠️ Error al cargar pesos: {e}")
            print("Intentando carga completa...")
            from tensorflow import keras
            model_obj.model = keras.models.load_model(model_path, compile=False)
            print("✓ Modelo cargado")
        
        model = model_obj.model
        preprocess_fn = lambda x: x  # ResNet tiene preprocesamiento incorporado
    
    # Cargar y preprocesar imagen
    print(f"\n📸 Cargando imagen: {os.path.basename(image_path)}")
    image = cv2.imread(image_path)
    
    if image is None:
        print("❌ Error al leer la imagen")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, (224, 224))
    image_preprocessed = preprocess_fn(image_resized)
    image_batch = np.expand_dims(image_preprocessed, axis=0)
    
    # Predicción
    print("🤖 Realizando predicción...")
    predictions = model.predict(image_batch, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_idx]
    
    # Mostrar resultados
    print("\n" + "="*80)
    print("RESULTADOS")
    print("="*80)
    
    predicted_class = class_names[predicted_idx]
    print(f"\n🎯 Predicción: {predicted_class}")
    print(f"📊 Confianza: {confidence*100:.2f}%")
    
    print("\n📈 Top 5 predicciones:")
    top_5 = np.argsort(predictions[0])[-5:][::-1]
    for i, idx in enumerate(top_5, 1):
        print(f"  {i}. {class_names[idx]:.<25} {predictions[0][idx]*100:>6.2f}%")
    
    # Visualización
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Imagen original
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"Predicción: {predicted_class}\nConfianza: {confidence*100:.1f}%", 
                      fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Gráfico de barras
    top_10 = np.argsort(predictions[0])[-10:][::-1]
    y_pos = np.arange(len(top_10))
    probs = [predictions[0][i] for i in top_10]
    labels = [class_names[i] for i in top_10]
    
    colors = ['green' if i == predicted_idx else 'steelblue' for i in top_10]
    axes[1].barh(y_pos, probs, color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel('Probabilidad')
    axes[1].set_title('Top 10 Predicciones')
    axes[1].set_xlim(0, 1)
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    
    # Guardar resultado
    output_path = f"prediction_{os.path.basename(image_path)}"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Resultado guardado: {output_path}")
    
    plt.show()
    
    print("\n" + "="*80)
    print("✓ Predicción completada")
    print("="*80)


def main():
    """Función principal"""
    if len(sys.argv) < 2:
        # Buscar imagen de ejemplo en el test set
        dataset_root = "dataset_classification"
        test_dir = os.path.join(dataset_root, 'test')
        
        if os.path.exists(test_dir):
            # Buscar primera imagen disponible
            for root, dirs, files in os.walk(test_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                        image_path = os.path.join(root, file)
                        print(f"Usando imagen de ejemplo: {image_path}")
                        predict_image(image_path)
                        return
        
        print("Uso: python predict.py <ruta_imagen> [--custom]")
        print("Ejemplo: python predict.py test_image.jpg")
        print("         python predict.py test_image.jpg --custom")
        return
    
    image_path = sys.argv[1]
    use_custom = '--custom' in sys.argv
    
    predict_image(image_path, use_custom)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Proceso interrumpido")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
