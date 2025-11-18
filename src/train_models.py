"""
Script Principal de Entrenamiento
Entrena ambos modelos (preentrenado y desde cero) y los compara
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model_pretrained import PretrainedModel
from src.model_custom import CustomCNN
from src.evaluation import compare_two_models


def main():
    """
    Pipeline completo de entrenamiento y evaluación
    """
    print("\n" + "="*80)
    print("SISTEMA DE CLASIFICACIÓN DE BEBIDAS - VISIÓN ARTIFICIAL")
    print("="*80)
    print("\nUniversidad del Quindío")
    print("Ingeniería de Sistemas y Computación")
    print("Proyecto Final - Visión Artificial\n")
    print("="*80)
    
    # Configuración
    DATASET_ROOT = "dataset_classification"  # Dataset reorganizado por clases
    MODELS_DIR = "models"
    RESULTS_DIR = "results"
    BATCH_SIZE = 32
    EPOCHS_PRETRAINED = 50
    EPOCHS_CUSTOM = 100
    INPUT_SHAPE = (224, 224, 3)
    
    # Verificar que existe el dataset
    if not os.path.exists(DATASET_ROOT):
        print(f"❌ ERROR: No se encontró el dataset en '{DATASET_ROOT}'")
        print("Por favor, asegúrese de que la carpeta del dataset existe")
        return
    
    # ========================================================================
    # FASE 1: MODELO PREENTRENADO (Transfer Learning)
    # ========================================================================
    
    print("\n" + "="*80)
    print("FASE 1: ENTRENAMIENTO CON MODELO PREENTRENADO (ResNet50)")
    print("="*80)
    
    # Crear modelo preentrenado
    pretrained_model = PretrainedModel(
        model_name='resnet50',
        input_shape=INPUT_SHAPE,
        learning_rate=0.001
    )
    
    # Crear generadores de datos
    train_gen, valid_gen, test_gen = pretrained_model.create_data_generators(
        dataset_root=DATASET_ROOT,
        batch_size=BATCH_SIZE,
        augmentation=True
    )
    
    # Construir modelo
    pretrained_model.build_model(freeze_base=True)
    
    # Entrenar
    print("\n>>> Entrenando con capas base congeladas...")
    pretrained_model.train(
        train_gen, valid_gen,
        epochs=EPOCHS_PRETRAINED,
        model_save_path=MODELS_DIR
    )
    
    # Fine-tuning (opcional)
    print("\n>>> Aplicando fine-tuning...")
    pretrained_model.fine_tune(
        train_gen, valid_gen,
        unfreeze_layers=50,
        epochs=20,
        learning_rate=1e-5,
        model_save_path=MODELS_DIR
    )
    
    # Evaluar
    print("\n>>> Evaluando modelo preentrenado...")
    pretrained_metrics = pretrained_model.evaluate(test_gen)
    pretrained_results = pretrained_model.predict_and_report(test_gen, RESULTS_DIR)
    
    # Guardar modelo final
    pretrained_model.save_model(os.path.join(MODELS_DIR, 'resnet50_final.h5'))
    
    # ========================================================================
    # FASE 2: MODELO CNN PERSONALIZADO (Desde Cero)
    # ========================================================================
    
    print("\n" + "="*80)
    print("FASE 2: ENTRENAMIENTO CON CNN PERSONALIZADA (Desde Cero)")
    print("="*80)
    
    # Crear modelo personalizado
    custom_model = CustomCNN(
        input_shape=INPUT_SHAPE,
        num_classes=len(pretrained_model.class_names),
        learning_rate=0.001
    )
    
    # Crear generadores (reutilizar mismos parámetros)
    train_gen2, valid_gen2, test_gen2 = custom_model.create_data_generators(
        dataset_root=DATASET_ROOT,
        batch_size=BATCH_SIZE,
        augmentation=True
    )
    
    # Construir modelo
    custom_model.build_model(architecture='standard')
    
    # Entrenar
    print("\n>>> Entrenando CNN desde cero...")
    custom_model.train(
        train_gen2, valid_gen2,
        epochs=EPOCHS_CUSTOM,
        model_save_path=MODELS_DIR
    )
    
    # Evaluar
    print("\n>>> Evaluando CNN personalizada...")
    custom_metrics = custom_model.evaluate(test_gen2)
    custom_results = custom_model.predict_and_report(test_gen2, RESULTS_DIR)
    
    # Guardar modelo final
    custom_model.save_model(os.path.join(MODELS_DIR, 'custom_cnn_final.h5'))
    
    # ========================================================================
    # FASE 3: COMPARACIÓN DE MODELOS
    # ========================================================================
    
    print("\n" + "="*80)
    print("FASE 3: COMPARACIÓN DE MODELOS")
    print("="*80)
    
    compare_two_models(
        model1_name="ResNet50 (Preentrenado)",
        model1_metrics=pretrained_metrics,
        model1_report=pretrained_results['report'],
        model1_cm=pretrained_results['confusion_matrix'],
        model2_name="CNN Personalizada",
        model2_metrics=custom_metrics,
        model2_report=custom_results['report'],
        model2_cm=custom_results['confusion_matrix'],
        class_names=pretrained_model.class_names,
        save_path=RESULTS_DIR
    )
    
    # ========================================================================
    # RESUMEN FINAL
    # ========================================================================
    
    print("\n" + "="*80)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*80)
    
    print("\n📊 RESULTADOS FINALES:\n")
    
    print("ResNet50 (Preentrenado):")
    for metric, value in pretrained_metrics.items():
        print(f"  - {metric:.<40} {value:.4f}")
    
    print("\nCNN Personalizada:")
    for metric, value in custom_metrics.items():
        print(f"  - {metric:.<40} {value:.4f}")
    
    # Determinar mejor modelo (usando compile_metrics que es accuracy)
    pretrained_acc = pretrained_metrics.get('compile_metrics', pretrained_metrics.get('accuracy', 0))
    custom_acc = custom_metrics.get('compile_metrics', custom_metrics.get('accuracy', 0))
    
    print("\n🏆 MEJOR MODELO:")
    if pretrained_acc > custom_acc:
        print(f"  ResNet50 (Preentrenado) - Accuracy: {pretrained_acc:.4f}")
        best_model_path = os.path.join(MODELS_DIR, 'resnet50_final.h5')
        print(f"  Ventaja: {(pretrained_acc - custom_acc)*100:.2f}% sobre CNN Personalizada")
    else:
        print(f"  CNN Personalizada - Accuracy: {custom_acc:.4f}")
        best_model_path = os.path.join(MODELS_DIR, 'custom_cnn_final.h5')
        print(f"  Ventaja: {(custom_acc - pretrained_acc)*100:.2f}% sobre ResNet50")
    
    print(f"\n📁 ARCHIVOS GENERADOS:")
    print(f"  - Modelos guardados en: {MODELS_DIR}/")
    print(f"  - Resultados guardados en: {RESULTS_DIR}/")
    print(f"  - Mejor modelo: {best_model_path}")
    
    print("\n💡 PRÓXIMOS PASOS:")
    print("  1. Revisar gráficas de entrenamiento en 'results/'")
    print("  2. Analizar matrices de confusión")
    print("  3. Ejecutar detección en tiempo real:")
    print(f"     python src/real_time_detection.py")
    
    print("\n" + "="*80)
    print("¡Gracias por usar el sistema!")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Entrenamiento interrumpido por el usuario")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
