"""
Script para reorganizar el dataset de detección de objetos a clasificación
Crea estructura de carpetas: dataset_classification/train/clase/imagen.jpg
"""

import os
import shutil
import pandas as pd
from pathlib import Path
from collections import defaultdict


def prepare_classification_dataset():
    """
    Reorganiza el dataset desde formato de detección (con CSV) 
    a formato de clasificación (carpetas por clase)
    """
    print("\n" + "="*80)
    print("PREPARACIÓN DEL DATASET PARA CLASIFICACIÓN")
    print("="*80)
    
    # Rutas
    source_root = "Product detection.v1i.tensorflow"
    target_root = "dataset_classification"
    
    splits = ['train', 'valid', 'test']
    
    # Verificar que existe el dataset original
    if not os.path.exists(source_root):
        print(f"❌ ERROR: No se encontró el dataset en '{source_root}'")
        return
    
    # Crear carpeta de destino
    if os.path.exists(target_root):
        print(f"⚠️  La carpeta '{target_root}' ya existe.")
        response = input("¿Desea recrearla? (s/n): ")
        if response.lower() == 's':
            shutil.rmtree(target_root)
        else:
            print("❌ Operación cancelada")
            return
    
    print(f"\n📁 Creando estructura de carpetas en '{target_root}'...")
    
    # Obtener todas las clases únicas
    all_classes = set()
    for split in splits:
        csv_path = os.path.join(source_root, split, '_annotations.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            all_classes.update(df['class'].unique())
    
    print(f"✓ Clases encontradas: {sorted(all_classes)}")
    
    # Crear estructura de carpetas
    for split in splits:
        for class_name in all_classes:
            class_dir = os.path.join(target_root, split, class_name)
            os.makedirs(class_dir, exist_ok=True)
    
    # Procesar cada split
    total_images = 0
    stats = defaultdict(lambda: defaultdict(int))
    
    for split in splits:
        print(f"\n📊 Procesando split: {split}...")
        
        # Leer CSV de anotaciones
        csv_path = os.path.join(source_root, split, '_annotations.csv')
        if not os.path.exists(csv_path):
            print(f"   ⚠️  No se encontró {csv_path}")
            continue
        
        df = pd.read_csv(csv_path)
        
        # Agrupar por imagen (cada imagen puede tener múltiples anotaciones/objetos)
        # Tomaremos la clase más frecuente por imagen
        image_classes = {}
        for filename in df['filename'].unique():
            image_rows = df[df['filename'] == filename]
            # Clase más común en esa imagen
            most_common_class = image_rows['class'].mode()[0]
            image_classes[filename] = most_common_class
        
        # Copiar imágenes a carpetas por clase
        source_dir = os.path.join(source_root, split)
        
        for filename, class_name in image_classes.items():
            source_path = os.path.join(source_dir, filename)
            target_path = os.path.join(target_root, split, class_name, filename)
            
            if os.path.exists(source_path):
                shutil.copy2(source_path, target_path)
                stats[split][class_name] += 1
                total_images += 1
            else:
                print(f"   ⚠️  Imagen no encontrada: {source_path}")
    
    # Resumen
    print("\n" + "="*80)
    print("RESUMEN DE DATASET REORGANIZADO")
    print("="*80)
    
    for split in splits:
        print(f"\n{split.upper()}:")
        split_total = 0
        for class_name in sorted(all_classes):
            count = stats[split][class_name]
            split_total += count
            print(f"  - {class_name:.<20} {count:>4} imágenes")
        print(f"  {'TOTAL':.<20} {split_total:>4} imágenes")
    
    print(f"\n✓ Total de imágenes procesadas: {total_images}")
    print(f"✓ Dataset reorganizado en: {target_root}/")
    
    # Verificar estructura
    print("\n📁 Estructura creada:")
    for split in splits:
        split_path = os.path.join(target_root, split)
        if os.path.exists(split_path):
            classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
            print(f"  {split}/ -> {len(classes)} clases: {classes}")
    
    print("\n" + "="*80)
    print("✓ ¡Dataset preparado exitosamente!")
    print("="*80)
    print("\nPróximos pasos:")
    print("1. Ejecutar: python train_models.py")
    print("   (Asegúrese de actualizar DATASET_ROOT = 'dataset_classification')")
    print("\n")


if __name__ == "__main__":
    try:
        prepare_classification_dataset()
    except KeyboardInterrupt:
        print("\n\n⚠️  Proceso interrumpido por el usuario")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
