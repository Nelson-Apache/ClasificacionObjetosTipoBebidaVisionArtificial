"""
Módulo para Exportar Características a Excel
Procesa el dataset completo extrayendo características básicas y avanzadas,
y guarda los resultados en archivos Excel para análisis posterior
"""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importar extractores de características
import sys
sys.path.append(os.path.dirname(__file__))
from feature_extraction_basic import BasicFeatureExtractor
from feature_extraction_advanced import AdvancedFeatureExtractor


class DatasetFeatureExtractor:
    """
    Extractor de características para todo el dataset
    """
    
    def __init__(self, dataset_root: str, annotations_file: str = '_annotations.csv'):
        """
        Inicializar extractor de dataset
        
        Args:
            dataset_root: Ruta raíz del dataset (e.g., 'Product detection.v1i.tensorflow')
            annotations_file: Nombre del archivo de anotaciones
        """
        self.dataset_root = Path(dataset_root)
        self.annotations_file = annotations_file
        
        # Cargar splits
        self.train_path = self.dataset_root / 'train'
        self.valid_path = self.dataset_root / 'valid'
        self.test_path = self.dataset_root / 'test'
        
        # Cargar anotaciones
        self.train_annotations = self._load_annotations('train')
        self.valid_annotations = self._load_annotations('valid')
        self.test_annotations = self._load_annotations('test')
    
    def _load_annotations(self, split: str) -> pd.DataFrame:
        """
        Cargar anotaciones de un split
        
        Args:
            split: 'train', 'valid' o 'test'
        
        Returns:
            DataFrame con anotaciones
        """
        ann_path = self.dataset_root / split / self.annotations_file
        if ann_path.exists():
            df = pd.read_csv(ann_path)
            # Agrupar por imagen para obtener una fila por imagen
            df_grouped = df.groupby('filename').agg({
                'class': lambda x: list(x),  # Lista de clases en la imagen
                'width': 'first',
                'height': 'first'
            }).reset_index()
            
            # Clase predominante (la más común en la imagen)
            df_grouped['main_class'] = df_grouped['class'].apply(
                lambda x: max(set(x), key=x.count) if x else 'unknown'
            )
            df_grouped['num_objects'] = df_grouped['class'].apply(len)
            
            return df_grouped
        else:
            return pd.DataFrame()
    
    def extract_features_single_image(self, image_path: str, 
                                     include_basic: bool = True,
                                     include_advanced: bool = True) -> dict:
        """
        Extraer características de una sola imagen
        
        Args:
            image_path: Ruta completa a la imagen
            include_basic: Incluir características básicas
            include_advanced: Incluir características avanzadas
        
        Returns:
            Diccionario con todas las características
        """
        features = {}
        
        try:
            if include_basic:
                basic_extractor = BasicFeatureExtractor(image_path)
                basic_features = basic_extractor.extract_all_features()
                # Eliminar histograma LBP para Excel (demasiado grande)
                basic_features.pop('lbp_histogram', None)
                features.update(basic_features)
            
            if include_advanced:
                advanced_extractor = AdvancedFeatureExtractor(image_path)
                advanced_features = advanced_extractor.extract_all_features(include_descriptors=False)
                features.update(advanced_features)
        
        except Exception as e:
            print(f"Error procesando {image_path}: {e}")
            features = {'error': str(e)}
        
        return features
    
    def process_split(self, split: str = 'train', 
                     max_images: int = None,
                     include_basic: bool = True,
                     include_advanced: bool = True) -> pd.DataFrame:
        """
        Procesar un split completo del dataset
        
        Args:
            split: 'train', 'valid' o 'test'
            max_images: Número máximo de imágenes a procesar (None = todas)
            include_basic: Incluir características básicas
            include_advanced: Incluir características avanzadas
        
        Returns:
            DataFrame con características de todas las imágenes
        """
        print(f"\n{'='*60}")
        print(f"Procesando split: {split.upper()}")
        print(f"{'='*60}")
        
        # Obtener anotaciones y ruta
        if split == 'train':
            annotations = self.train_annotations
            images_path = self.train_path
        elif split == 'valid':
            annotations = self.valid_annotations
            images_path = self.valid_path
        elif split == 'test':
            annotations = self.test_annotations
            images_path = self.test_path
        else:
            raise ValueError(f"Split desconocido: {split}")
        
        if annotations.empty:
            print(f"No se encontraron anotaciones para {split}")
            return pd.DataFrame()
        
        # Limitar número de imágenes si se especifica
        if max_images:
            annotations = annotations.head(max_images)
        
        results = []
        
        print(f"Total de imágenes a procesar: {len(annotations)}")
        
        # Procesar cada imagen
        for idx, row in tqdm(annotations.iterrows(), total=len(annotations), 
                            desc=f"Extrayendo características ({split})"):
            filename = row['filename']
            image_path = str(images_path / filename)
            
            if not os.path.exists(image_path):
                print(f"Imagen no encontrada: {image_path}")
                continue
            
            # Extraer características
            features = self.extract_features_single_image(
                image_path, 
                include_basic=include_basic,
                include_advanced=include_advanced
            )
            
            # Agregar metadatos
            result = {
                'filename': filename,
                'split': split,
                'main_class': row['main_class'],
                'num_objects': row['num_objects'],
                'image_width': row['width'],
                'image_height': row['height'],
            }
            result.update(features)
            
            results.append(result)
        
        df = pd.DataFrame(results)
        print(f"✓ Procesadas {len(df)} imágenes de {split}")
        print(f"✓ Total de características extraídas: {len(df.columns) - 6}")  # -6 metadatos
        
        return df
    
    def process_all_splits(self, max_images_per_split: dict = None,
                          include_basic: bool = True,
                          include_advanced: bool = True) -> dict:
        """
        Procesar todos los splits del dataset
        
        Args:
            max_images_per_split: Dict con límites por split, e.g., {'train': 100, 'valid': 50}
            include_basic: Incluir características básicas
            include_advanced: Incluir características avanzadas
        
        Returns:
            Diccionario con DataFrames de cada split
        """
        if max_images_per_split is None:
            max_images_per_split = {}
        
        results = {}
        
        for split in ['train', 'valid', 'test']:
            max_imgs = max_images_per_split.get(split, None)
            df = self.process_split(
                split=split, 
                max_images=max_imgs,
                include_basic=include_basic,
                include_advanced=include_advanced
            )
            results[split] = df
        
        return results
    
    def save_to_excel(self, dataframes: dict, output_dir: str = 'results'):
        """
        Guardar DataFrames a archivos Excel
        
        Args:
            dataframes: Diccionario con DataFrames de cada split
            output_dir: Directorio de salida
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print("Guardando resultados en Excel")
        print(f"{'='*60}")
        
        # Guardar cada split por separado
        for split, df in dataframes.items():
            if not df.empty:
                filename = output_path / f'features_{split}.xlsx'
                print(f"Guardando {split}: {filename}")
                df.to_excel(filename, index=False, engine='openpyxl')
                print(f"  ✓ {len(df)} imágenes, {len(df.columns)} columnas")
        
        # Guardar todos juntos
        all_data = pd.concat([df for df in dataframes.values() if not df.empty], 
                            ignore_index=True)
        if not all_data.empty:
            filename = output_path / 'features_all.xlsx'
            print(f"\nGuardando dataset completo: {filename}")
            all_data.to_excel(filename, index=False, engine='openpyxl')
            print(f"  ✓ {len(all_data)} imágenes totales")
        
        # Guardar resumen estadístico
        self._save_summary(all_data, output_path)
        
        print(f"\n✓ Todos los archivos guardados en: {output_path.absolute()}")
    
    def _save_summary(self, df: pd.DataFrame, output_path: Path):
        """
        Guardar resumen estadístico del dataset
        
        Args:
            df: DataFrame completo
            output_path: Directorio de salida
        """
        if df.empty:
            return
        
        summary = {
            'Dataset Summary': {
                'Total Images': len(df),
                'Total Features': len(df.columns) - 6,
                'Classes': df['main_class'].nunique(),
                'Class Distribution': df['main_class'].value_counts().to_dict()
            }
        }
        
        # Estadísticas por clase
        class_stats = []
        for cls in df['main_class'].unique():
            cls_df = df[df['main_class'] == cls]
            class_stats.append({
                'Class': cls,
                'Count': len(cls_df),
                'Percentage': f"{len(cls_df)/len(df)*100:.2f}%"
            })
        
        summary_df = pd.DataFrame(class_stats)
        
        filename = output_path / 'dataset_summary.xlsx'
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='Class Distribution', index=False)
            
            # Estadísticas descriptivas de características numéricas
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            desc_stats = df[numeric_cols].describe()
            desc_stats.to_excel(writer, sheet_name='Feature Statistics')
        
        print(f"Guardando resumen: {filename}")


def main(dataset_root: str = "Product detection.v1i.tensorflow",
         output_dir: str = "results",
         max_images_per_split: dict = None,
         include_basic: bool = True,
         include_advanced: bool = True):
    """
    Función principal para extraer características y exportar a Excel
    
    Args:
        dataset_root: Ruta raíz del dataset
        output_dir: Directorio de salida
        max_images_per_split: Límites de imágenes por split
        include_basic: Incluir características básicas
        include_advanced: Incluir características avanzadas
    """
    print("\n" + "="*60)
    print("EXTRACCIÓN DE CARACTERÍSTICAS - DATASET DE BEBIDAS")
    print("="*60)
    
    # Crear extractor
    extractor = DatasetFeatureExtractor(dataset_root)
    
    # Procesar todos los splits
    dataframes = extractor.process_all_splits(
        max_images_per_split=max_images_per_split,
        include_basic=include_basic,
        include_advanced=include_advanced
    )
    
    # Guardar a Excel
    extractor.save_to_excel(dataframes, output_dir=output_dir)
    
    print("\n" + "="*60)
    print("PROCESO COMPLETADO")
    print("="*60)


if __name__ == "__main__":
    # Configuración
    DATASET_ROOT = "Product detection.v1i.tensorflow"
    OUTPUT_DIR = "results"
    
    # Para prueba rápida, limitar imágenes:
    # MAX_IMAGES = {'train': 50, 'valid': 20, 'test': 20}
    
    # Para procesamiento completo:
    MAX_IMAGES = None
    
    # Ejecutar
    main(
        dataset_root=DATASET_ROOT,
        output_dir=OUTPUT_DIR,
        max_images_per_split=MAX_IMAGES,
        include_basic=True,
        include_advanced=True
    )
