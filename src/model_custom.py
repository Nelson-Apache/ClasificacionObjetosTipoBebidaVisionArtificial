"""
Modelo CNN Personalizado Entrenado Desde Cero
Implementa arquitectura CNN personalizada según el marco teórico
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix


class CustomCNN:
    """
    Red Neuronal Convolucional personalizada entrenada desde cero
    """
    
    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = None,
                 learning_rate: float = 0.001):
        """
        Inicializar CNN personalizada
        
        Args:
            input_shape: Forma de entrada (height, width, channels)
            num_classes: Número de clases
            learning_rate: Tasa de aprendizaje
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        self.class_names = None
    
    def build_model(self, architecture: str = 'standard') -> keras.Model:
        """
        Construir arquitectura CNN personalizada según el marco teórico
        
        Arquitectura incluye:
        - Capas convolucionales para extracción de características
        - Pooling para reducción de dimensionalidad
        - Dropout para regularización
        - Capas densas para clasificación final
        
        Args:
            architecture: 'standard', 'deep', 'lightweight'
        
        Returns:
            Modelo compilado
        """
        print(f"\nConstruyendo CNN personalizada ({architecture})...")
        
        model = keras.Sequential(name=f'Custom_CNN_{architecture}')
        
        if architecture == 'standard':
            # Bloque Convolucional 1
            model.add(layers.Conv2D(32, (3, 3), activation='relu', 
                                   input_shape=self.input_shape, padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Dropout(0.25))
            
            # Bloque Convolucional 2
            model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Dropout(0.25))
            
            # Bloque Convolucional 3
            model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
            model.add(layers.BatchNormalization())
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Dropout(0.25))
            
            # Clasificador
            model.add(layers.Flatten())
            model.add(layers.Dense(512, activation='relu'))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(0.5))
            model.add(layers.Dense(256, activation='relu'))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(0.5))
            model.add(layers.Dense(self.num_classes, activation='softmax'))
        
        elif architecture == 'deep':
            # Arquitectura más profunda
            for filters in [32, 64, 128, 256]:
                model.add(layers.Conv2D(filters, (3, 3), activation='relu', 
                                       padding='same', 
                                       input_shape=self.input_shape if filters == 32 else None))
                model.add(layers.BatchNormalization())
                model.add(layers.Conv2D(filters, (3, 3), activation='relu', padding='same'))
                model.add(layers.BatchNormalization())
                model.add(layers.MaxPooling2D((2, 2)))
                model.add(layers.Dropout(0.3))
            
            model.add(layers.GlobalAveragePooling2D())
            model.add(layers.Dense(512, activation='relu'))
            model.add(layers.Dropout(0.5))
            model.add(layers.Dense(self.num_classes, activation='softmax'))
        
        elif architecture == 'lightweight':
            # Arquitectura ligera para entrenamiento rápido
            model.add(layers.Conv2D(16, (3, 3), activation='relu', 
                                   input_shape=self.input_shape, padding='same'))
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
            model.add(layers.MaxPooling2D((2, 2)))
            model.add(layers.Flatten())
            model.add(layers.Dense(128, activation='relu'))
            model.add(layers.Dropout(0.5))
            model.add(layers.Dense(self.num_classes, activation='softmax'))
        
        # Compilar modelo
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy',
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        
        print(f"✓ Modelo construido")
        print(f"✓ Total de parámetros: {model.count_params():,}")
        print(f"✓ Parámetros entrenables: {model.count_params():,}")
        
        return model
    
    def create_data_generators(self, dataset_root: str, 
                               batch_size: int = 32,
                               augmentation: bool = True) -> Tuple:
        """Crear generadores de datos (igual que en PretrainedModel)"""
        if augmentation:
            train_datagen = ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
        else:
            train_datagen = ImageDataGenerator(rescale=1./255)
        
        valid_test_datagen = ImageDataGenerator(rescale=1./255)
        
        train_generator = train_datagen.flow_from_directory(
            os.path.join(dataset_root, 'train'),
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        valid_generator = valid_test_datagen.flow_from_directory(
            os.path.join(dataset_root, 'valid'),
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        test_generator = valid_test_datagen.flow_from_directory(
            os.path.join(dataset_root, 'test'),
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        self.class_names = list(train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)
        
        print(f"\n✓ Generadores creados:")
        print(f"  - Train: {train_generator.samples} imágenes")
        print(f"  - Valid: {valid_generator.samples} imágenes")
        print(f"  - Test: {test_generator.samples} imágenes")
        print(f"  - Clases: {self.class_names}")
        
        return train_generator, valid_generator, test_generator
    
    def train(self, train_generator, valid_generator,
             epochs: int = 100,
             model_save_path: str = 'models') -> keras.callbacks.History:
        """Entrenar modelo desde cero"""
        if self.model is None:
            raise ValueError("Debe construir el modelo primero")
        
        Path(model_save_path).mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = os.path.join(model_save_path, 'custom_cnn_best.h5')
        callbacks_list = [
            ModelCheckpoint(checkpoint_path, monitor='val_accuracy',
                          save_best_only=True, mode='max', verbose=1),
            EarlyStopping(monitor='val_loss', patience=15,
                        restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                            patience=7, min_lr=1e-7, verbose=1)
        ]
        
        print(f"\n{'='*60}")
        print("INICIANDO ENTRENAMIENTO - CNN PERSONALIZADA")
        print(f"{'='*60}")
        
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=valid_generator,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print(f"\n✓ Entrenamiento completado")
        return self.history
    
    def evaluate(self, test_generator) -> dict:
        """Evaluar modelo"""
        print(f"\n{'='*60}")
        print("EVALUACIÓN EN TEST SET - CNN PERSONALIZADA")
        print(f"{'='*60}")
        
        results = self.model.evaluate(test_generator, verbose=1)
        metrics = dict(zip(self.model.metrics_names, results))
        
        print("\n✓ Métricas en Test:")
        for metric, value in metrics.items():
            print(f"  - {metric}: {value:.4f}")
        
        return metrics
    
    def predict_and_report(self, test_generator, save_path: str = 'results') -> dict:
        """Generar predicciones y reportes"""
        predictions = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_generator.classes
        
        # Obtener clases únicas presentes en test (puede ser subconjunto)
        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        target_names_filtered = [self.class_names[i] for i in unique_labels]
        
        report = classification_report(y_true, y_pred, 
                                      labels=unique_labels,
                                      target_names=target_names_filtered,
                                      output_dict=True,
                                      zero_division=0)
        
        print("\n" + "="*60)
        print("REPORTE DE CLASIFICACIÓN - CNN PERSONALIZADA")
        print("="*60)
        print(f"Clases presentes en test: {len(unique_labels)}/{len(self.class_names)}")
        print(f"Clases: {target_names_filtered}")
        print("="*60)
        print(classification_report(y_true, y_pred, 
                                   labels=unique_labels,
                                   target_names=target_names_filtered,
                                   zero_division=0))
        
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        report_df = pd.DataFrame(report).transpose()
        report_path = Path(save_path) / 'custom_cnn_classification_report.csv'
        report_df.to_csv(report_path)
        
        self._plot_confusion_matrix(cm, target_names_filtered, save_path)
        
        if self.history:
            self._plot_training_history(save_path)
        
        return {
            'predictions': predictions,
            'y_pred': y_pred,
            'y_true': y_true,
            'report': report,
            'confusion_matrix': cm
        }
    
    def _plot_confusion_matrix(self, cm, class_names, save_path):
        """Plot matriz de confusión"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Matriz de Confusión - CNN Personalizada')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        save_file = Path(save_path) / 'custom_cnn_confusion_matrix.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Matriz de confusión guardada: {save_file}")
    
    def _plot_training_history(self, save_path):
        """Plot curvas de entrenamiento"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Train')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
            axes[1, 0].set_title('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Train')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
            axes[1, 1].set_title('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.suptitle('Training History - CNN Personalizada')
        plt.tight_layout()
        
        save_file = Path(save_path) / 'custom_cnn_training_history.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Historia guardada: {save_file}")
    
    def save_model(self, filepath: str):
        """Guardar modelo"""
        self.model.save(filepath)
        print(f"✓ Modelo guardado: {filepath}")
    
    def load_model(self, filepath: str):
        """Cargar modelo"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Modelo cargado: {filepath}")


if __name__ == "__main__":
    print("Este módulo debe ser importado")
