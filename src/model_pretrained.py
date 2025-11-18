"""
Modelo Preentrenado con Transfer Learning
Implementa clasificación usando modelos preentrenados (ResNet50, MobileNetV2, VGG16)
con fine-tuning para el dataset de bebidas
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
from tensorflow.keras.applications import ResNet50, MobileNetV2, VGG16, EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# Configurar GPU si está disponible
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    print(f"GPU disponible: {physical_devices[0]}")
else:
    print("Usando CPU")


class PretrainedModel:
    """
    Clasificador usando modelos preentrenados con transfer learning
    """
    
    def __init__(self, model_name: str = 'resnet50', 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = None,
                 learning_rate: float = 0.001):
        """
        Inicializar modelo preentrenado
        
        Args:
            model_name: 'resnet50', 'mobilenetv2', 'vgg16', 'efficientnetb0'
            input_shape: Forma de entrada (height, width, channels)
            num_classes: Número de clases a clasificar
            learning_rate: Tasa de aprendizaje inicial
        """
        self.model_name = model_name.lower()
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        self.class_names = None
    
    def build_model(self, freeze_base: bool = True) -> keras.Model:
        """
        Construir modelo con transfer learning
        
        Args:
            freeze_base: Si True, congela las capas base del modelo preentrenado
        
        Returns:
            Modelo compilado
        """
        print(f"\nConstruyendo modelo basado en {self.model_name.upper()}...")
        
        # Cargar modelo base preentrenado
        if self.model_name == 'resnet50':
            base_model = ResNet50(weights='imagenet', include_top=False, 
                                 input_shape=self.input_shape)
        elif self.model_name == 'mobilenetv2':
            base_model = MobileNetV2(weights='imagenet', include_top=False,
                                    input_shape=self.input_shape)
        elif self.model_name == 'vgg16':
            base_model = VGG16(weights='imagenet', include_top=False,
                              input_shape=self.input_shape)
        elif self.model_name == 'efficientnetb0':
            base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                       input_shape=self.input_shape)
        else:
            raise ValueError(f"Modelo no soportado: {self.model_name}")
        
        # Congelar capas base si se especifica
        base_model.trainable = not freeze_base
        
        # Construir modelo completo
        inputs = keras.Input(shape=self.input_shape)
        
        # Preprocesamiento específico del modelo
        if self.model_name == 'resnet50':
            x = tf.keras.applications.resnet50.preprocess_input(inputs)
        elif self.model_name == 'mobilenetv2':
            x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        elif self.model_name == 'vgg16':
            x = tf.keras.applications.vgg16.preprocess_input(inputs)
        elif self.model_name == 'efficientnetb0':
            x = tf.keras.applications.efficientnet.preprocess_input(inputs)
        
        # Modelo base (guardar referencia para fine-tuning)
        self.base_model = base_model
        x = base_model(x, training=False)
        
        # Capas de clasificación personalizadas
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs)
        
        # Compilar modelo
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        
        print(f"✓ Modelo construido con {base_model.count_params():,} parámetros base")
        print(f"✓ Total de parámetros: {model.count_params():,}")
        print(f"✓ Parámetros entrenables: {np.sum([keras.backend.count_params(w) for w in model.trainable_weights]):,}")
        
        return model
    
    def create_data_generators(self, dataset_root: str, 
                               batch_size: int = 32,
                               augmentation: bool = True) -> Tuple:
        """
        Crear generadores de datos para entrenamiento y validación
        
        Args:
            dataset_root: Ruta raíz del dataset
            batch_size: Tamaño del batch
            augmentation: Aplicar data augmentation al conjunto de entrenamiento
        
        Returns:
            Tupla (train_generator, valid_generator, test_generator)
        """
        # Data augmentation para entrenamiento
        if augmentation:
            train_datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
        else:
            train_datagen = ImageDataGenerator()
        
        # Sin augmentation para validación y test
        valid_test_datagen = ImageDataGenerator()
        
        # Crear generadores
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
             epochs: int = 50, 
             model_save_path: str = 'models',
             callbacks_list: List = None) -> keras.callbacks.History:
        """
        Entrenar modelo
        
        Args:
            train_generator: Generador de datos de entrenamiento
            valid_generator: Generador de datos de validación
            epochs: Número de épocas
            model_save_path: Directorio para guardar modelos
            callbacks_list: Lista de callbacks personalizados
        
        Returns:
            Historia del entrenamiento
        """
        if self.model is None:
            raise ValueError("Debe construir el modelo primero con build_model()")
        
        # Crear directorio para modelos
        Path(model_save_path).mkdir(parents=True, exist_ok=True)
        
        # Callbacks por defecto
        if callbacks_list is None:
            checkpoint_path_h5 = os.path.join(model_save_path, 
                                          f'{self.model_name}_best.h5')
            checkpoint_path_keras = os.path.join(model_save_path, 
                                          f'{self.model_name}_best.keras')
            callbacks_list = [
                ModelCheckpoint(
                    checkpoint_path_keras,  # Usar formato .keras
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                )
            ]
        
        print(f"\n{'='*60}")
        print(f"INICIANDO ENTRENAMIENTO - {self.model_name.upper()}")
        print(f"{'='*60}")
        
        # Entrenar
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=valid_generator,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print(f"\n✓ Entrenamiento completado")
        print(f"  - Mejor modelo guardado en: {checkpoint_path_keras}")
        
        # Guardar modelo final también en ambos formatos
        final_path_keras = os.path.join(model_save_path, f'{self.model_name}_final.keras')
        final_path_h5 = os.path.join(model_save_path, f'{self.model_name}_final.h5')
        self.model.save(final_path_keras)
        print(f"  - Modelo final guardado en: {final_path_keras}")
        try:
            self.model.save(final_path_h5)
            print(f"  - Modelo final .h5 guardado en: {final_path_h5}")
        except:
            print(f"  - Advertencia: No se pudo guardar en formato .h5")
        
        return self.history
    
    def fine_tune(self, train_generator, valid_generator,
                 unfreeze_layers: int = 50,
                 epochs: int = 30,
                 learning_rate: float = 1e-5,
                 model_save_path: str = 'models') -> keras.callbacks.History:
        """
        Fine-tuning del modelo (descongelar algunas capas del modelo base)
        
        Args:
            train_generator: Generador de entrenamiento
            valid_generator: Generador de validación
            unfreeze_layers: Número de capas a descongelar desde el final
            epochs: Épocas adicionales de entrenamiento
            learning_rate: Tasa de aprendizaje reducida
            model_save_path: Directorio para guardar modelos
        
        Returns:
            Historia del fine-tuning
        """
        print(f"\n{'='*60}")
        print(f"INICIANDO FINE-TUNING")
        print(f"{'='*60}")
        
        # Descongelar últimas capas del modelo base
        if not hasattr(self, 'base_model'):
            raise ValueError("El modelo debe ser construido antes de hacer fine-tuning")
        
        self.base_model.trainable = True
        
        # Congelar todas las capas excepto las últimas
        for layer in self.base_model.layers[:-unfreeze_layers]:
            layer.trainable = False
        
        # Recompilar con learning rate más bajo
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        print(f"✓ Descongeladas últimas {unfreeze_layers} capas")
        print(f"✓ Learning rate: {learning_rate}")
        
        # Callbacks para fine-tuning
        checkpoint_path = os.path.join(model_save_path, 
                                      f'{self.model_name}_finetuned.h5')
        callbacks_list = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        # Continuar entrenamiento
        history_fine = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=valid_generator,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print(f"\n✓ Fine-tuning completado")
        
        # Guardar modelo fine-tuned en formato .keras
        finetuned_path_keras = os.path.join(model_save_path, 
                                     f'{self.model_name}_finetuned.keras')
        finetuned_path_h5 = os.path.join(model_save_path, 
                                     f'{self.model_name}_finetuned.h5')
        self.model.save(finetuned_path_keras)
        print(f"  - Modelo fine-tuned guardado en: {finetuned_path_keras}")
        try:
            self.model.save(finetuned_path_h5)
            print(f"  - Modelo fine-tuned .h5 guardado en: {finetuned_path_h5}")
        except:
            print(f"  - Advertencia: No se pudo guardar fine-tuned en formato .h5")
        
        return history_fine
    
    def evaluate(self, test_generator) -> dict:
        """
        Evaluar modelo en conjunto de test
        
        Args:
            test_generator: Generador de datos de test
        
        Returns:
            Diccionario con métricas
        """
        print(f"\n{'='*60}")
        print("EVALUACIÓN EN TEST SET")
        print(f"{'='*60}")
        
        # Evaluación
        results = self.model.evaluate(test_generator, verbose=1)
        metrics = dict(zip(self.model.metrics_names, results))
        
        print("\n✓ Métricas en Test:")
        for metric, value in metrics.items():
            print(f"  - {metric}: {value:.4f}")
        
        return metrics
    
    def predict_and_report(self, test_generator, save_path: str = 'results') -> dict:
        """
        Generar predicciones y reporte de clasificación completo
        
        Args:
            test_generator: Generador de test
            save_path: Directorio para guardar resultados
        
        Returns:
            Diccionario con métricas y predicciones
        """
        # Predicciones
        predictions = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_generator.classes
        
        # Obtener clases únicas presentes en test (puede ser subconjunto)
        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        target_names_filtered = [self.class_names[i] for i in unique_labels]
        
        # Reporte de clasificación (usando labels para especificar clases presentes)
        report = classification_report(
            y_true, y_pred, 
            labels=unique_labels,
            target_names=target_names_filtered,
            output_dict=True,
            zero_division=0
        )
        
        print("\n" + "="*60)
        print("REPORTE DE CLASIFICACIÓN")
        print("="*60)
        print(f"Clases presentes en test: {len(unique_labels)}/{len(self.class_names)}")
        print(f"Clases: {target_names_filtered}")
        print("="*60)
        print(classification_report(y_true, y_pred, 
                                   labels=unique_labels,
                                   target_names=target_names_filtered,
                                   zero_division=0))
        
        # Matriz de confusión (solo para clases presentes)
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        
        # Guardar resultados
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        # Guardar reporte como CSV
        report_df = pd.DataFrame(report).transpose()
        report_path = Path(save_path) / f'{self.model_name}_classification_report.csv'
        report_df.to_csv(report_path)
        
        # Plot matriz de confusión (con clases filtradas)
        self._plot_confusion_matrix(cm, target_names_filtered, save_path)
        
        # Plot curvas de entrenamiento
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
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Matriz de Confusión - {self.model_name.upper()}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        save_file = Path(save_path) / f'{self.model_name}_confusion_matrix.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Matriz de confusión guardada: {save_file}")
    
    def _plot_training_history(self, save_path):
        """Plot curvas de entrenamiento"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Train')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
            axes[1, 0].set_title('Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Train')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
            axes[1, 1].set_title('Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.suptitle(f'Training History - {self.model_name.upper()}')
        plt.tight_layout()
        
        save_file = Path(save_path) / f'{self.model_name}_training_history.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Historia de entrenamiento guardada: {save_file}")
    
    def save_model(self, filepath: str):
        """Guardar modelo completo"""
        self.model.save(filepath)
        print(f"✓ Modelo guardado: {filepath}")
    
    def load_model(self, filepath: str):
        """Cargar modelo guardado"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Modelo cargado: {filepath}")


if __name__ == "__main__":
    # Ejemplo de uso
    print("Este módulo debe ser importado y usado desde otro script")
    print("Ver train_models.py para ejemplo completo")
