"""
Módulo de Detección en Tiempo Real con Salida Accesible
Implementa clasificación en video/cámara con retroalimentación auditiva
para asistir a personas con discapacidad visual
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import pyttsx3
from gtts import gTTS
import threading
import time
from pathlib import Path
import os


class RealTimeDetector:
    """
    Detector de bebidas en tiempo real con salida de audio accesible
    """
    
    def __init__(self, model_path: str, class_names: list, 
                 input_size: tuple = (224, 224),
                 confidence_threshold: float = 0.7,
                 audio_engine: str = 'pyttsx3',
                 use_custom_cnn: bool = False):
        """
        Inicializar detector en tiempo real
        
        Args:
            model_path: Ruta al modelo entrenado (.h5)
            class_names: Lista de nombres de clases
            input_size: Tamaño de entrada del modelo (width, height)
            confidence_threshold: Umbral de confianza para anunciar detección
            audio_engine: 'pyttsx3' (offline) o 'gtts' (online)
            use_custom_cnn: Si True, intenta cargar modelo CNN con opciones especiales
        """
        if use_custom_cnn:
            # Para CNN personalizada, cargar directamente el modelo completo
            print("Cargando modelo CNN personalizada...")
            try:
                # Cargar modelo completo (arquitectura + pesos)
                self.model = keras.models.load_model(
                    model_path,
                    compile=True
                )
                print("✓ Modelo CNN cargado exitosamente")
            except Exception as e:
                print(f"❌ Error al cargar modelo: {e}")
                print("Intentando reconstruir arquitectura...")
                # Fallback: reconstruir y cargar pesos
                self.model = self._build_custom_cnn(len(class_names), input_size)
                self.model.load_weights(model_path, by_name=True, skip_mismatch=True)
                print("✓ Arquitectura reconstruida y pesos cargados")
        else:
            self.model = keras.models.load_model(model_path)
        
        self.class_names = class_names
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.audio_engine = audio_engine
        
        # Inicializar motor de voz
        if audio_engine == 'pyttsx3':
            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)  # Velocidad
            self.tts_engine.setProperty('volume', 1.0)  # Volumen
            
            # Configurar voz en español si está disponible
            voices = self.tts_engine.getProperty('voices')
            for voice in voices:
                if 'spanish' in voice.name.lower() or 'español' in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
        else:
            self.tts_engine = None
        
        # Control de anuncios
        self.last_announcement = ""
        self.last_announcement_time = 0
        self.announcement_cooldown = 3.0  # segundos entre anuncios
        
        # Thread para audio
        self.audio_thread = None
        
        print(f"✓ Detector inicializado")
        print(f"  - Modelo: {model_path}")
        print(f"  - Clases: {class_names}")
        print(f"  - Motor de voz: {audio_engine}")
    
    def _build_custom_cnn(self, num_classes: int, input_size: tuple) -> models.Model:
        """
        Reconstruir arquitectura CNN personalizada
        (Debe coincidir con la arquitectura en model_custom.py)
        """
        model = models.Sequential([
            # Bloque 1
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(*input_size, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Bloque 2
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Bloque 3
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Clasificador
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocesar frame para el modelo
        
        Args:
            frame: Frame de video (BGR)
        
        Returns:
            Frame preprocesado para predicción
        """
        # Redimensionar
        resized = cv2.resize(frame, self.input_size)
        
        # Convertir a RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalizar
        normalized = rgb.astype(np.float32) / 255.0
        
        # Agregar dimensión de batch
        batched = np.expand_dims(normalized, axis=0)
        
        return batched
    
    def speak_text(self, text: str):
        """
        Hablar texto usando el motor de voz configurado
        
        Args:
            text: Texto a hablar
        """
        if self.audio_engine == 'pyttsx3' and self.tts_engine:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        elif self.audio_engine == 'gtts':
            try:
                tts = gTTS(text=text, lang='es', slow=False)
                temp_file = 'temp_audio.mp3'
                tts.save(temp_file)
                os.system(f'start {temp_file}')  # Windows
                # Para Linux/Mac: os.system(f'mpg123 {temp_file}')
            except Exception as e:
                print(f"Error en gTTS: {e}")
    
    def announce_detection(self, class_name: str, confidence: float):
        """
        Anunciar detección por audio (con cooldown para evitar repeticiones)
        
        Args:
            class_name: Nombre de la clase detectada
            confidence: Confianza de la predicción
        """
        current_time = time.time()
        
        # Verificar cooldown
        if (class_name != self.last_announcement or 
            current_time - self.last_announcement_time > self.announcement_cooldown):
            
            # Mensaje a anunciar
            message = f"Detectado: {class_name} con {confidence*100:.0f}% de confianza"
            
            # Anunciar en thread separado para no bloquear video
            if self.audio_thread is None or not self.audio_thread.is_alive():
                self.audio_thread = threading.Thread(
                    target=self.speak_text, 
                    args=(message,)
                )
                self.audio_thread.start()
            
            self.last_announcement = class_name
            self.last_announcement_time = current_time
            
            print(f"🔊 {message}")
    
    def draw_prediction(self, frame: np.ndarray, class_name: str, 
                       confidence: float, is_valid: bool = True) -> np.ndarray:
        """
        Dibujar información de predicción en el frame
        
        Args:
            frame: Frame de video
            class_name: Clase predicha
            confidence: Confianza
            is_valid: Si es una detección válida (supera umbral)
        
        Returns:
            Frame con información dibujada
        """
        h, w = frame.shape[:2]
        
        # Fondo para texto
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Texto principal con color según validez
        text_color = (0, 255, 0) if is_valid else (0, 165, 255)  # Verde si válido, naranja si no
        text = f"Bebida: {class_name}" if is_valid else f"{class_name}"
        cv2.putText(frame, text, (20, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0 if is_valid else 0.9, text_color, 3)
        
        # Confianza
        conf_text = f"Confianza: {confidence*100:.1f}%" if is_valid else f"Max: {confidence*100:.1f}% (umbral: {self.confidence_threshold*100:.0f}%)"
        cv2.putText(frame, conf_text, (20, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Indicador visual de confianza
        bar_width = int((w - 40) * confidence)
        color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
        cv2.rectangle(frame, (20, 105), (20 + bar_width, 115), color, -1)
        
        # Línea del umbral
        threshold_x = int(20 + (w - 40) * self.confidence_threshold)
        cv2.line(frame, (threshold_x, 100), (threshold_x, 120), (255, 0, 0), 2)
        
        # Instrucciones
        instructions = "Presiona 'q' para salir | 's' para capturar"
        cv2.putText(frame, instructions, (20, h-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def run_camera(self, camera_id: int = 0, display_size: tuple = (1280, 720)):
        """
        Ejecutar detección en cámara en tiempo real
        
        Args:
            camera_id: ID de la cámara (0 = cámara por defecto)
            display_size: Tamaño de ventana de visualización
        """
        print(f"\n{'='*60}")
        print("DETECCIÓN EN TIEMPO REAL")
        print(f"{'='*60}")
        print("Iniciando cámara...")
        print("Controles:")
        print("  - 'q': Salir")
        print("  - 's': Capturar imagen")
        print("  - 'a': Activar/Desactivar audio")
        print(f"{'='*60}\n")
        
        # Abrir cámara
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("❌ No se pudo abrir la cámara")
            return
        
        # Configurar cámara
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        audio_enabled = True
        frame_count = 0
        fps_start_time = time.time()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("❌ Error al leer frame")
                break
            
            # Procesar frame
            processed = self.preprocess_frame(frame)
            
            # Predicción
            predictions = self.model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
            
            # Verificar si las predicciones son demasiado uniformes (sin objeto claro)
            pred_std = np.std(predictions[0])  # Desviación estándar
            pred_max_diff = confidence - np.partition(predictions[0], -2)[-2]  # Diferencia con 2da clase
            
            # Detección válida solo si:
            # 1. Confianza supera umbral
            # 2. Hay separación clara entre clases (no predicción uniforme)
            # 3. La desviación estándar indica que hay un "ganador" claro
            if (confidence >= self.confidence_threshold and 
                pred_max_diff > 0.20 and  # Al menos 20% más que la segunda opción
                pred_std > 0.08):  # Desviación suficiente (no uniforme)
                class_name = self.class_names[class_idx]
                is_valid_detection = True
            else:
                class_name = "No detectado / Sin objeto claro"
                is_valid_detection = False
            
            # Anunciar solo si es detección válida y audio está habilitado
            if is_valid_detection and audio_enabled:
                self.announce_detection(class_name, confidence)
            
            # Dibujar información
            display_frame = self.draw_prediction(frame, class_name, confidence, is_valid_detection)
            
            # Calcular FPS
            frame_count += 1
            if frame_count >= 30:
                fps = frame_count / (time.time() - fps_start_time)
                frame_count = 0
                fps_start_time = time.time()
            
            # Mostrar FPS
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (display_frame.shape[1]-150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Audio status indicator
            audio_status = "🔊 ON" if audio_enabled else "🔇 OFF"
            cv2.putText(display_frame, audio_status, (display_frame.shape[1]-150, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if audio_enabled else (0, 0, 255), 2)
            
            # Mostrar
            cv2.imshow('Detector de Bebidas - Tiempo Real', display_frame)
            
            # Controles
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n🛑 Deteniendo detección...")
                break
            elif key == ord('s'):
                # Capturar imagen
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                filename = f"capture_{class_name}_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📷 Imagen guardada: {filename}")
            elif key == ord('a'):
                # Toggle audio
                audio_enabled = not audio_enabled
                status = "activado" if audio_enabled else "desactivado"
                print(f"🔊 Audio {status}")
        
        # Limpiar
        cap.release()
        cv2.destroyAllWindows()
        print("✓ Detección finalizada")
    
    def run_video(self, video_path: str):
        """
        Ejecutar detección en video pregrabado
        
        Args:
            video_path: Ruta al archivo de video
        """
        print(f"\nProcesando video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ No se pudo abrir el video: {video_path}")
            return
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            processed = self.preprocess_frame(frame)
            predictions = self.model.predict(processed, verbose=0)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx]
            class_name = self.class_names[class_idx]
            
            display_frame = self.draw_prediction(frame, class_name, confidence)
            
            cv2.imshow('Detector de Bebidas - Video', display_frame)
            
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("✓ Video procesado")


def main():
    """
    Función principal de demostración
    """
    # Configuración - Intentar usar ResNet50 primero (mejor accuracy)
    MODEL_PATH_RESNET = 'models/resnet50_best.keras'
    MODEL_PATH_CNN = 'models/custom_cnn_best.h5'
    
    CLASS_NAMES = [
        'Ariel', 'Bebida Fanta', 'Papas Fritas lays', 'Salsa de Tomates',
        'agua loa', 'cocacola', 'doritos', 'pepsi', 'sevenup', 'sprite'
    ]
    
    # Intentar cargar ResNet50 en formato .keras (mejor modelo)
    if os.path.exists(MODEL_PATH_RESNET):
        MODEL_PATH = MODEL_PATH_RESNET
        use_custom = False
        model_name = "ResNet50 (Transfer Learning)"
        threshold = 0.85  # Umbral muy estricto para evitar falsos positivos
        print("\n" + "="*70)
        print("DETECTOR DE BEBIDAS EN TIEMPO REAL")
        print("="*70)
        print(f"Usando: {model_name}")
        print(f"Modelo: {MODEL_PATH}")
        print("Accuracy esperada: ~84%")
        print("="*70 + "\n")
    # Fallback a CNN personalizada si ResNet50 no está disponible
    elif os.path.exists(MODEL_PATH_CNN):
        MODEL_PATH = MODEL_PATH_CNN
        use_custom = True
        model_name = "CNN Personalizada"
        threshold = 0.5
        print("\n" + "="*70)
        print("DETECTOR DE BEBIDAS EN TIEMPO REAL")
        print("="*70)
        print(f"Usando: {model_name}")
        print(f"Modelo: {MODEL_PATH}")
        print("⚠️  Advertencia: Este modelo tiene overfitting (46% accuracy)")
        print("⚠️  Entrena ResNet50 con train_models.py para mejor rendimiento")
        print("="*70 + "\n")
    else:
        print("❌ No se encontró ningún modelo entrenado")
        print(f"   Buscado: {MODEL_PATH_RESNET}")
        print(f"   Buscado: {MODEL_PATH_CNN}")
        print("\nPrimero debe entrenar un modelo ejecutando train_models.py")
        return
    
    # Crear detector
    detector = RealTimeDetector(
        model_path=MODEL_PATH,
        class_names=CLASS_NAMES,
        confidence_threshold=threshold,
        audio_engine='pyttsx3',
        use_custom_cnn=use_custom
    )
    
    # Ejecutar detección en cámara
    detector.run_camera(camera_id=0)


if __name__ == "__main__":
    main()
