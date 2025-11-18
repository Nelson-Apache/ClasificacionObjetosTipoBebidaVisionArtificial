"""
Módulo de Preprocesamiento de Imágenes
Implementa todas las técnicas de procesamiento básico de imágenes según el marco teórico
"""

import cv2
import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt
from skimage import filters, exposure, transform
from skimage.segmentation import felzenszwalb, slic


class ImagePreprocessor:
    """
    Clase para aplicar técnicas de preprocesamiento a imágenes
    """
    
    def __init__(self, image_path: str = None, image: np.ndarray = None):
        """
        Inicializar con ruta de imagen o array numpy
        
        Args:
            image_path: Ruta al archivo de imagen
            image: Array numpy de la imagen
        """
        if image_path:
            self.original = cv2.imread(image_path)
            if self.original is None:
                raise ValueError(f"No se pudo cargar la imagen: {image_path}")
            self.original = cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB)
        elif image is not None:
            self.original = image.copy()
        else:
            raise ValueError("Debe proporcionar image_path o image")
        
        self.processed = self.original.copy()
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_RGB2GRAY)
    
    # ==================== TRANSFORMACIONES GEOMÉTRICAS ====================
    
    def rotate(self, angle: float, keep_size: bool = True) -> np.ndarray:
        """
        Rotar imagen por un ángulo dado
        
        Args:
            angle: Ángulo de rotación en grados
            keep_size: Si True, mantiene el tamaño original (puede recortar)
        
        Returns:
            Imagen rotada
        """
        h, w = self.processed.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        if not keep_size:
            # Calcular nuevo tamaño para que quepa toda la imagen
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]
            rotated = cv2.warpAffine(self.processed, M, (new_w, new_h))
        else:
            rotated = cv2.warpAffine(self.processed, M, (w, h))
        
        self.processed = rotated
        return rotated
    
    def scale(self, scale_x: float, scale_y: float = None) -> np.ndarray:
        """
        Escalar imagen
        
        Args:
            scale_x: Factor de escala en X
            scale_y: Factor de escala en Y (si None, usa scale_x)
        
        Returns:
            Imagen escalada
        """
        if scale_y is None:
            scale_y = scale_x
        
        h, w = self.processed.shape[:2]
        new_w = int(w * scale_x)
        new_h = int(h * scale_y)
        
        scaled = cv2.resize(self.processed, (new_w, new_h), 
                           interpolation=cv2.INTER_LINEAR)
        self.processed = scaled
        return scaled
    
    def translate(self, tx: int, ty: int) -> np.ndarray:
        """
        Trasladar imagen
        
        Args:
            tx: Desplazamiento en X (píxeles)
            ty: Desplazamiento en Y (píxeles)
        
        Returns:
            Imagen trasladada
        """
        h, w = self.processed.shape[:2]
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv2.warpAffine(self.processed, M, (w, h))
        self.processed = translated
        return translated
    
    # ==================== AJUSTES DE BRILLO Y CONTRASTE ====================
    
    def adjust_brightness(self, beta: int) -> np.ndarray:
        """
        Ajustar brillo de la imagen
        
        Args:
            beta: Valor a sumar (positivo: más brillo, negativo: menos brillo)
        
        Returns:
            Imagen con brillo ajustado
        """
        adjusted = cv2.convertScaleAbs(self.processed, alpha=1.0, beta=beta)
        self.processed = adjusted
        return adjusted
    
    def adjust_contrast(self, alpha: float) -> np.ndarray:
        """
        Ajustar contraste de la imagen
        
        Args:
            alpha: Factor de contraste (>1: más contraste, <1: menos contraste)
        
        Returns:
            Imagen con contraste ajustado
        """
        adjusted = cv2.convertScaleAbs(self.processed, alpha=alpha, beta=0)
        self.processed = adjusted
        return adjusted
    
    def adjust_brightness_contrast(self, alpha: float = 1.0, beta: int = 0) -> np.ndarray:
        """
        Ajustar brillo y contraste simultáneamente
        new_image = alpha * image + beta
        
        Args:
            alpha: Factor de contraste
            beta: Valor de brillo
        
        Returns:
            Imagen ajustada
        """
        adjusted = cv2.convertScaleAbs(self.processed, alpha=alpha, beta=beta)
        self.processed = adjusted
        return adjusted
    
    def histogram_equalization(self) -> np.ndarray:
        """
        Ecualización de histograma para mejorar contraste
        
        Returns:
            Imagen con histograma equalizado
        """
        if len(self.processed.shape) == 3:
            # Convertir a YCrCb y equalizar solo el canal Y
            ycrcb = cv2.cvtColor(self.processed, cv2.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            equalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        else:
            equalized = cv2.equalizeHist(self.processed)
        
        self.processed = equalized
        return equalized
    
    # ==================== FILTROS ESPACIALES ====================
    
    def apply_average_filter(self, kernel_size: int = 5) -> np.ndarray:
        """
        Aplicar filtro de promedio (suavizado)
        
        Args:
            kernel_size: Tamaño del kernel (impar)
        
        Returns:
            Imagen filtrada
        """
        filtered = cv2.blur(self.processed, (kernel_size, kernel_size))
        self.processed = filtered
        return filtered
    
    def apply_median_filter(self, kernel_size: int = 5) -> np.ndarray:
        """
        Aplicar filtro de mediana (elimina ruido sal y pimienta)
        
        Args:
            kernel_size: Tamaño del kernel (impar)
        
        Returns:
            Imagen filtrada
        """
        filtered = cv2.medianBlur(self.processed, kernel_size)
        self.processed = filtered
        return filtered
    
    def apply_gaussian_filter(self, kernel_size: int = 5, sigma: float = 0) -> np.ndarray:
        """
        Aplicar filtro Gaussiano (suavizado ponderado)
        
        Args:
            kernel_size: Tamaño del kernel (impar)
            sigma: Desviación estándar (0 = automático)
        
        Returns:
            Imagen filtrada
        """
        filtered = cv2.GaussianBlur(self.processed, (kernel_size, kernel_size), sigma)
        self.processed = filtered
        return filtered
    
    def apply_bilateral_filter(self, d: int = 9, sigma_color: float = 75, 
                               sigma_space: float = 75) -> np.ndarray:
        """
        Aplicar filtro bilateral (suaviza preservando bordes)
        
        Args:
            d: Diámetro del vecindario
            sigma_color: Filtro sigma en el espacio de color
            sigma_space: Filtro sigma en el espacio de coordenadas
        
        Returns:
            Imagen filtrada
        """
        filtered = cv2.bilateralFilter(self.processed, d, sigma_color, sigma_space)
        self.processed = filtered
        return filtered
    
    # ==================== DETECCIÓN DE BORDES ====================
    
    def sobel_edge_detection(self, ksize: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detección de bordes con operador Sobel
        
        Args:
            ksize: Tamaño del kernel Sobel
        
        Returns:
            Tupla (gradiente_x, gradiente_y, magnitud_gradiente)
        """
        gray = cv2.cvtColor(self.processed, cv2.COLOR_RGB2GRAY) if len(self.processed.shape) == 3 else self.processed
        
        # Gradientes en X y Y
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        
        # Magnitud del gradiente
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        magnitude = np.uint8(magnitude)
        
        return grad_x, grad_y, magnitude
    
    def canny_edge_detection(self, threshold1: int = 50, threshold2: int = 150) -> np.ndarray:
        """
        Detección de bordes con algoritmo Canny
        
        Args:
            threshold1: Umbral inferior
            threshold2: Umbral superior
        
        Returns:
            Imagen de bordes binaria
        """
        gray = cv2.cvtColor(self.processed, cv2.COLOR_RGB2GRAY) if len(self.processed.shape) == 3 else self.processed
        edges = cv2.Canny(gray, threshold1, threshold2)
        return edges
    
    def laplacian_edge_detection(self, ksize: int = 3) -> np.ndarray:
        """
        Detección de bordes con operador Laplaciano
        
        Args:
            ksize: Tamaño del kernel
        
        Returns:
            Imagen de bordes
        """
        gray = cv2.cvtColor(self.processed, cv2.COLOR_RGB2GRAY) if len(self.processed.shape) == 3 else self.processed
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        laplacian = np.uint8(np.absolute(laplacian))
        return laplacian
    
    # ==================== SEGMENTACIÓN ====================
    
    def threshold_segmentation(self, threshold: int = 127, 
                               method: str = 'binary') -> np.ndarray:
        """
        Segmentación por umbralización
        
        Args:
            threshold: Valor de umbral
            method: Tipo de umbralización ('binary', 'otsu', 'adaptive')
        
        Returns:
            Imagen segmentada
        """
        gray = cv2.cvtColor(self.processed, cv2.COLOR_RGB2GRAY) if len(self.processed.shape) == 3 else self.processed
        
        if method == 'binary':
            _, segmented = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        elif method == 'otsu':
            _, segmented = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == 'adaptive':
            segmented = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2)
        else:
            raise ValueError(f"Método desconocido: {method}")
        
        return segmented
    
    def region_based_segmentation(self, scale: int = 100, sigma: float = 0.5, 
                                  min_size: int = 50) -> np.ndarray:
        """
        Segmentación basada en regiones (Felzenszwalb)
        
        Args:
            scale: Parámetro de escala
            sigma: Ancho del filtro Gaussiano
            min_size: Tamaño mínimo de componente
        
        Returns:
            Imagen segmentada con etiquetas
        """
        segments = felzenszwalb(self.processed, scale=scale, 
                               sigma=sigma, min_size=min_size)
        return segments
    
    def slic_segmentation(self, n_segments: int = 250, compactness: float = 10) -> np.ndarray:
        """
        Segmentación SLIC (Simple Linear Iterative Clustering)
        
        Args:
            n_segments: Número aproximado de segmentos
            compactness: Balance entre color y espacio
        
        Returns:
            Imagen segmentada con etiquetas
        """
        segments = slic(self.processed, n_segments=n_segments, 
                       compactness=compactness, start_label=1)
        return segments
    
    def kmeans_segmentation(self, k: int = 3) -> np.ndarray:
        """
        Segmentación usando K-means clustering
        
        Args:
            k: Número de clusters
        
        Returns:
            Imagen segmentada
        """
        # Reshape imagen para K-means
        pixel_values = self.processed.reshape((-1, 3))
        pixel_values = np.float32(pixel_values)
        
        # Definir criterio y aplicar K-means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, 
                                       cv2.KMEANS_RANDOM_CENTERS)
        
        # Convertir de vuelta a uint8
        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        segmented = segmented.reshape(self.processed.shape)
        
        return segmented
    
    # ==================== UTILIDADES ====================
    
    def reset(self):
        """Reiniciar imagen procesada a la original"""
        self.processed = self.original.copy()
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_RGB2GRAY)
    
    def get_processed(self) -> np.ndarray:
        """Obtener imagen procesada actual"""
        return self.processed
    
    def get_original(self) -> np.ndarray:
        """Obtener imagen original"""
        return self.original
    
    def visualize_comparison(self, processed_image: np.ndarray = None, 
                           title: str = "Comparación"):
        """
        Visualizar imagen original vs procesada
        
        Args:
            processed_image: Imagen procesada a comparar (None = usar self.processed)
            title: Título de la figura
        """
        if processed_image is None:
            processed_image = self.processed
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        axes[0].imshow(self.original)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        if len(processed_image.shape) == 2:
            axes[1].imshow(processed_image, cmap='gray')
        else:
            axes[1].imshow(processed_image)
        axes[1].set_title('Procesada')
        axes[1].axis('off')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()


def apply_all_preprocessing_pipeline(image_path: str, save_results: bool = False) -> dict:
    """
    Aplicar pipeline completo de preprocesamiento y retornar resultados
    
    Args:
        image_path: Ruta a la imagen
        save_results: Si True, guarda las imágenes procesadas
    
    Returns:
        Diccionario con todas las imágenes procesadas
    """
    preprocessor = ImagePreprocessor(image_path)
    results = {}
    
    # Original
    results['original'] = preprocessor.get_original()
    
    # Transformaciones geométricas
    preprocessor.reset()
    results['rotated_45'] = preprocessor.rotate(45)
    
    preprocessor.reset()
    results['scaled_1.5'] = preprocessor.scale(1.5)
    
    # Ajustes de brillo y contraste
    preprocessor.reset()
    results['brightness_up'] = preprocessor.adjust_brightness(50)
    
    preprocessor.reset()
    results['contrast_up'] = preprocessor.adjust_contrast(1.5)
    
    preprocessor.reset()
    results['histogram_eq'] = preprocessor.histogram_equalization()
    
    # Filtros
    preprocessor.reset()
    results['average_filter'] = preprocessor.apply_average_filter(5)
    
    preprocessor.reset()
    results['median_filter'] = preprocessor.apply_median_filter(5)
    
    preprocessor.reset()
    results['gaussian_filter'] = preprocessor.apply_gaussian_filter(5)
    
    # Detección de bordes
    preprocessor.reset()
    _, _, results['sobel_edges'] = preprocessor.sobel_edge_detection()
    
    preprocessor.reset()
    results['canny_edges'] = preprocessor.canny_edge_detection()
    
    # Segmentación
    preprocessor.reset()
    results['threshold_otsu'] = preprocessor.threshold_segmentation(method='otsu')
    
    preprocessor.reset()
    results['kmeans_seg'] = preprocessor.kmeans_segmentation(k=3)
    
    return results


if __name__ == "__main__":
    # Ejemplo de uso
    import os
    
    # Ruta de ejemplo (ajustar según dataset)
    example_image = r"Product detection.v1i.tensorflow\train\6_jpg.rf.db80ebbc29f320df00355717d6f5c045.jpg"
    
    if os.path.exists(example_image):
        print("Aplicando preprocesamiento de ejemplo...")
        results = apply_all_preprocessing_pipeline(example_image)
        print(f"Se generaron {len(results)} imágenes procesadas")
        print(f"Claves disponibles: {list(results.keys())}")
    else:
        print(f"Imagen de ejemplo no encontrada: {example_image}")
        print("Ajuste la ruta en el código o proporcione una imagen válida")
