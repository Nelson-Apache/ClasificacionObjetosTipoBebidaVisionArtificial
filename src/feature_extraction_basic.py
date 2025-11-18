"""
Módulo de Extracción de Características Básicas
Implementa descriptores de textura estadísticos según el marco teórico:
- Estadísticos de primer orden (media, varianza, desviación estándar, entropía)
- Estadísticos de segundo orden (GLCM)
- LBP (Local Binary Patterns)
"""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from scipy.stats import entropy
from typing import Dict, Tuple


class BasicFeatureExtractor:
    """
    Extractor de características básicas de textura
    """
    
    def __init__(self, image_path: str = None, image: np.ndarray = None):
        """
        Inicializar con ruta de imagen o array numpy
        
        Args:
            image_path: Ruta al archivo de imagen
            image: Array numpy de la imagen
        """
        if image_path:
            self.image = cv2.imread(image_path)
            if self.image is None:
                raise ValueError(f"No se pudo cargar la imagen: {image_path}")
            self.image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        elif image is not None:
            self.image = image.copy()
            if len(image.shape) == 3:
                self.image_rgb = image.copy()
            else:
                self.image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            raise ValueError("Debe proporcionar image_path o image")
        
        # Convertir a escala de grises para análisis de textura
        if len(self.image.shape) == 3:
            self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            self.gray = self.image.copy()
    
    # ==================== ESTADÍSTICOS DE PRIMER ORDEN ====================
    
    def first_order_statistics(self) -> Dict[str, float]:
        """
        Calcular estadísticos de primer orden según el marco teórico
        
        Returns:
            Diccionario con estadísticos: media, varianza, desv_std, entropía
        """
        pixels = self.gray.flatten()
        
        # Media Aritmética: (1/n) Σ Pi
        mean = np.mean(pixels)
        
        # Varianza: σ² = (1/n) Σ (Pi - P̄)²
        variance = np.var(pixels)
        
        # Desviación Estándar: s = √[(1/(N-1)) Σ (Pi - P̄)²]
        std_dev = np.std(pixels, ddof=1)
        
        # Entropía: -Σ Pi * log(Pi)
        # Calcular histograma normalizado como probabilidad
        hist, _ = np.histogram(pixels, bins=256, range=(0, 256))
        prob = hist / hist.sum()
        # Eliminar ceros para evitar log(0)
        prob = prob[prob > 0]
        entropy_value = -np.sum(prob * np.log2(prob))
        
        return {
            'mean': float(mean),
            'variance': float(variance),
            'std_dev': float(std_dev),
            'entropy': float(entropy_value)
        }
    
    # ==================== GLCM - MATRIZ DE CO-OCURRENCIA ====================
    
    def calculate_glcm(self, distances: list = [1], angles: list = [0, np.pi/4, np.pi/2, 3*np.pi/4],
                      levels: int = 256) -> np.ndarray:
        """
        Calcular matriz de co-ocurrencia (GLCM)
        
        Args:
            distances: Lista de distancias entre píxeles
            angles: Lista de ángulos en radianes
            levels: Número de niveles de gris
        
        Returns:
            Matriz GLCM
        """
        glcm = graycomatrix(self.gray, distances=distances, angles=angles, 
                           levels=levels, symmetric=True, normed=True)
        return glcm
    
    def glcm_features(self, distances: list = [1], 
                     angles: list = [0, np.pi/4, np.pi/2, 3*np.pi/4]) -> Dict[str, float]:
        """
        Extraer características de la matriz GLCM según el marco teórico
        
        Características extraídas:
        - Homogeneidad: Σ Pi,j / [1 + (i - j)²]
        - Contraste: mide diferencia local en intensidad
        - Disimilaridad: Σ Pi,j * |i - j|
        - Energía: Σ Pi,j²
        - Correlación: relación lineal entre píxeles
        - ASM (Angular Second Moment)
        
        Args:
            distances: Distancias para GLCM
            angles: Ángulos para GLCM
        
        Returns:
            Diccionario con características GLCM
        """
        glcm = self.calculate_glcm(distances, angles)
        
        # Calcular propiedades de GLCM
        contrast = graycoprops(glcm, 'contrast')
        dissimilarity = graycoprops(glcm, 'dissimilarity')
        homogeneity = graycoprops(glcm, 'homogeneity')
        energy = graycoprops(glcm, 'energy')
        correlation = graycoprops(glcm, 'correlation')
        asm = graycoprops(glcm, 'ASM')
        
        # Promediar sobre todas las direcciones y distancias
        features = {
            'glcm_contrast': float(np.mean(contrast)),
            'glcm_dissimilarity': float(np.mean(dissimilarity)),
            'glcm_homogeneity': float(np.mean(homogeneity)),
            'glcm_energy': float(np.mean(energy)),
            'glcm_correlation': float(np.mean(correlation)),
            'glcm_asm': float(np.mean(asm))
        }
        
        # Agregar estadísticas por dirección
        for i, angle_name in enumerate(['0deg', '45deg', '90deg', '135deg']):
            features[f'glcm_contrast_{angle_name}'] = float(contrast[0, i])
            features[f'glcm_homogeneity_{angle_name}'] = float(homogeneity[0, i])
            features[f'glcm_energy_{angle_name}'] = float(energy[0, i])
        
        return features
    
    # ==================== LBP - LOCAL BINARY PATTERNS ====================
    
    def lbp_features(self, radius: int = 3, n_points: int = 24, method: str = 'uniform') -> Dict[str, any]:
        """
        Extraer características LBP (Local Binary Patterns)
        
        LBP compara cada píxel con sus vecinos generando un patrón binario
        
        Args:
            radius: Radio del operador LBP
            n_points: Número de puntos de muestreo
            method: Método LBP ('uniform', 'default', 'var')
        
        Returns:
            Diccionario con histograma LBP y estadísticos
        """
        # Calcular LBP
        lbp = local_binary_pattern(self.gray, n_points, radius, method=method)
        
        # Calcular histograma
        if method == 'uniform':
            n_bins = n_points + 2
        else:
            n_bins = 2 ** n_points
        
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        
        features = {
            'lbp_histogram': hist.tolist(),
            'lbp_mean': float(np.mean(lbp)),
            'lbp_var': float(np.var(lbp)),
            'lbp_energy': float(np.sum(hist ** 2)),
            'lbp_entropy': float(-np.sum(hist * np.log2(hist + 1e-10)))
        }
        
        # Agregar percentiles del histograma
        features['lbp_hist_mean'] = float(np.mean(hist))
        features['lbp_hist_std'] = float(np.std(hist))
        features['lbp_hist_max'] = float(np.max(hist))
        
        return features
    
    # ==================== CARACTERÍSTICAS DE COLOR ====================
    
    def color_features(self) -> Dict[str, float]:
        """
        Extraer características de color en diferentes espacios
        
        Returns:
            Diccionario con estadísticos de color
        """
        features = {}
        
        if len(self.image.shape) == 3:
            # RGB
            for i, channel in enumerate(['R', 'G', 'B']):
                channel_data = self.image_rgb[:, :, i].flatten()
                features[f'{channel}_mean'] = float(np.mean(channel_data))
                features[f'{channel}_std'] = float(np.std(channel_data))
                features[f'{channel}_max'] = float(np.max(channel_data))
                features[f'{channel}_min'] = float(np.min(channel_data))
            
            # HSV
            hsv = cv2.cvtColor(self.image_rgb, cv2.COLOR_RGB2HSV)
            for i, channel in enumerate(['H', 'S', 'V']):
                channel_data = hsv[:, :, i].flatten()
                features[f'{channel}_mean'] = float(np.mean(channel_data))
                features[f'{channel}_std'] = float(np.std(channel_data))
            
            # Color dominante usando K-means
            pixels = self.image_rgb.reshape(-1, 3).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
            _, labels, centers = cv2.kmeans(pixels, 3, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Color más frecuente
            dominant_color = centers[np.argmax(np.bincount(labels.flatten()))]
            features['dominant_color_R'] = float(dominant_color[0])
            features['dominant_color_G'] = float(dominant_color[1])
            features['dominant_color_B'] = float(dominant_color[2])
        
        return features
    
    # ==================== CARACTERÍSTICAS DE FORMA Y BORDES ====================
    
    def edge_features(self) -> Dict[str, float]:
        """
        Extraer características basadas en bordes
        
        Returns:
            Diccionario con características de bordes
        """
        # Sobel
        sobel_x = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Canny
        canny = cv2.Canny(self.gray, 50, 150)
        
        features = {
            'edge_mean': float(np.mean(sobel_magnitude)),
            'edge_std': float(np.std(sobel_magnitude)),
            'edge_max': float(np.max(sobel_magnitude)),
            'edge_density': float(np.sum(canny > 0) / canny.size),
            'edge_strength': float(np.mean(sobel_magnitude[sobel_magnitude > 0]))
        }
        
        return features
    
    # ==================== EXTRACCIÓN COMPLETA ====================
    
    def extract_all_features(self) -> Dict[str, any]:
        """
        Extraer todas las características básicas
        
        Returns:
            Diccionario completo con todas las características
        """
        features = {}
        
        # Estadísticos de primer orden
        features.update(self.first_order_statistics())
        
        # Características GLCM
        features.update(self.glcm_features())
        
        # Características LBP
        lbp_feats = self.lbp_features()
        # Guardar histograma por separado
        lbp_histogram = lbp_feats.pop('lbp_histogram')
        features.update(lbp_feats)
        features['lbp_histogram'] = lbp_histogram
        
        # Características de color
        features.update(self.color_features())
        
        # Características de bordes
        features.update(self.edge_features())
        
        return features


def extract_features_from_image(image_path: str) -> Dict[str, any]:
    """
    Función auxiliar para extraer características de una imagen
    
    Args:
        image_path: Ruta a la imagen
    
    Returns:
        Diccionario con todas las características
    """
    extractor = BasicFeatureExtractor(image_path)
    return extractor.extract_all_features()


if __name__ == "__main__":
    # Ejemplo de uso
    import os
    import json
    
    example_image = r"Product detection.v1i.tensorflow\train\6_jpg.rf.db80ebbc29f320df00355717d6f5c045.jpg"
    
    if os.path.exists(example_image):
        print("Extrayendo características básicas...")
        extractor = BasicFeatureExtractor(example_image)
        features = extractor.extract_all_features()
        
        # Mostrar algunas características (sin histograma completo)
        display_features = {k: v for k, v in features.items() if k != 'lbp_histogram'}
        print(json.dumps(display_features, indent=2))
        print(f"\nTotal de características extraídas: {len(features)}")
        print(f"Dimensiones del histograma LBP: {len(features['lbp_histogram'])}")
    else:
        print(f"Imagen de ejemplo no encontrada: {example_image}")
