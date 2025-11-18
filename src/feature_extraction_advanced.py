"""
Módulo de Extracción de Características Avanzadas
Implementa algoritmos avanzados según el marco teórico:
- HOG (Histogram of Oriented Gradients)
- SIFT (Scale-Invariant Feature Transform)
- SURF (Speeded-Up Robust Features)
- ORB (Oriented FAST and Rotated BRIEF)
- KAZE (Non-linear diffusion)
- Filtros de Gabor
- Transformada Wavelet
"""

import cv2
import numpy as np
import pywt
from typing import Dict, Tuple, List
from skimage.feature import hog
from skimage.filters import gabor


class AdvancedFeatureExtractor:
    """
    Extractor de características avanzadas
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
        
        # Convertir a escala de grises
        if len(self.image.shape) == 3:
            self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            self.gray = self.image.copy()
    
    # ==================== HOG - HISTOGRAM OF ORIENTED GRADIENTS ====================
    
    def hog_features(self, orientations: int = 9, pixels_per_cell: Tuple[int, int] = (8, 8),
                    cells_per_block: Tuple[int, int] = (2, 2), visualize: bool = False) -> Dict[str, any]:
        """
        Extraer características HOG según el marco teórico
        
        HOG captura la forma de objetos mediante gradientes y su orientación:
        1. Cálculo de gradientes (Sobel)
        2. Magnitudes y ángulos
        3. División en celdas
        4. Histogramas de orientaciones
        5. Normalización por bloques
        
        Args:
            orientations: Número de bins de orientación (típicamente 9)
            pixels_per_cell: Tamaño de celda en píxeles
            cells_per_block: Número de celdas por bloque para normalización
            visualize: Si True, retorna también imagen de visualización
        
        Returns:
            Diccionario con características HOG
        """
        # Calcular HOG
        if visualize:
            features, hog_image = hog(self.gray, orientations=orientations,
                                     pixels_per_cell=pixels_per_cell,
                                     cells_per_block=cells_per_block,
                                     visualize=True, feature_vector=True)
        else:
            features = hog(self.gray, orientations=orientations,
                          pixels_per_cell=pixels_per_cell,
                          cells_per_block=cells_per_block,
                          visualize=False, feature_vector=True)
        
        # Estadísticos del descriptor HOG
        result = {
            'hog_mean': float(np.mean(features)),
            'hog_std': float(np.std(features)),
            'hog_max': float(np.max(features)),
            'hog_min': float(np.min(features)),
            'hog_l2_norm': float(np.linalg.norm(features)),
            'hog_descriptor': features.tolist(),
            'hog_descriptor_length': len(features)
        }
        
        if visualize:
            result['hog_image'] = hog_image
        
        return result
    
    # ==================== SIFT - SCALE-INVARIANT FEATURE TRANSFORM ====================
    
    def sift_features(self, n_features: int = 100) -> Dict[str, any]:
        """
        Extraer características SIFT
        
        SIFT detecta puntos clave invariantes a escala, rotación e iluminación
        
        Args:
            n_features: Número máximo de características a detectar
        
        Returns:
            Diccionario con descriptores SIFT y estadísticos
        """
        try:
            sift = cv2.SIFT_create(nfeatures=n_features)
            keypoints, descriptors = sift.detectAndCompute(self.gray, None)
            
            if descriptors is not None and len(descriptors) > 0:
                features = {
                    'sift_keypoints_count': len(keypoints),
                    'sift_descriptor_mean': float(np.mean(descriptors)),
                    'sift_descriptor_std': float(np.std(descriptors)),
                    'sift_descriptor_dim': descriptors.shape[1] if len(descriptors) > 0 else 0,
                    'sift_response_mean': float(np.mean([kp.response for kp in keypoints])),
                    'sift_size_mean': float(np.mean([kp.size for kp in keypoints])),
                    'sift_angle_mean': float(np.mean([kp.angle for kp in keypoints])),
                }
                
                # Calcular distribución de puntos clave en la imagen
                if len(keypoints) > 0:
                    kp_coords = np.array([kp.pt for kp in keypoints])
                    features['sift_spatial_spread'] = float(np.std(kp_coords))
                
            else:
                features = self._empty_keypoint_features('sift')
        
        except Exception as e:
            print(f"Error en SIFT: {e}")
            features = self._empty_keypoint_features('sift')
        
        return features
    
    # ==================== SURF - SPEEDED-UP ROBUST FEATURES ====================
    
    def surf_features(self, hessian_threshold: int = 400) -> Dict[str, any]:
        """
        Extraer características SURF
        
        SURF es más rápido que SIFT usando aproximaciones de caja rectangular
        
        Args:
            hessian_threshold: Umbral de la matriz Hessiana
        
        Returns:
            Diccionario con descriptores SURF
        """
        try:
            # SURF puede no estar disponible en versiones recientes de OpenCV
            surf = cv2.xfeatures2d.SURF_create(hessian_threshold)
            keypoints, descriptors = surf.detectAndCompute(self.gray, None)
            
            if descriptors is not None and len(descriptors) > 0:
                features = {
                    'surf_keypoints_count': len(keypoints),
                    'surf_descriptor_mean': float(np.mean(descriptors)),
                    'surf_descriptor_std': float(np.std(descriptors)),
                    'surf_descriptor_dim': descriptors.shape[1],
                    'surf_response_mean': float(np.mean([kp.response for kp in keypoints])),
                    'surf_size_mean': float(np.mean([kp.size for kp in keypoints])),
                }
            else:
                features = self._empty_keypoint_features('surf')
        
        except Exception as e:
            print(f"SURF no disponible (requiere opencv-contrib): {e}")
            features = self._empty_keypoint_features('surf')
        
        return features
    
    # ==================== ORB - ORIENTED FAST AND ROTATED BRIEF ====================
    
    def orb_features(self, n_features: int = 500) -> Dict[str, any]:
        """
        Extraer características ORB según el marco teórico
        
        ORB combina:
        - FAST: detección de puntos clave
        - BRIEF: descriptores binarios
        - Orientación: invarianza a rotación
        
        Args:
            n_features: Número máximo de características
        
        Returns:
            Diccionario con descriptores ORB
        """
        orb = cv2.ORB_create(nfeatures=n_features)
        keypoints, descriptors = orb.detectAndCompute(self.gray, None)
        
        if descriptors is not None and len(descriptors) > 0:
            features = {
                'orb_keypoints_count': len(keypoints),
                'orb_descriptor_mean': float(np.mean(descriptors)),
                'orb_descriptor_std': float(np.std(descriptors)),
                'orb_descriptor_dim': descriptors.shape[1],
                'orb_response_mean': float(np.mean([kp.response for kp in keypoints])),
                'orb_size_mean': float(np.mean([kp.size for kp in keypoints])),
                'orb_angle_mean': float(np.mean([kp.angle for kp in keypoints])),
            }
            
            # Hamming distance statistics para descriptores binarios
            if len(descriptors) > 1:
                # Calcular distancia Hamming promedio entre descriptores
                sample_size = min(100, len(descriptors))
                sample_indices = np.random.choice(len(descriptors), sample_size, replace=False)
                distances = []
                for i in range(sample_size - 1):
                    dist = np.sum(descriptors[sample_indices[i]] != descriptors[sample_indices[i+1]])
                    distances.append(dist)
                features['orb_hamming_dist_mean'] = float(np.mean(distances))
        else:
            features = self._empty_keypoint_features('orb')
        
        return features
    
    # ==================== KAZE ====================
    
    def kaze_features(self) -> Dict[str, any]:
        """
        Extraer características KAZE según el marco teórico
        
        KAZE usa difusión no lineal para detectar características
        preservando mejor los detalles finos y bordes
        
        Returns:
            Diccionario con descriptores KAZE
        """
        try:
            kaze = cv2.KAZE_create()
            keypoints, descriptors = kaze.detectAndCompute(self.gray, None)
            
            if descriptors is not None and len(descriptors) > 0:
                features = {
                    'kaze_keypoints_count': len(keypoints),
                    'kaze_descriptor_mean': float(np.mean(descriptors)),
                    'kaze_descriptor_std': float(np.std(descriptors)),
                    'kaze_descriptor_dim': descriptors.shape[1],
                    'kaze_response_mean': float(np.mean([kp.response for kp in keypoints])),
                    'kaze_size_mean': float(np.mean([kp.size for kp in keypoints])),
                }
            else:
                features = self._empty_keypoint_features('kaze')
        
        except Exception as e:
            print(f"Error en KAZE: {e}")
            features = self._empty_keypoint_features('kaze')
        
        return features
    
    # ==================== FILTROS DE GABOR ====================
    
    def gabor_features(self, frequencies: List[float] = [0.1, 0.2, 0.3],
                      thetas: List[float] = [0, np.pi/4, np.pi/2, 3*np.pi/4]) -> Dict[str, float]:
        """
        Extraer características usando Filtros de Gabor según el marco teórico
        
        Los filtros de Gabor son funciones sinusoidales moduladas por gaussiana
        que analizan texturas en diferentes frecuencias y orientaciones
        
        Args:
            frequencies: Lista de frecuencias a analizar
            thetas: Lista de orientaciones en radianes
        
        Returns:
            Diccionario con características de Gabor
        """
        features = {}
        
        # Normalizar imagen
        normalized = self.gray / 255.0
        
        response_means = []
        response_stds = []
        
        for freq in frequencies:
            for theta in thetas:
                # Aplicar filtro de Gabor
                real, imag = gabor(normalized, frequency=freq, theta=theta)
                
                # Magnitud de la respuesta
                magnitude = np.sqrt(real**2 + imag**2)
                
                response_means.append(np.mean(magnitude))
                response_stds.append(np.std(magnitude))
                
                # Características por frecuencia y orientación
                angle_deg = int(np.degrees(theta))
                features[f'gabor_f{freq:.1f}_theta{angle_deg}_mean'] = float(np.mean(magnitude))
                features[f'gabor_f{freq:.1f}_theta{angle_deg}_std'] = float(np.std(magnitude))
        
        # Estadísticos globales
        features['gabor_response_mean'] = float(np.mean(response_means))
        features['gabor_response_std'] = float(np.mean(response_stds))
        features['gabor_response_max'] = float(np.max(response_means))
        features['gabor_response_min'] = float(np.min(response_means))
        
        return features
    
    # ==================== TRANSFORMADA WAVELET ====================
    
    def wavelet_features(self, wavelet: str = 'db4', level: int = 3) -> Dict[str, float]:
        """
        Extraer características usando Transformada Wavelet según el marco teórico
        
        La Transformada Wavelet descompone la imagen en aproximación y detalles
        (horizontal, vertical y diagonal) mediante análisis multi-resolución
        
        Args:
            wavelet: Tipo de wavelet ('db4', 'haar', 'sym', etc.)
            level: Nivel de descomposición
        
        Returns:
            Diccionario con características wavelet
        """
        features = {}
        
        # Descomposición wavelet 2D
        coeffs = pywt.wavedec2(self.gray, wavelet, level=level)
        
        # Aproximación (nivel más bajo)
        cA = coeffs[0]
        features['wavelet_approx_mean'] = float(np.mean(cA))
        features['wavelet_approx_std'] = float(np.std(cA))
        features['wavelet_approx_energy'] = float(np.sum(cA**2))
        
        # Detalles en cada nivel
        for i, (cH, cV, cD) in enumerate(coeffs[1:], 1):
            # Horizontal
            features[f'wavelet_detail_H_level{i}_mean'] = float(np.mean(np.abs(cH)))
            features[f'wavelet_detail_H_level{i}_std'] = float(np.std(cH))
            features[f'wavelet_detail_H_level{i}_energy'] = float(np.sum(cH**2))
            
            # Vertical
            features[f'wavelet_detail_V_level{i}_mean'] = float(np.mean(np.abs(cV)))
            features[f'wavelet_detail_V_level{i}_std'] = float(np.std(cV))
            features[f'wavelet_detail_V_level{i}_energy'] = float(np.sum(cV**2))
            
            # Diagonal
            features[f'wavelet_detail_D_level{i}_mean'] = float(np.mean(np.abs(cD)))
            features[f'wavelet_detail_D_level{i}_std'] = float(np.std(cD))
            features[f'wavelet_detail_D_level{i}_energy'] = float(np.sum(cD**2))
        
        # Entropía de los coeficientes
        all_coeffs = np.concatenate([cA.flatten()] + 
                                    [c.flatten() for detail in coeffs[1:] for c in detail])
        hist, _ = np.histogram(all_coeffs, bins=256, density=True)
        hist = hist[hist > 0]
        features['wavelet_entropy'] = float(-np.sum(hist * np.log2(hist)))
        
        return features
    
    # ==================== UTILIDADES ====================
    
    def _empty_keypoint_features(self, method: str) -> Dict[str, any]:
        """
        Retornar características vacías cuando no se detectan puntos clave
        
        Args:
            method: Nombre del método ('sift', 'surf', 'orb', 'kaze')
        
        Returns:
            Diccionario con valores por defecto
        """
        return {
            f'{method}_keypoints_count': 0,
            f'{method}_descriptor_mean': 0.0,
            f'{method}_descriptor_std': 0.0,
            f'{method}_descriptor_dim': 0,
            f'{method}_response_mean': 0.0,
            f'{method}_size_mean': 0.0,
        }
    
    # ==================== EXTRACCIÓN COMPLETA ====================
    
    def extract_all_features(self, include_descriptors: bool = False) -> Dict[str, any]:
        """
        Extraer todas las características avanzadas
        
        Args:
            include_descriptors: Si True, incluye descriptores completos (puede ser muy grande)
        
        Returns:
            Diccionario completo con todas las características
        """
        features = {}
        
        print("Extrayendo HOG...")
        hog_feats = self.hog_features()
        if not include_descriptors:
            hog_feats.pop('hog_descriptor', None)
            hog_feats.pop('hog_image', None)
        features.update(hog_feats)
        
        print("Extrayendo SIFT...")
        features.update(self.sift_features())
        
        print("Extrayendo SURF...")
        features.update(self.surf_features())
        
        print("Extrayendo ORB...")
        features.update(self.orb_features())
        
        print("Extrayendo KAZE...")
        features.update(self.kaze_features())
        
        print("Extrayendo Gabor...")
        features.update(self.gabor_features())
        
        print("Extrayendo Wavelet...")
        features.update(self.wavelet_features())
        
        return features


def extract_advanced_features_from_image(image_path: str, include_descriptors: bool = False) -> Dict[str, any]:
    """
    Función auxiliar para extraer características avanzadas de una imagen
    
    Args:
        image_path: Ruta a la imagen
        include_descriptors: Si True, incluye descriptores completos
    
    Returns:
        Diccionario con todas las características avanzadas
    """
    extractor = AdvancedFeatureExtractor(image_path)
    return extractor.extract_all_features(include_descriptors=include_descriptors)


if __name__ == "__main__":
    # Ejemplo de uso
    import os
    import json
    
    example_image = r"Product detection.v1i.tensorflow\train\6_jpg.rf.db80ebbc29f320df00355717d6f5c045.jpg"
    
    if os.path.exists(example_image):
        print("Extrayendo características avanzadas...")
        extractor = AdvancedFeatureExtractor(example_image)
        features = extractor.extract_all_features(include_descriptors=False)
        
        print(json.dumps({k: v for k, v in list(features.items())[:20]}, indent=2))
        print(f"\nTotal de características extraídas: {len(features)}")
    else:
        print(f"Imagen de ejemplo no encontrada: {example_image}")
