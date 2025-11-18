"""
Módulo de Evaluación y Comparación de Modelos
Compara el desempeño entre modelo preentrenado y CNN personalizada
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import json


class ModelComparator:
    """
    Comparador de modelos para análisis de desempeño
    """
    
    def __init__(self):
        """Inicializar comparador"""
        self.models_metrics = {}
        self.models_reports = {}
    
    def add_model_results(self, model_name: str, metrics: dict, 
                         classification_report: dict, confusion_matrix: np.ndarray):
        """
        Agregar resultados de un modelo
        
        Args:
            model_name: Nombre del modelo
            metrics: Diccionario con métricas (loss, accuracy, precision, recall)
            classification_report: Reporte de clasificación
            confusion_matrix: Matriz de confusión
        """
        self.models_metrics[model_name] = metrics
        self.models_reports[model_name] = {
            'classification_report': classification_report,
            'confusion_matrix': confusion_matrix
        }
        print(f"✓ Resultados agregados para: {model_name}")
    
    def compare_metrics(self, save_path: str = 'results') -> pd.DataFrame:
        """
        Comparar métricas entre modelos
        
        Args:
            save_path: Directorio para guardar comparación
        
        Returns:
            DataFrame con comparación
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        # Crear DataFrame de comparación
        comparison_data = []
        
        for model_name, metrics in self.models_metrics.items():
            row = {'Model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Guardar como CSV
        csv_path = Path(save_path) / 'models_comparison.csv'
        df_comparison.to_csv(csv_path, index=False)
        
        # Guardar como Excel
        excel_path = Path(save_path) / 'models_comparison.xlsx'
        df_comparison.to_excel(excel_path, index=False)
        
        print("\n" + "="*60)
        print("COMPARACIÓN DE MODELOS")
        print("="*60)
        print(df_comparison.to_string(index=False))
        print(f"\n✓ Comparación guardada en: {save_path}")
        
        return df_comparison
    
    def plot_metrics_comparison(self, save_path: str = 'results'):
        """
        Graficar comparación de métricas
        
        Args:
            save_path: Directorio para guardar gráficas
        """
        metrics_to_plot = ['accuracy', 'precision', 'recall']
        
        # Preparar datos
        models = list(self.models_metrics.keys())
        metrics_data = {metric: [] for metric in metrics_to_plot}
        
        for model in models:
            for metric in metrics_to_plot:
                value = self.models_metrics[model].get(metric, 
                       self.models_metrics[model].get(f'val_{metric}', 0))
                metrics_data[metric].append(value)
        
        # Crear gráfica
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, metric in enumerate(metrics_to_plot):
            axes[idx].bar(models, metrics_data[metric], color=['#3498db', '#2ecc71'])
            axes[idx].set_title(f'{metric.capitalize()} Comparison', fontsize=14, fontweight='bold')
            axes[idx].set_ylabel(metric.capitalize())
            axes[idx].set_ylim([0, 1])
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Agregar valores sobre las barras
            for i, v in enumerate(metrics_data[metric]):
                axes[idx].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        save_file = Path(save_path) / 'metrics_comparison.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Gráfica de comparación guardada: {save_file}")
    
    def plot_classification_reports_comparison(self, class_names: List[str], 
                                              save_path: str = 'results'):
        """
        Comparar reportes de clasificación por clase
        
        Args:
            class_names: Lista de nombres de clases
            save_path: Directorio para guardar gráfica
        """
        # Encontrar clases comunes en todos los reportes
        models = list(self.models_reports.keys())
        common_classes = set(class_names)
        
        for model in models:
            report = self.models_reports[model]['classification_report']
            # Obtener solo las clases que están en el reporte (excluir accuracy, macro avg, etc.)
            report_classes = set([k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']])
            common_classes = common_classes.intersection(report_classes)
        
        if not common_classes:
            print("⚠️  No hay clases comunes entre los modelos para comparar")
            return
        
        common_classes = sorted(list(common_classes))
        print(f"Clases comunes para comparación: {len(common_classes)} - {common_classes}")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        metrics = ['precision', 'recall', 'f1-score']
        
        for idx, metric in enumerate(metrics):
            data = []
            
            for model in models:
                report = self.models_reports[model]['classification_report']
                values = [report[cls][metric] for cls in common_classes]
                data.append(values)
            
            x = np.arange(len(common_classes))
            width = 0.35 if len(models) == 2 else 0.25
            
            for i, model in enumerate(models):
                offset = width * (i - len(models)/2 + 0.5)
                axes[idx].bar(x + offset, data[i], width, label=model)
            
            axes[idx].set_xlabel('Classes')
            axes[idx].set_ylabel(metric.capitalize())
            axes[idx].set_title(f'{metric.capitalize()} by Class')
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(common_classes, rotation=45, ha='right')
            axes[idx].legend()
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        save_file = Path(save_path) / 'classification_reports_comparison.png'
        plt.savefig(save_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Comparación por clase guardada: {save_file}")
    
    def generate_comparison_report(self, save_path: str = 'results'):
        """
        Generar reporte completo de comparación en formato texto
        
        Args:
            save_path: Directorio para guardar reporte
        """
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("REPORTE COMPARATIVO DE MODELOS")
        report_lines.append("="*80)
        report_lines.append("")
        
        # Comparación general
        report_lines.append("1. MÉTRICAS GENERALES")
        report_lines.append("-" * 80)
        
        for model_name, metrics in self.models_metrics.items():
            report_lines.append(f"\n{model_name.upper()}:")
            for metric, value in metrics.items():
                report_lines.append(f"  - {metric:.<40} {value:.4f}")
        
        report_lines.append("\n" + "="*80)
        
        # Mejor modelo por métrica
        report_lines.append("\n2. MEJOR MODELO POR MÉTRICA")
        report_lines.append("-" * 80)
        
        metrics_list = list(next(iter(self.models_metrics.values())).keys())
        
        for metric in metrics_list:
            best_model = max(self.models_metrics.items(), 
                           key=lambda x: x[1].get(metric, 0))
            report_lines.append(f"\n{metric.upper()}:")
            report_lines.append(f"  Mejor: {best_model[0]} ({best_model[1][metric]:.4f})")
        
        report_lines.append("\n" + "="*80)
        
        # Conclusiones
        report_lines.append("\n3. CONCLUSIONES")
        report_lines.append("-" * 80)
        
        # Determinar modelo ganador basado en compile_metrics (que es accuracy)
        if 'compile_metrics' in metrics_list:
            accuracy_scores = {model: metrics.get('compile_metrics', 0)
                              for model, metrics in self.models_metrics.items()}
        else:
            accuracy_scores = {model: metrics.get('accuracy', metrics.get('val_accuracy', 0))
                              for model, metrics in self.models_metrics.items()}
        
        best_model = max(accuracy_scores.items(), key=lambda x: x[1])
        
        report_lines.append(f"\nMejor modelo general: {best_model[0]}")
        report_lines.append(f"Accuracy: {best_model[1]:.4f}")
        
        # Diferencia con segundo lugar
        sorted_models = sorted(accuracy_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_models) > 1:
            diff = sorted_models[0][1] - sorted_models[1][1]
            report_lines.append(f"Ventaja sobre segundo lugar: {diff:.4f} ({diff*100:.2f}%)")
        
        # Comparación de parámetros (si está disponible)
        report_lines.append("\n" + "="*80)
        
        # Guardar reporte
        report_path = Path(save_path) / 'comparison_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        # Imprimir en consola
        print('\n'.join(report_lines))
        print(f"\n✓ Reporte completo guardado en: {report_path}")
    
    def export_to_excel(self, save_path: str = 'results'):
        """
        Exportar toda la comparación a un archivo Excel con múltiples hojas
        
        Args:
            save_path: Directorio para guardar archivo
        """
        excel_path = Path(save_path) / 'complete_model_comparison.xlsx'
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Hoja 1: Comparación general
            df_comparison = pd.DataFrame([
                {'Model': model, **metrics}
                for model, metrics in self.models_metrics.items()
            ])
            df_comparison.to_excel(writer, sheet_name='General Metrics', index=False)
            
            # Hoja 2-N: Reportes de clasificación por modelo
            for model_name, report_data in self.models_reports.items():
                report = report_data['classification_report']
                df_report = pd.DataFrame(report).transpose()
                sheet_name = f'{model_name}_Report'[:31]  # Límite de Excel
                df_report.to_excel(writer, sheet_name=sheet_name)
        
        print(f"✓ Comparación completa exportada: {excel_path}")


def compare_two_models(model1_name: str, model1_metrics: dict, model1_report: dict, model1_cm: np.ndarray,
                      model2_name: str, model2_metrics: dict, model2_report: dict, model2_cm: np.ndarray,
                      class_names: List[str],
                      save_path: str = 'results'):
    """
    Función auxiliar para comparar dos modelos
    
    Args:
        model1_name: Nombre del primer modelo
        model1_metrics: Métricas del primer modelo
        model1_report: Reporte del primer modelo
        model1_cm: Matriz de confusión del primer modelo
        model2_name: Nombre del segundo modelo
        model2_metrics: Métricas del segundo modelo
        model2_report: Reporte del segundo modelo
        model2_cm: Matriz de confusión del segundo modelo
        class_names: Lista de nombres de clases
        save_path: Directorio para guardar resultados
    """
    comparator = ModelComparator()
    
    comparator.add_model_results(model1_name, model1_metrics, model1_report, model1_cm)
    comparator.add_model_results(model2_name, model2_metrics, model2_report, model2_cm)
    
    comparator.compare_metrics(save_path)
    comparator.plot_metrics_comparison(save_path)
    comparator.plot_classification_reports_comparison(class_names, save_path)
    comparator.generate_comparison_report(save_path)
    comparator.export_to_excel(save_path)
    
    print("\n" + "="*60)
    print("COMPARACIÓN COMPLETADA")
    print("="*60)


if __name__ == "__main__":
    print("Este módulo debe ser importado y usado desde otro script")
