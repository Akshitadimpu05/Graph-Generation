"""
Results visualization utilities for ATAG-based X-ray report generation.
Includes training curves, attention visualizations, and report generation results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import torch
from PIL import Image
import cv2
from wordcloud import WordCloud
import matplotlib.patches as patches


class ResultsVisualizer:
    """Comprehensive results visualization toolkit."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def plot_training_curves(self, train_metrics: Dict[str, List[float]],
                           val_metrics: Dict[str, List[float]],
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot comprehensive training curves.
        
        Args:
            train_metrics: Training metrics over epochs
            val_metrics: Validation metrics over epochs
            save_path: Path to save the figure
            
        Returns:
            Matplotlib figure
        """
        # Determine number of subplots needed
        metric_groups = {
            'Loss': ['total_loss', 'visual_abnormality_loss', 'visual_attribute_loss', 
                    'graph_abnormality_loss', 'graph_attribute_loss', 'generation_loss'],
            'Classification': ['visual_abnormality_f1', 'graph_abnormality_f1', 
                             'visual_attribute_f1', 'graph_attribute_f1'],
            'Generation': ['bleu1', 'bleu4', 'rouge_l', 'cider'],
            'Clinical': ['clinical_f1', 'clinical_precision', 'clinical_recall']
        }
        
        # Filter available metrics
        available_groups = {}
        for group, metrics in metric_groups.items():
            available_metrics = [m for m in metrics if f'train/{m}' in train_metrics or f'val/{m}' in val_metrics]
            if available_metrics:
                available_groups[group] = available_metrics
        
        num_groups = len(available_groups)
        if num_groups == 0:
            return plt.figure()
        
        # Create subplots
        cols = 2
        rows = (num_groups + 1) // 2
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Plot each group
        for idx, (group_name, metrics) in enumerate(available_groups.items()):
            row = idx // cols
            col = idx % cols
            ax = axes[row, col]
            
            for metric in metrics:
                train_key = f'train/{metric}'
                val_key = f'val/{metric}'
                
                if train_key in train_metrics:
                    epochs = range(1, len(train_metrics[train_key]) + 1)
                    ax.plot(epochs, train_metrics[train_key], 
                           label=f'Train {metric}', linestyle='-', alpha=0.8)
                
                if val_key in val_metrics:
                    epochs = range(1, len(val_metrics[val_key]) + 1)
                    ax.plot(epochs, val_metrics[val_key], 
                           label=f'Val {metric}', linestyle='--', alpha=0.8)
            
            ax.set_title(f'{group_name} Metrics', fontsize=14, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(num_groups, rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_attention_heatmap(self, attention_weights: np.ndarray,
                             node_labels: List[str],
                             generated_tokens: List[str],
                             title: str = "Attention Heatmap",
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot attention weights as heatmap.
        
        Args:
            attention_weights: Attention weights [seq_len, num_nodes]
            node_labels: Labels for graph nodes
            generated_tokens: Generated tokens/words
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(max(12, len(node_labels) * 0.5), 
                                       max(8, len(generated_tokens) * 0.3)))
        
        # Create heatmap
        im = ax.imshow(attention_weights, cmap='YlOrRd', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(range(len(node_labels)))
        ax.set_xticklabels(node_labels, rotation=45, ha='right')
        ax.set_yticks(range(len(generated_tokens)))
        ax.set_yticklabels(generated_tokens)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight', rotation=270, labelpad=15)
        
        # Add text annotations
        for i in range(len(generated_tokens)):
            for j in range(len(node_labels)):
                text = ax.text(j, i, f'{attention_weights[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Graph Nodes')
        ax.set_ylabel('Generated Tokens')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_visual_attention_overlay(self, image: np.ndarray,
                                    attention_map: np.ndarray,
                                    title: str = "Visual Attention",
                                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot visual attention overlay on original image.
        
        Args:
            image: Original image [H, W, 3]
            attention_map: Attention map [H, W]
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention map
        im1 = axes[1].imshow(attention_map, cmap='hot')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Overlay
        axes[2].imshow(image)
        overlay = axes[2].imshow(attention_map, cmap='hot', alpha=0.6)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        plt.colorbar(overlay, ax=axes[2], fraction=0.046, pad=0.04)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_generation_examples(self, examples: List[Dict[str, Any]],
                               num_examples: int = 4,
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot report generation examples with images and attention.
        
        Args:
            examples: List of example dictionaries
            num_examples: Number of examples to show
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        num_examples = min(num_examples, len(examples))
        fig, axes = plt.subplots(num_examples, 3, figsize=(18, 6 * num_examples))
        
        if num_examples == 1:
            axes = axes.reshape(1, -1)
        
        for i, example in enumerate(examples[:num_examples]):
            # Image
            if 'image' in example:
                axes[i, 0].imshow(example['image'])
            axes[i, 0].set_title(f'Example {i+1}: X-ray Image')
            axes[i, 0].axis('off')
            
            # Attention visualization
            if 'attention_map' in example:
                im = axes[i, 1].imshow(example['attention_map'], cmap='hot')
                plt.colorbar(im, ax=axes[i, 1], fraction=0.046, pad=0.04)
            axes[i, 1].set_title('Visual Attention')
            axes[i, 1].axis('off')
            
            # Text comparison
            axes[i, 2].axis('off')
            
            # Reference text
            ref_text = example.get('reference_report', 'No reference available')
            axes[i, 2].text(0.05, 0.8, 'Reference Report:', fontweight='bold', 
                           transform=axes[i, 2].transAxes)
            axes[i, 2].text(0.05, 0.7, self._wrap_text(ref_text, 60), 
                           transform=axes[i, 2].transAxes, fontsize=10)
            
            # Generated text
            gen_text = example.get('generated_report', 'No generation available')
            axes[i, 2].text(0.05, 0.4, 'Generated Report:', fontweight='bold', 
                           transform=axes[i, 2].transAxes)
            axes[i, 2].text(0.05, 0.3, self._wrap_text(gen_text, 60), 
                           transform=axes[i, 2].transAxes, fontsize=10)
            
            # Metrics
            if 'metrics' in example:
                metrics_text = f"BLEU-4: {example['metrics'].get('bleu4', 0):.3f}\n"
                metrics_text += f"ROUGE-L: {example['metrics'].get('rouge_l', 0):.3f}"
                axes[i, 2].text(0.05, 0.1, metrics_text, 
                               transform=axes[i, 2].transAxes, fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_metrics_comparison(self, metrics_dict: Dict[str, Dict[str, float]],
                              title: str = "Model Comparison",
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot comparison of different models/configurations.
        
        Args:
            metrics_dict: Dictionary of {model_name: {metric: value}}
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Convert to DataFrame
        df = pd.DataFrame(metrics_dict).T
        
        # Select key metrics for visualization
        key_metrics = ['bleu4', 'rouge_l', 'cider', 'clinical_f1']
        available_metrics = [m for m in key_metrics if m in df.columns]
        
        if not available_metrics:
            available_metrics = list(df.columns)[:4]  # Take first 4 metrics
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(available_metrics[:4]):
            if i < len(available_metrics):
                df[metric].plot(kind='bar', ax=axes[i], color='skyblue')
                axes[i].set_title(f'{metric.upper()}', fontweight='bold')
                axes[i].set_ylabel('Score')
                axes[i].tick_params(axis='x', rotation=45)
                axes[i].grid(True, alpha=0.3)
            else:
                axes[i].set_visible(False)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_word_cloud(self, reports: List[str],
                         title: str = "Generated Reports Word Cloud",
                         save_path: Optional[str] = None) -> plt.Figure:
        """
        Create word cloud from generated reports.
        
        Args:
            reports: List of report texts
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Combine all reports
        text = ' '.join(reports)
        
        # Create word cloud
        wordcloud = WordCloud(
            width=800, height=400,
            background_color='white',
            max_words=100,
            colormap='viridis'
        ).generate(text)
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_abnormality_predictions(self, predictions: np.ndarray,
                                   targets: np.ndarray,
                                   abnormality_names: List[str],
                                   title: str = "Abnormality Predictions",
                                   save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot abnormality prediction results.
        
        Args:
            predictions: Predicted probabilities [num_samples, num_abnormalities]
            targets: Ground truth labels [num_samples, num_abnormalities]
            abnormality_names: Names of abnormalities
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Compute per-class metrics
        from sklearn.metrics import precision_recall_curve, roc_curve, auc
        
        num_abnormalities = len(abnormality_names)
        cols = 3
        rows = (num_abnormalities + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for i, abnorm_name in enumerate(abnormality_names):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            y_true = targets[:, i]
            y_scores = predictions[:, i]
            
            # ROC curve
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.3f})')
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{abnorm_name.replace("_", " ").title()}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(num_abnormalities, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].set_visible(False)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_dashboard(self, results: Dict[str, Any]) -> go.Figure:
        """
        Create interactive dashboard with multiple visualizations.
        
        Args:
            results: Dictionary containing various results and metrics
            
        Returns:
            Plotly figure with interactive dashboard
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Training Loss', 'Generation Metrics', 
                          'Attention Weights', 'Abnormality Predictions'],
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "heatmap"}, {"type": "scatter"}]]
        )
        
        # Training loss
        if 'train_loss' in results and 'val_loss' in results:
            epochs = list(range(1, len(results['train_loss']) + 1))
            fig.add_trace(
                go.Scatter(x=epochs, y=results['train_loss'], 
                          name='Train Loss', line=dict(color='blue')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=epochs, y=results['val_loss'], 
                          name='Val Loss', line=dict(color='red')),
                row=1, col=1
            )
        
        # Generation metrics
        if 'generation_metrics' in results:
            metrics = results['generation_metrics']
            metric_names = list(metrics.keys())
            metric_values = list(metrics.values())
            
            fig.add_trace(
                go.Bar(x=metric_names, y=metric_values, 
                      name='Generation Metrics'),
                row=1, col=2
            )
        
        # Attention heatmap
        if 'attention_weights' in results:
            fig.add_trace(
                go.Heatmap(
                    z=results['attention_weights'],
                    colorscale='Viridis',
                    name='Attention'
                ),
                row=2, col=1
            )
        
        # Abnormality predictions scatter
        if 'abnormality_predictions' in results and 'abnormality_targets' in results:
            pred = results['abnormality_predictions'].flatten()
            target = results['abnormality_targets'].flatten()
            
            fig.add_trace(
                go.Scatter(
                    x=target, y=pred,
                    mode='markers',
                    name='Predictions',
                    marker=dict(opacity=0.6)
                ),
                row=2, col=2
            )
            
            # Add diagonal line
            fig.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(dash='dash', color='red')
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title="ATAG Model Results Dashboard",
            height=800,
            showlegend=True
        )
        
        return fig
    
    def _wrap_text(self, text: str, width: int) -> str:
        """Wrap text to specified width."""
        import textwrap
        return '\n'.join(textwrap.wrap(text, width=width))


def create_results_visualizer(config: Dict) -> ResultsVisualizer:
    """Factory function to create results visualizer."""
    return ResultsVisualizer(config)
