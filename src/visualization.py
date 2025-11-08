"""
Visualization module for time series anomaly detection results.

This module provides comprehensive plotting capabilities for visualizing
anomaly detection results using both static (matplotlib) and interactive (plotly) plots.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from loguru import logger


class AnomalyVisualizer:
    """Comprehensive visualization class for anomaly detection results."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the visualizer with configuration parameters.
        
        Args:
            config: Configuration dictionary containing visualization parameters
        """
        self.config = config['visualization']
        self.figure_size = tuple(self.config['figure_size'])
        self.dpi = self.config['dpi']
        self.style = self.config['style']
        
        # Set matplotlib style
        plt.style.use(self.style)
        
    def plot_detection_results(self, results: Dict[str, Any], 
                             save_path: Optional[str] = None) -> None:
        """
        Create comprehensive visualization of anomaly detection results.
        
        Args:
            results: Dictionary containing detection results from pipeline
            save_path: Optional path to save the plot
        """
        signal = results['signal']
        true_anomalies = results.get('true_anomalies', [])
        detections = results['detections']
        
        # Create subplots
        n_methods = len(detections)
        fig, axes = plt.subplots(n_methods + 1, 1, figsize=self.figure_size, 
                                dpi=self.dpi, sharex=True)
        
        if n_methods == 0:
            axes = [axes]
        
        # Plot original signal with true anomalies
        ax = axes[0]
        ax.plot(signal, 'b-', linewidth=1.5, label='Signal')
        if true_anomalies:
            ax.scatter(true_anomalies, [signal[i] for i in true_anomalies], 
                      color='red', s=100, marker='x', linewidth=3, 
                      label='True Anomalies', zorder=5)
        ax.set_title('Original Signal with True Anomalies', fontsize=14, fontweight='bold')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot detection results for each method
        method_names = {
            'statistical': 'Rolling Z-Score',
            'autoencoder': 'Autoencoder',
            'lstm_autoencoder': 'LSTM Autoencoder',
            'isolation_forest': 'Isolation Forest'
        }
        
        colors = ['green', 'orange', 'purple', 'brown']
        
        for i, (method, result) in enumerate(detections.items()):
            ax = axes[i + 1]
            detected_anomalies = result['anomalies']
            
            # Plot signal
            ax.plot(signal, 'b-', linewidth=1, alpha=0.7, label='Signal')
            
            # Plot detected anomalies
            if len(detected_anomalies) > 0:
                ax.scatter(detected_anomalies, [signal[i] for i in detected_anomalies], 
                          color=colors[i % len(colors)], s=80, marker='o', 
                          label=f'Detected Anomalies ({len(detected_anomalies)})', 
                          zorder=5)
            
            # Plot true anomalies for comparison
            if true_anomalies:
                ax.scatter(true_anomalies, [signal[i] for i in true_anomalies], 
                          color='red', s=60, marker='x', linewidth=2, 
                          label='True Anomalies', zorder=6, alpha=0.8)
            
            method_name = method_names.get(method, method.title())
            ax.set_title(f'{method_name} Detection Results', fontsize=12)
            ax.set_ylabel('Value')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        ax.set_xlabel('Time Index')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_interactive_results(self, results: Dict[str, Any], 
                               save_path: Optional[str] = None) -> go.Figure:
        """
        Create interactive Plotly visualization of anomaly detection results.
        
        Args:
            results: Dictionary containing detection results from pipeline
            save_path: Optional path to save the HTML plot
            
        Returns:
            Plotly figure object
        """
        signal = results['signal']
        true_anomalies = results.get('true_anomalies', [])
        detections = results['detections']
        
        # Create subplots
        n_methods = len(detections)
        fig = make_subplots(
            rows=n_methods + 1, cols=1,
            subplot_titles=['Original Signal'] + 
                          [f'{method.title()} Detection' for method in detections.keys()],
            vertical_spacing=0.08
        )
        
        # Plot original signal
        fig.add_trace(
            go.Scatter(
                x=list(range(len(signal))),
                y=signal,
                mode='lines',
                name='Signal',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Add true anomalies
        if true_anomalies:
            fig.add_trace(
                go.Scatter(
                    x=true_anomalies,
                    y=[signal[i] for i in true_anomalies],
                    mode='markers',
                    name='True Anomalies',
                    marker=dict(color='red', size=10, symbol='x')
                ),
                row=1, col=1
            )
        
        # Plot detection results for each method
        method_colors = {
            'statistical': 'green',
            'autoencoder': 'orange',
            'lstm_autoencoder': 'purple',
            'isolation_forest': 'brown'
        }
        
        for i, (method, result) in enumerate(detections.items()):
            row = i + 2
            detected_anomalies = result['anomalies']
            color = method_colors.get(method, 'gray')
            
            # Plot signal
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(signal))),
                    y=signal,
                    mode='lines',
                    name='Signal',
                    line=dict(color='blue', width=1),
                    opacity=0.7,
                    showlegend=False
                ),
                row=row, col=1
            )
            
            # Plot detected anomalies
            if len(detected_anomalies) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=detected_anomalies,
                        y=[signal[i] for i in detected_anomalies],
                        mode='markers',
                        name=f'{method.title()} Detected',
                        marker=dict(color=color, size=8),
                        showlegend=False
                    ),
                    row=row, col=1
                )
            
            # Plot true anomalies for comparison
            if true_anomalies:
                fig.add_trace(
                    go.Scatter(
                        x=true_anomalies,
                        y=[signal[i] for i in true_anomalies],
                        mode='markers',
                        name='True Anomalies',
                        marker=dict(color='red', size=6, symbol='x'),
                        showlegend=False
                    ),
                    row=row, col=1
                )
        
        # Update layout
        fig.update_layout(
            height=200 * (n_methods + 1),
            title_text="Time Series Anomaly Detection Results",
            title_x=0.5,
            showlegend=True
        )
        
        # Update x-axis labels
        for i in range(1, n_methods + 2):
            fig.update_xaxes(title_text="Time Index", row=i, col=1)
            fig.update_yaxes(title_text="Value", row=i, col=1)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive plot saved to {save_path}")
        
        return fig
    
    def plot_evaluation_metrics(self, evaluation: Dict[str, Dict[str, float]], 
                              save_path: Optional[str] = None) -> None:
        """
        Plot evaluation metrics comparison across different methods.
        
        Args:
            evaluation: Dictionary containing evaluation metrics
            save_path: Optional path to save the plot
        """
        if not evaluation:
            logger.warning("No evaluation metrics to plot")
            return
        
        # Prepare data for plotting
        methods = list(evaluation.keys())
        metrics = ['precision', 'recall', 'f1_score']
        
        # Create DataFrame for easier plotting
        data = []
        for method in methods:
            for metric in metrics:
                data.append({
                    'Method': method.title(),
                    'Metric': metric.replace('_', ' ').title(),
                    'Score': evaluation[method][metric]
                })
        
        df = pd.DataFrame(data)
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=self.figure_size, dpi=self.dpi)
        
        # Pivot for grouped bar chart
        pivot_df = df.pivot(index='Method', columns='Metric', values='Score')
        
        # Plot grouped bars
        pivot_df.plot(kind='bar', ax=ax, width=0.8)
        
        ax.set_title('Anomaly Detection Performance Comparison', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Detection Method')
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1)
        ax.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Evaluation plot saved to {save_path}")
        
        plt.show()
    
    def plot_score_distributions(self, results: Dict[str, Any], 
                               save_path: Optional[str] = None) -> None:
        """
        Plot score distributions for different detection methods.
        
        Args:
            results: Dictionary containing detection results
            save_path: Optional path to save the plot
        """
        detections = results['detections']
        
        # Create subplots for each method that has scores
        methods_with_scores = {k: v for k, v in detections.items() 
                             if 'scores' in v and v['scores'] is not None}
        
        if not methods_with_scores:
            logger.warning("No score data available for plotting")
            return
        
        n_methods = len(methods_with_scores)
        fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 5), 
                                dpi=self.dpi)
        
        if n_methods == 1:
            axes = [axes]
        
        for i, (method, result) in enumerate(methods_with_scores.items()):
            scores = result['scores']
            anomalies = result['anomalies']
            
            ax = axes[i]
            
            # Plot histogram of all scores
            ax.hist(scores, bins=30, alpha=0.7, color='blue', 
                   label='All Scores', density=True)
            
            # Highlight anomaly scores
            if len(anomalies) > 0:
                anomaly_scores = [scores[i] for i in anomalies if i < len(scores)]
                if anomaly_scores:
                    ax.hist(anomaly_scores, bins=30, alpha=0.8, color='red', 
                           label='Anomaly Scores', density=True)
            
            ax.set_title(f'{method.title()} Score Distribution')
            ax.set_xlabel('Score')
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Score distribution plot saved to {save_path}")
        
        plt.show()
