"""
Streamlit web interface for time series anomaly detection.

This module provides an interactive web interface for exploring anomaly detection
results, comparing different methods, and visualizing time series data.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml
from pathlib import Path
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from anomaly_detection import AnomalyDetectionPipeline
from visualization import AnomalyVisualizer


def load_config() -> dict:
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_synthetic_data_controls() -> dict:
    """Create controls for synthetic data generation."""
    st.sidebar.header("Data Generation Parameters")
    
    n_points = st.sidebar.slider("Number of Points", 100, 500, 200)
    noise_scale = st.sidebar.slider("Noise Scale", 0.1, 1.0, 0.2, 0.1)
    seed = st.sidebar.number_input("Random Seed", 0, 1000, 42)
    
    st.sidebar.subheader("Anomaly Injection")
    n_anomalies = st.sidebar.slider("Number of Anomalies", 1, 10, 3)
    
    anomaly_positions = []
    anomaly_magnitudes = []
    
    for i in range(n_anomalies):
        col1, col2 = st.sidebar.columns(2)
        with col1:
            pos = st.number_input(f"Position {i+1}", 0, n_points-1, 
                                min(50 + i*50, n_points-1), key=f"pos_{i}")
        with col2:
            mag = st.number_input(f"Magnitude {i+1}", -5.0, 5.0, 
                                3.0 if i == 0 else -2.0 if i == 1 else 2.5, 
                                0.5, key=f"mag_{i}")
        
        anomaly_positions.append(pos)
        anomaly_magnitudes.append(mag)
    
    return {
        'n_points': n_points,
        'noise_scale': noise_scale,
        'seed': seed,
        'anomaly_positions': anomaly_positions,
        'anomaly_magnitudes': anomaly_magnitudes
    }


def create_model_controls() -> dict:
    """Create controls for model parameters."""
    st.sidebar.header("Model Parameters")
    
    # Statistical method
    st.sidebar.subheader("Statistical Method")
    rolling_window = st.sidebar.slider("Rolling Window", 5, 50, 10)
    z_threshold = st.sidebar.slider("Z-Score Threshold", 1.0, 5.0, 3.0, 0.1)
    
    # Autoencoder
    st.sidebar.subheader("Autoencoder")
    ae_seq_len = st.sidebar.slider("Sequence Length", 10, 50, 20)
    ae_hidden_dim = st.sidebar.slider("Hidden Dimension", 8, 64, 16)
    ae_epochs = st.sidebar.slider("Epochs", 10, 200, 50)
    
    # LSTM Autoencoder
    st.sidebar.subheader("LSTM Autoencoder")
    lstm_seq_len = st.sidebar.slider("LSTM Sequence Length", 10, 50, 20)
    lstm_hidden_dim = st.sidebar.slider("LSTM Hidden Dimension", 32, 128, 64)
    lstm_epochs = st.sidebar.slider("LSTM Epochs", 20, 300, 100)
    
    # Isolation Forest
    st.sidebar.subheader("Isolation Forest")
    contamination = st.sidebar.slider("Contamination", 0.01, 0.3, 0.1, 0.01)
    
    return {
        'rolling_window': rolling_window,
        'z_threshold': z_threshold,
        'ae_seq_len': ae_seq_len,
        'ae_hidden_dim': ae_hidden_dim,
        'ae_epochs': ae_epochs,
        'lstm_seq_len': lstm_seq_len,
        'lstm_hidden_dim': lstm_hidden_dim,
        'lstm_epochs': lstm_epochs,
        'contamination': contamination
    }


def update_config_with_controls(config: dict, data_params: dict, model_params: dict) -> dict:
    """Update configuration with user controls."""
    # Update data parameters
    config['data']['n_points'] = data_params['n_points']
    config['data']['noise_scale'] = data_params['noise_scale']
    config['data']['seed'] = data_params['seed']
    config['data']['anomaly_positions'] = data_params['anomaly_positions']
    config['data']['anomaly_magnitudes'] = data_params['anomaly_magnitudes']
    
    # Update model parameters
    config['models']['rolling_window'] = model_params['rolling_window']
    config['models']['z_score_threshold'] = model_params['z_threshold']
    
    config['models']['autoencoder']['sequence_length'] = model_params['ae_seq_len']
    config['models']['autoencoder']['hidden_dim'] = model_params['ae_hidden_dim']
    config['models']['autoencoder']['epochs'] = model_params['ae_epochs']
    
    config['models']['lstm_autoencoder']['sequence_length'] = model_params['lstm_seq_len']
    config['models']['lstm_autoencoder']['hidden_dim'] = model_params['lstm_hidden_dim']
    config['models']['lstm_autoencoder']['epochs'] = model_params['lstm_epochs']
    
    config['models']['isolation_forest']['contamination'] = model_params['contamination']
    
    return config


def display_results_summary(results: dict):
    """Display summary of detection results."""
    st.header("Detection Results Summary")
    
    detections = results['detections']
    true_anomalies = results.get('true_anomalies', [])
    
    # Create summary table
    summary_data = []
    for method, result in detections.items():
        detected_count = len(result['anomalies'])
        summary_data.append({
            'Method': method.title(),
            'Detected Anomalies': detected_count,
            'True Anomalies': len(true_anomalies) if true_anomalies else 'N/A'
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)
    
    # Display evaluation metrics if available
    if 'evaluation' in results and results['evaluation']:
        st.subheader("Performance Metrics")
        eval_data = []
        for method, metrics in results['evaluation'].items():
            eval_data.append({
                'Method': method.title(),
                'Precision': f"{metrics['precision']:.3f}",
                'Recall': f"{metrics['recall']:.3f}",
                'F1-Score': f"{metrics['f1_score']:.3f}"
            })
        
        eval_df = pd.DataFrame(eval_data)
        st.dataframe(eval_df, use_container_width=True)


def create_interactive_plot(results: dict) -> go.Figure:
    """Create interactive plotly visualization."""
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
    
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Time Series Anomaly Detection",
        page_icon="📈",
        layout="wide"
    )
    
    st.title("Time Series Anomaly Detection Dashboard")
    st.markdown("Interactive exploration of anomaly detection methods for time series data")
    
    # Load base configuration
    config = load_config()
    
    # Create controls
    data_params = create_synthetic_data_controls()
    model_params = create_model_controls()
    
    # Update configuration
    config = update_config_with_controls(config, data_params, model_params)
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.header("Actions")
        if st.button("Run Detection", type="primary"):
            with st.spinner("Running anomaly detection..."):
                # Initialize pipeline
                pipeline = AnomalyDetectionPipeline("config/config.yaml")
                
                # Override config with user parameters
                pipeline.config = config
                
                # Run detection
                results = pipeline.run_detection()
                
                # Store results in session state
                st.session_state['results'] = results
                st.success("Detection completed!")
    
    with col1:
        if 'results' in st.session_state:
            results = st.session_state['results']
            
            # Display results summary
            display_results_summary(results)
            
            # Create and display interactive plot
            st.header("Interactive Visualization")
            fig = create_interactive_plot(results)
            st.plotly_chart(fig, use_container_width=True)
            
            # Additional analysis
            st.header("Additional Analysis")
            
            # Score distributions
            detections = results['detections']
            methods_with_scores = {k: v for k, v in detections.items() 
                                 if 'scores' in v and v['scores'] is not None}
            
            if methods_with_scores:
                st.subheader("Score Distributions")
                
                for method, result in methods_with_scores.items():
                    scores = result['scores']
                    anomalies = result['anomalies']
                    
                    # Create histogram
                    fig_dist = go.Figure()
                    
                    # All scores
                    fig_dist.add_trace(go.Histogram(
                        x=scores,
                        name='All Scores',
                        opacity=0.7,
                        nbinsx=30
                    ))
                    
                    # Anomaly scores
                    if len(anomalies) > 0:
                        anomaly_scores = [scores[i] for i in anomalies if i < len(scores)]
                        if anomaly_scores:
                            fig_dist.add_trace(go.Histogram(
                                x=anomaly_scores,
                                name='Anomaly Scores',
                                opacity=0.8,
                                nbinsx=30
                            ))
                    
                    fig_dist.update_layout(
                        title=f'{method.title()} Score Distribution',
                        xaxis_title='Score',
                        yaxis_title='Count',
                        height=400
                    )
                    
                    st.plotly_chart(fig_dist, use_container_width=True)
            
            # Download results
            st.subheader("Download Results")
            
            # Convert results to downloadable format
            results_df = pd.DataFrame({
                'time_index': range(len(results['signal'])),
                'signal': results['signal'],
                'true_anomaly': [1 if i in results.get('true_anomalies', []) else 0 
                               for i in range(len(results['signal']))]
            })
            
            # Add detection results
            for method, result in detections.items():
                anomaly_col = [1 if i in result['anomalies'] else 0 
                             for i in range(len(results['signal']))]
                results_df[f'{method}_detected'] = anomaly_col
            
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="Download Results as CSV",
                data=csv,
                file_name="anomaly_detection_results.csv",
                mime="text/csv"
            )
        
        else:
            st.info("Click 'Run Detection' to analyze your time series data")
            st.markdown("""
            ### About This Dashboard
            
            This interactive dashboard allows you to:
            
            - **Generate synthetic time series data** with configurable parameters
            - **Inject anomalies** at specific positions with custom magnitudes
            - **Compare multiple detection methods**:
              - Rolling Z-Score (Statistical)
              - Autoencoder (Deep Learning)
              - LSTM Autoencoder (Deep Learning)
              - Isolation Forest (Machine Learning)
            - **Visualize results** with interactive plots
            - **Evaluate performance** with precision, recall, and F1-score metrics
            - **Download results** for further analysis
            
            ### Getting Started
            
            1. Adjust the parameters in the sidebar
            2. Click "Run Detection" to analyze the data
            3. Explore the results and visualizations
            4. Download the results if needed
            """)


if __name__ == "__main__":
    main()
