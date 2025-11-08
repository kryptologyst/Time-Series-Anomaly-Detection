"""
Time Series Anomaly Detection Module

This module provides comprehensive anomaly detection capabilities for time series data
using multiple approaches including statistical methods, machine learning, and deep learning.
"""

from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from loguru import logger
import yaml
from pathlib import Path


class DataGenerator:
    """Generate synthetic time series data with anomalies for testing purposes."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the data generator with configuration parameters.
        
        Args:
            config: Configuration dictionary containing data generation parameters
        """
        self.config = config
        self.n_points = config['data']['n_points']
        self.noise_scale = config['data']['noise_scale']
        self.anomaly_positions = config['data']['anomaly_positions']
        self.anomaly_magnitudes = config['data']['anomaly_magnitudes']
        self.seed = config['data']['seed']
        
    def generate_signal(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Generate synthetic time series signal with injected anomalies.
        
        Returns:
            Tuple containing:
            - time: Time indices
            - signal: Generated signal values
            - true_anomalies: List of indices where anomalies were injected
        """
        np.random.seed(self.seed)
        time = np.arange(0, self.n_points, 1)
        
        # Generate base signal with trend and seasonality
        signal = (np.sin(0.1 * time) + 
                 0.5 * np.sin(0.05 * time) + 
                 np.random.normal(scale=self.noise_scale, size=len(time)))
        
        # Inject anomalies
        true_anomalies = []
        for pos, mag in zip(self.anomaly_positions, self.anomaly_magnitudes):
            if pos < len(signal):
                signal[pos] += mag
                true_anomalies.append(pos)
        
        logger.info(f"Generated signal with {len(true_anomalies)} injected anomalies")
        return time, signal, true_anomalies


class StatisticalAnomalyDetector:
    """Statistical methods for anomaly detection using rolling statistics."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the statistical anomaly detector.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.window = config['models']['rolling_window']
        self.threshold = config['models']['z_score_threshold']
        
    def detect_anomalies(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using rolling Z-score method.
        
        Args:
            signal: Input time series signal
            
        Returns:
            Tuple containing:
            - anomaly_indices: Indices where anomalies were detected
            - z_scores: Computed Z-scores for the entire signal
        """
        signal_series = pd.Series(signal)
        rolling_mean = signal_series.rolling(window=self.window).mean()
        rolling_std = signal_series.rolling(window=self.window).std()
        
        z_scores = (signal - rolling_mean) / rolling_std
        anomaly_indices = np.where(np.abs(z_scores) > self.threshold)[0]
        
        logger.info(f"Statistical method detected {len(anomaly_indices)} anomalies")
        return anomaly_indices, z_scores.values


class AutoencoderAnomalyDetector:
    """Deep learning-based anomaly detection using autoencoders."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the autoencoder anomaly detector.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config['models']['autoencoder']
        self.seq_len = self.config['sequence_length']
        self.hidden_dim = self.config['hidden_dim']
        self.latent_dim = self.config['latent_dim']
        self.lr = self.config['learning_rate']
        self.epochs = self.config['epochs']
        
        self.scaler = MinMaxScaler()
        self.model = None
        
    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sequences for training the autoencoder."""
        X = []
        for i in range(len(data) - self.seq_len):
            X.append(data[i:i+self.seq_len])
        return np.array(X)
    
    def _build_model(self) -> nn.Module:
        """Build the autoencoder model architecture."""
        class Autoencoder(nn.Module):
            def __init__(self, seq_len: int, hidden_dim: int, latent_dim: int):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(seq_len, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim)
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, seq_len)
                )
                
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                encoded = self.encoder(x)
                return self.decoder(encoded)
        
        return Autoencoder(self.seq_len, self.hidden_dim, self.latent_dim)
    
    def fit(self, signal: np.ndarray) -> None:
        """
        Train the autoencoder on the input signal.
        
        Args:
            signal: Input time series signal for training
        """
        # Scale the data
        signal_scaled = self.scaler.fit_transform(signal.reshape(-1, 1)).flatten()
        
        # Create sequences
        X = self._create_sequences(signal_scaled)
        X_tensor = torch.FloatTensor(X)
        
        # Build and train model
        self.model = self._build_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        
        logger.info("Training autoencoder...")
        for epoch in range(self.epochs):
            self.model.train()
            output = self.model(X_tensor)
            loss = criterion(output, X_tensor)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")
    
    def detect_anomalies(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using reconstruction error.
        
        Args:
            signal: Input time series signal
            
        Returns:
            Tuple containing:
            - anomaly_indices: Indices where anomalies were detected
            - reconstruction_errors: Reconstruction errors for each sequence
        """
        if self.model is None:
            raise ValueError("Model must be trained before detecting anomalies")
        
        # Scale the data
        signal_scaled = self.scaler.transform(signal.reshape(-1, 1)).flatten()
        
        # Create sequences
        X = self._create_sequences(signal_scaled)
        X_tensor = torch.FloatTensor(X)
        
        # Compute reconstruction error
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_tensor).numpy()
            errors = np.mean((X - recon) ** 2, axis=1)
        
        # Threshold and detect anomalies
        threshold = np.percentile(errors, 95)
        anomaly_indices = np.where(errors > threshold)[0]
        
        # Adjust indices to account for sequence length
        anomaly_indices += self.seq_len
        
        logger.info(f"Autoencoder detected {len(anomaly_indices)} anomalies")
        return anomaly_indices, errors


class LSTMAutoencoderAnomalyDetector:
    """LSTM-based autoencoder for anomaly detection."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the LSTM autoencoder anomaly detector.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config['models']['lstm_autoencoder']
        self.seq_len = self.config['sequence_length']
        self.hidden_dim = self.config['hidden_dim']
        self.num_layers = self.config['num_layers']
        self.lr = self.config['learning_rate']
        self.epochs = self.config['epochs']
        self.batch_size = self.config['batch_size']
        
        self.scaler = MinMaxScaler()
        self.model = None
        
    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sequences for training the LSTM autoencoder."""
        X = []
        for i in range(len(data) - self.seq_len):
            X.append(data[i:i+self.seq_len])
        return np.array(X)
    
    def _build_model(self) -> nn.Module:
        """Build the LSTM autoencoder model architecture."""
        class LSTMAutoencoder(nn.Module):
            def __init__(self, seq_len: int, hidden_dim: int, num_layers: int):
                super().__init__()
                self.seq_len = seq_len
                self.hidden_dim = hidden_dim
                self.num_layers = num_layers
                
                # Encoder
                self.encoder = nn.LSTM(1, hidden_dim, num_layers, batch_first=True)
                self.encoder_fc = nn.Linear(hidden_dim, hidden_dim // 2)
                
                # Decoder
                self.decoder_fc = nn.Linear(hidden_dim // 2, hidden_dim)
                self.decoder = nn.LSTM(hidden_dim, 1, num_layers, batch_first=True)
                
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Encoder
                encoded, _ = self.encoder(x)
                encoded = encoded[:, -1, :]  # Take last output
                encoded = self.encoder_fc(encoded)
                
                # Decoder
                decoded = self.decoder_fc(encoded)
                decoded = decoded.unsqueeze(1).repeat(1, self.seq_len, 1)
                decoded, _ = self.decoder(decoded)
                
                return decoded
        
        return LSTMAutoencoder(self.seq_len, self.hidden_dim, self.num_layers)
    
    def fit(self, signal: np.ndarray) -> None:
        """
        Train the LSTM autoencoder on the input signal.
        
        Args:
            signal: Input time series signal for training
        """
        # Scale the data
        signal_scaled = self.scaler.fit_transform(signal.reshape(-1, 1)).flatten()
        
        # Create sequences
        X = self._create_sequences(signal_scaled)
        X_tensor = torch.FloatTensor(X).unsqueeze(-1)  # Add feature dimension
        
        # Build and train model
        self.model = self._build_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        
        logger.info("Training LSTM autoencoder...")
        for epoch in range(self.epochs):
            self.model.train()
            output = self.model(X_tensor)
            loss = criterion(output, X_tensor)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")
    
    def detect_anomalies(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using LSTM reconstruction error.
        
        Args:
            signal: Input time series signal
            
        Returns:
            Tuple containing:
            - anomaly_indices: Indices where anomalies were detected
            - reconstruction_errors: Reconstruction errors for each sequence
        """
        if self.model is None:
            raise ValueError("Model must be trained before detecting anomalies")
        
        # Scale the data
        signal_scaled = self.scaler.transform(signal.reshape(-1, 1)).flatten()
        
        # Create sequences
        X = self._create_sequences(signal_scaled)
        X_tensor = torch.FloatTensor(X).unsqueeze(-1)
        
        # Compute reconstruction error
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_tensor).numpy()
            errors = np.mean((X_tensor.numpy() - recon) ** 2, axis=(1, 2))
        
        # Threshold and detect anomalies
        threshold = np.percentile(errors, 95)
        anomaly_indices = np.where(errors > threshold)[0]
        
        # Adjust indices to account for sequence length
        anomaly_indices += self.seq_len
        
        logger.info(f"LSTM autoencoder detected {len(anomaly_indices)} anomalies")
        return anomaly_indices, errors


class IsolationForestAnomalyDetector:
    """Isolation Forest-based anomaly detection."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Isolation Forest anomaly detector.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config['models']['isolation_forest']
        self.contamination = self.config['contamination']
        self.random_state = self.config['random_state']
        
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state
        )
        
    def fit(self, signal: np.ndarray) -> None:
        """
        Train the Isolation Forest model.
        
        Args:
            signal: Input time series signal for training
        """
        # Reshape for sklearn
        X = signal.reshape(-1, 1)
        self.model.fit(X)
        logger.info("Isolation Forest model trained")
    
    def detect_anomalies(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using Isolation Forest.
        
        Args:
            signal: Input time series signal
            
        Returns:
            Tuple containing:
            - anomaly_indices: Indices where anomalies were detected
            - anomaly_scores: Anomaly scores for the entire signal
        """
        X = signal.reshape(-1, 1)
        anomaly_scores = self.model.decision_function(X)
        predictions = self.model.predict(X)
        
        # Convert predictions (-1 for anomaly, 1 for normal) to boolean
        anomaly_indices = np.where(predictions == -1)[0]
        
        logger.info(f"Isolation Forest detected {len(anomaly_indices)} anomalies")
        return anomaly_indices, anomaly_scores


class AnomalyDetectionPipeline:
    """Main pipeline for comprehensive anomaly detection."""
    
    def __init__(self, config_path: str):
        """
        Initialize the anomaly detection pipeline.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize detectors
        self.statistical_detector = StatisticalAnomalyDetector(self.config)
        self.autoencoder_detector = AutoencoderAnomalyDetector(self.config)
        self.lstm_detector = LSTMAutoencoderAnomalyDetector(self.config)
        self.isolation_forest_detector = IsolationForestAnomalyDetector(self.config)
        
        # Initialize data generator
        self.data_generator = DataGenerator(self.config)
        
    def run_detection(self, signal: Optional[np.ndarray] = None, 
                     true_anomalies: Optional[List[int]] = None) -> Dict[str, Any]:
        """
        Run comprehensive anomaly detection using all methods.
        
        Args:
            signal: Input signal (if None, generates synthetic data)
            true_anomalies: True anomaly positions (for evaluation)
            
        Returns:
            Dictionary containing detection results from all methods
        """
        if signal is None:
            _, signal, true_anomalies = self.data_generator.generate_signal()
        
        results = {
            'signal': signal,
            'true_anomalies': true_anomalies,
            'detections': {}
        }
        
        # Statistical method
        stat_anomalies, stat_scores = self.statistical_detector.detect_anomalies(signal)
        results['detections']['statistical'] = {
            'anomalies': stat_anomalies,
            'scores': stat_scores
        }
        
        # Autoencoder method
        self.autoencoder_detector.fit(signal)
        ae_anomalies, ae_scores = self.autoencoder_detector.detect_anomalies(signal)
        results['detections']['autoencoder'] = {
            'anomalies': ae_anomalies,
            'scores': ae_scores
        }
        
        # LSTM Autoencoder method
        self.lstm_detector.fit(signal)
        lstm_anomalies, lstm_scores = self.lstm_detector.detect_anomalies(signal)
        results['detections']['lstm_autoencoder'] = {
            'anomalies': lstm_anomalies,
            'scores': lstm_scores
        }
        
        # Isolation Forest method
        self.isolation_forest_detector.fit(signal)
        if_anomalies, if_scores = self.isolation_forest_detector.detect_anomalies(signal)
        results['detections']['isolation_forest'] = {
            'anomalies': if_anomalies,
            'scores': if_scores
        }
        
        # Evaluate performance if true anomalies are provided
        if true_anomalies is not None:
            results['evaluation'] = self._evaluate_detections(results['detections'], true_anomalies)
        
        return results
    
    def _evaluate_detections(self, detections: Dict[str, Any], 
                           true_anomalies: List[int]) -> Dict[str, Dict[str, float]]:
        """
        Evaluate detection performance against true anomalies.
        
        Args:
            detections: Dictionary containing detection results
            true_anomalies: List of true anomaly indices
            
        Returns:
            Dictionary containing evaluation metrics for each method
        """
        evaluation = {}
        
        for method, result in detections.items():
            detected_anomalies = result['anomalies']
            
            # Create binary arrays for evaluation
            true_binary = np.zeros(len(self.data_generator.n_points))
            pred_binary = np.zeros(len(self.data_generator.n_points))
            
            for idx in true_anomalies:
                if idx < len(true_binary):
                    true_binary[idx] = 1
            
            for idx in detected_anomalies:
                if idx < len(pred_binary):
                    pred_binary[idx] = 1
            
            # Calculate metrics
            precision = precision_score(true_binary, pred_binary, zero_division=0)
            recall = recall_score(true_binary, pred_binary, zero_division=0)
            f1 = f1_score(true_binary, pred_binary, zero_division=0)
            
            evaluation[method] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
        
        return evaluation
