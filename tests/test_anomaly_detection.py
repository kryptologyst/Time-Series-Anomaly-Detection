"""
Unit tests for time series anomaly detection module.

This module contains comprehensive tests for all components of the
anomaly detection pipeline including data generation, preprocessing,
model training, and evaluation.
"""

import pytest
import numpy as np
import pandas as pd
import torch
import yaml
from pathlib import Path
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from anomaly_detection import (
    DataGenerator,
    StatisticalAnomalyDetector,
    AutoencoderAnomalyDetector,
    LSTMAutoencoderAnomalyDetector,
    IsolationForestAnomalyDetector,
    AnomalyDetectionPipeline
)
from visualization import AnomalyVisualizer


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return {
        'data': {
            'n_points': 100,
            'noise_scale': 0.2,
            'anomaly_positions': [20, 50, 80],
            'anomaly_magnitudes': [2, -1.5, 3],
            'seed': 42
        },
        'models': {
            'rolling_window': 10,
            'z_score_threshold': 3,
            'autoencoder': {
                'sequence_length': 15,
                'hidden_dim': 16,
                'latent_dim': 8,
                'learning_rate': 0.01,
                'epochs': 10
            },
            'lstm_autoencoder': {
                'sequence_length': 15,
                'hidden_dim': 32,
                'num_layers': 2,
                'learning_rate': 0.001,
                'epochs': 20,
                'batch_size': 16
            },
            'isolation_forest': {
                'contamination': 0.1,
                'random_state': 42
            }
        },
        'visualization': {
            'figure_size': [10, 6],
            'dpi': 100,
            'style': 'default'
        },
        'logging': {
            'level': 'INFO',
            'format': '{time} | {level} | {message}',
            'file': 'test.log'
        }
    }


@pytest.fixture
def sample_signal():
    """Create a sample time series signal for testing."""
    np.random.seed(42)
    time = np.arange(0, 100, 1)
    signal = np.sin(0.1 * time) + np.random.normal(scale=0.2, size=len(time))
    # Inject anomalies
    signal[20] += 2
    signal[50] -= 1.5
    signal[80] += 3
    return signal, [20, 50, 80]


class TestDataGenerator:
    """Test cases for DataGenerator class."""
    
    def test_data_generator_initialization(self, sample_config):
        """Test DataGenerator initialization."""
        generator = DataGenerator(sample_config)
        assert generator.n_points == 100
        assert generator.noise_scale == 0.2
        assert generator.anomaly_positions == [20, 50, 80]
        assert generator.anomaly_magnitudes == [2, -1.5, 3]
        assert generator.seed == 42
    
    def test_generate_signal(self, sample_config):
        """Test signal generation."""
        generator = DataGenerator(sample_config)
        time, signal, true_anomalies = generator.generate_signal()
        
        assert len(time) == 100
        assert len(signal) == 100
        assert len(true_anomalies) == 3
        assert all(pos in true_anomalies for pos in [20, 50, 80])
    
    def test_generate_signal_reproducibility(self, sample_config):
        """Test that signal generation is reproducible."""
        generator = DataGenerator(sample_config)
        _, signal1, _ = generator.generate_signal()
        _, signal2, _ = generator.generate_signal()
        
        np.testing.assert_array_equal(signal1, signal2)


class TestStatisticalAnomalyDetector:
    """Test cases for StatisticalAnomalyDetector class."""
    
    def test_statistical_detector_initialization(self, sample_config):
        """Test StatisticalAnomalyDetector initialization."""
        detector = StatisticalAnomalyDetector(sample_config)
        assert detector.window == 10
        assert detector.threshold == 3
    
    def test_detect_anomalies(self, sample_config, sample_signal):
        """Test statistical anomaly detection."""
        detector = StatisticalAnomalyDetector(sample_config)
        signal, true_anomalies = sample_signal
        
        anomaly_indices, z_scores = detector.detect_anomalies(signal)
        
        assert isinstance(anomaly_indices, np.ndarray)
        assert isinstance(z_scores, np.ndarray)
        assert len(z_scores) == len(signal)
        assert len(anomaly_indices) >= 0
    
    def test_detect_anomalies_with_known_anomalies(self, sample_config):
        """Test detection with known anomalies."""
        detector = StatisticalAnomalyDetector(sample_config)
        
        # Create signal with obvious anomaly
        signal = np.random.normal(0, 0.1, 50)
        signal[25] = 10  # Obvious anomaly
        
        anomaly_indices, z_scores = detector.detect_anomalies(signal)
        
        assert 25 in anomaly_indices


class TestAutoencoderAnomalyDetector:
    """Test cases for AutoencoderAnomalyDetector class."""
    
    def test_autoencoder_detector_initialization(self, sample_config):
        """Test AutoencoderAnomalyDetector initialization."""
        detector = AutoencoderAnomalyDetector(sample_config)
        assert detector.seq_len == 15
        assert detector.hidden_dim == 16
        assert detector.latent_dim == 8
        assert detector.lr == 0.01
        assert detector.epochs == 10
    
    def test_create_sequences(self, sample_config):
        """Test sequence creation."""
        detector = AutoencoderAnomalyDetector(sample_config)
        data = np.random.randn(50)
        sequences = detector._create_sequences(data)
        
        expected_length = len(data) - detector.seq_len
        assert len(sequences) == expected_length
        assert sequences.shape[1] == detector.seq_len
    
    def test_fit_and_detect(self, sample_config, sample_signal):
        """Test autoencoder training and detection."""
        detector = AutoencoderAnomalyDetector(sample_config)
        signal, true_anomalies = sample_signal
        
        # Train the model
        detector.fit(signal)
        assert detector.model is not None
        
        # Detect anomalies
        anomaly_indices, errors = detector.detect_anomalies(signal)
        
        assert isinstance(anomaly_indices, np.ndarray)
        assert isinstance(errors, np.ndarray)
        assert len(errors) > 0


class TestLSTMAutoencoderAnomalyDetector:
    """Test cases for LSTMAutoencoderAnomalyDetector class."""
    
    def test_lstm_detector_initialization(self, sample_config):
        """Test LSTMAutoencoderAnomalyDetector initialization."""
        detector = LSTMAutoencoderAnomalyDetector(sample_config)
        assert detector.seq_len == 15
        assert detector.hidden_dim == 32
        assert detector.num_layers == 2
        assert detector.lr == 0.001
        assert detector.epochs == 20
        assert detector.batch_size == 16
    
    def test_fit_and_detect(self, sample_config, sample_signal):
        """Test LSTM autoencoder training and detection."""
        detector = LSTMAutoencoderAnomalyDetector(sample_config)
        signal, true_anomalies = sample_signal
        
        # Train the model
        detector.fit(signal)
        assert detector.model is not None
        
        # Detect anomalies
        anomaly_indices, errors = detector.detect_anomalies(signal)
        
        assert isinstance(anomaly_indices, np.ndarray)
        assert isinstance(errors, np.ndarray)
        assert len(errors) > 0


class TestIsolationForestAnomalyDetector:
    """Test cases for IsolationForestAnomalyDetector class."""
    
    def test_isolation_forest_initialization(self, sample_config):
        """Test IsolationForestAnomalyDetector initialization."""
        detector = IsolationForestAnomalyDetector(sample_config)
        assert detector.contamination == 0.1
        assert detector.random_state == 42
    
    def test_fit_and_detect(self, sample_config, sample_signal):
        """Test Isolation Forest training and detection."""
        detector = IsolationForestAnomalyDetector(sample_config)
        signal, true_anomalies = sample_signal
        
        # Train the model
        detector.fit(signal)
        
        # Detect anomalies
        anomaly_indices, scores = detector.detect_anomalies(signal)
        
        assert isinstance(anomaly_indices, np.ndarray)
        assert isinstance(scores, np.ndarray)
        assert len(scores) == len(signal)


class TestAnomalyDetectionPipeline:
    """Test cases for AnomalyDetectionPipeline class."""
    
    def test_pipeline_initialization(self, sample_config):
        """Test AnomalyDetectionPipeline initialization."""
        # Create temporary config file
        config_path = Path("test_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        try:
            pipeline = AnomalyDetectionPipeline(str(config_path))
            assert pipeline.config == sample_config
            assert pipeline.statistical_detector is not None
            assert pipeline.autoencoder_detector is not None
            assert pipeline.lstm_detector is not None
            assert pipeline.isolation_forest_detector is not None
            assert pipeline.data_generator is not None
        finally:
            config_path.unlink()
    
    def test_run_detection(self, sample_config):
        """Test complete pipeline execution."""
        # Create temporary config file
        config_path = Path("test_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        try:
            pipeline = AnomalyDetectionPipeline(str(config_path))
            results = pipeline.run_detection()
            
            assert 'signal' in results
            assert 'true_anomalies' in results
            assert 'detections' in results
            assert 'evaluation' in results
            
            # Check that all methods produced results
            expected_methods = ['statistical', 'autoencoder', 'lstm_autoencoder', 'isolation_forest']
            for method in expected_methods:
                assert method in results['detections']
                assert 'anomalies' in results['detections'][method]
                assert 'scores' in results['detections'][method]
            
            # Check evaluation metrics
            for method in expected_methods:
                assert method in results['evaluation']
                assert 'precision' in results['evaluation'][method]
                assert 'recall' in results['evaluation'][method]
                assert 'f1_score' in results['evaluation'][method]
                
        finally:
            config_path.unlink()
    
    def test_run_detection_with_custom_signal(self, sample_config, sample_signal):
        """Test pipeline with custom input signal."""
        # Create temporary config file
        config_path = Path("test_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        try:
            pipeline = AnomalyDetectionPipeline(str(config_path))
            signal, true_anomalies = sample_signal
            
            results = pipeline.run_detection(signal=signal, true_anomalies=true_anomalies)
            
            assert np.array_equal(results['signal'], signal)
            assert results['true_anomalies'] == true_anomalies
            
        finally:
            config_path.unlink()


class TestAnomalyVisualizer:
    """Test cases for AnomalyVisualizer class."""
    
    def test_visualizer_initialization(self, sample_config):
        """Test AnomalyVisualizer initialization."""
        visualizer = AnomalyVisualizer(sample_config)
        assert visualizer.figure_size == (10, 6)
        assert visualizer.dpi == 100
        assert visualizer.style == 'default'
    
    def test_plot_detection_results(self, sample_config, sample_signal):
        """Test detection results plotting."""
        visualizer = AnomalyVisualizer(sample_config)
        signal, true_anomalies = sample_signal
        
        # Create mock results
        results = {
            'signal': signal,
            'true_anomalies': true_anomalies,
            'detections': {
                'statistical': {
                    'anomalies': np.array([20, 50]),
                    'scores': np.random.randn(len(signal))
                },
                'autoencoder': {
                    'anomalies': np.array([20, 80]),
                    'scores': np.random.randn(len(signal) - 15)
                }
            }
        }
        
        # This should not raise an exception
        visualizer.plot_detection_results(results)
    
    def test_plot_interactive_results(self, sample_config, sample_signal):
        """Test interactive results plotting."""
        visualizer = AnomalyVisualizer(sample_config)
        signal, true_anomalies = sample_signal
        
        # Create mock results
        results = {
            'signal': signal,
            'true_anomalies': true_anomalies,
            'detections': {
                'statistical': {
                    'anomalies': np.array([20, 50]),
                    'scores': np.random.randn(len(signal))
                }
            }
        }
        
        # This should return a plotly figure
        fig = visualizer.plot_interactive_results(results)
        assert fig is not None


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_pipeline(self, sample_config):
        """Test complete end-to-end pipeline."""
        # Create temporary config file
        config_path = Path("test_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        try:
            # Initialize pipeline
            pipeline = AnomalyDetectionPipeline(str(config_path))
            
            # Run detection
            results = pipeline.run_detection()
            
            # Verify results structure
            assert isinstance(results, dict)
            assert 'signal' in results
            assert 'detections' in results
            assert 'evaluation' in results
            
            # Verify signal properties
            signal = results['signal']
            assert isinstance(signal, np.ndarray)
            assert len(signal) == sample_config['data']['n_points']
            
            # Verify detections for each method
            for method in ['statistical', 'autoencoder', 'lstm_autoencoder', 'isolation_forest']:
                assert method in results['detections']
                detection = results['detections'][method]
                assert 'anomalies' in detection
                assert 'scores' in detection
                assert isinstance(detection['anomalies'], np.ndarray)
            
            # Verify evaluation metrics
            for method in ['statistical', 'autoencoder', 'lstm_autoencoder', 'isolation_forest']:
                assert method in results['evaluation']
                metrics = results['evaluation'][method]
                assert 'precision' in metrics
                assert 'recall' in metrics
                assert 'f1_score' in metrics
                assert 0 <= metrics['precision'] <= 1
                assert 0 <= metrics['recall'] <= 1
                assert 0 <= metrics['f1_score'] <= 1
                
        finally:
            config_path.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
