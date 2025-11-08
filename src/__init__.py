"""
Time Series Anomaly Detection Package

A comprehensive package for detecting anomalies in time series data using
multiple state-of-the-art methods including statistical approaches,
machine learning, and deep learning techniques.
"""

__version__ = "1.0.0"
__author__ = "Time Series Analysis Team"

from .anomaly_detection import (
    DataGenerator,
    StatisticalAnomalyDetector,
    AutoencoderAnomalyDetector,
    LSTMAutoencoderAnomalyDetector,
    IsolationForestAnomalyDetector,
    AnomalyDetectionPipeline
)

from .visualization import AnomalyVisualizer

__all__ = [
    "DataGenerator",
    "StatisticalAnomalyDetector", 
    "AutoencoderAnomalyDetector",
    "LSTMAutoencoderAnomalyDetector",
    "IsolationForestAnomalyDetector",
    "AnomalyDetectionPipeline",
    "AnomalyVisualizer"
]
