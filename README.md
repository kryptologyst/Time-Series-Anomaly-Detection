# Time Series Anomaly Detection

A comprehensive Python project for detecting anomalies in time series data using multiple state-of-the-art methods including statistical approaches, machine learning, and deep learning techniques.

## Features

- **Multiple Detection Methods**: Statistical (Rolling Z-Score), Autoencoder, LSTM Autoencoder, and Isolation Forest
- **Interactive Web Interface**: Streamlit-based dashboard for parameter tuning and result exploration
- **Comprehensive Visualization**: Both static (matplotlib) and interactive (plotly) plots
- **Performance Evaluation**: Precision, recall, and F1-score metrics for method comparison
- **Synthetic Data Generation**: Configurable synthetic time series with injected anomalies
- **Modern Architecture**: Type hints, comprehensive docstrings, and PEP8 compliance
- **Extensible Design**: Easy to add new detection methods and evaluation metrics

## Project Structure

```
├── src/                          # Source code
│   ├── anomaly_detection.py     # Main detection algorithms
│   ├── visualization.py         # Plotting and visualization
│   └── streamlit_app.py        # Web interface
├── config/                      # Configuration files
│   └── config.yaml             # Main configuration
├── data/                        # Data storage
│   ├── raw/                     # Raw data files
│   └── processed/              # Processed results
├── models/                      # Model storage
│   └── saved/                  # Saved model files
├── notebooks/                   # Jupyter notebooks
├── tests/                       # Unit tests
│   └── test_anomaly_detection.py
├── main.py                      # Main execution script
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Time-Series-Anomaly-Detection.git
cd Time-Series-Anomaly-Detection
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Run the complete anomaly detection pipeline:

```bash
python main.py
```

This will:
- Generate synthetic time series data with anomalies
- Run all detection methods
- Create visualizations
- Save results to `data/processed/`
- Display performance metrics

### Web Interface

Launch the interactive Streamlit dashboard:

```bash
streamlit run src/streamlit_app.py
```

The web interface allows you to:
- Adjust data generation parameters
- Tune model hyperparameters
- Compare detection methods
- Visualize results interactively
- Download results as CSV

### Programmatic Usage

```python
import yaml
from src.anomaly_detection import AnomalyDetectionPipeline
from src.visualization import AnomalyVisualizer

# Load configuration
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize pipeline
pipeline = AnomalyDetectionPipeline('config/config.yaml')

# Run detection
results = pipeline.run_detection()

# Create visualizations
visualizer = AnomalyVisualizer(config)
visualizer.plot_detection_results(results)
fig = visualizer.plot_interactive_results(results)
```

## Detection Methods

### 1. Statistical Method (Rolling Z-Score)
- **Approach**: Uses rolling window statistics to compute Z-scores
- **Threshold**: Configurable Z-score threshold (default: 3)
- **Pros**: Fast, interpretable, no training required
- **Cons**: Assumes normal distribution, sensitive to window size

### 2. Autoencoder
- **Approach**: Deep learning autoencoder with reconstruction error
- **Architecture**: Fully connected layers with encoder-decoder structure
- **Training**: Learns normal patterns, flags high reconstruction error
- **Pros**: Captures complex patterns, unsupervised
- **Cons**: Requires training, sensitive to hyperparameters

### 3. LSTM Autoencoder
- **Approach**: LSTM-based autoencoder for sequential data
- **Architecture**: Encoder-decoder with LSTM layers
- **Training**: Captures temporal dependencies
- **Pros**: Handles sequential patterns well, memory of past values
- **Cons**: More complex, longer training time

### 4. Isolation Forest
- **Approach**: Ensemble method using random decision trees
- **Principle**: Anomalies are easier to isolate than normal points
- **Training**: Builds isolation trees, computes anomaly scores
- **Pros**: Handles high-dimensional data, robust to outliers
- **Cons**: Less effective for local anomalies

## Configuration

The project uses YAML configuration files for easy parameter tuning. Key configuration sections:

### Data Generation
```yaml
data:
  n_points: 200              # Number of data points
  noise_scale: 0.2           # Noise level
  anomaly_positions: [50, 120, 160]  # Anomaly locations
  anomaly_magnitudes: [3, -2, 2.5]   # Anomaly magnitudes
  seed: 42                   # Random seed
```

### Model Parameters
```yaml
models:
  rolling_window: 10         # Statistical method window
  z_score_threshold: 3       # Z-score threshold
  autoencoder:
    sequence_length: 20      # Input sequence length
    hidden_dim: 16          # Hidden layer size
    latent_dim: 8           # Latent space size
    learning_rate: 0.01     # Learning rate
    epochs: 50              # Training epochs
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_anomaly_detection.py -v
```

The test suite covers:
- Data generation functionality
- All detection methods
- Pipeline integration
- Visualization components
- Error handling

## Performance Evaluation

The project provides comprehensive evaluation metrics:

- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

Results are automatically computed when true anomaly positions are known and displayed in both console output and visualizations.

## Visualization Outputs

The pipeline generates several visualization files:

1. **detection_results.png**: Static comparison of all methods
2. **interactive_results.html**: Interactive plotly visualization
3. **evaluation_metrics.png**: Performance comparison bar chart
4. **score_distributions.png**: Score distribution histograms

## Extending the Project

### Adding New Detection Methods

1. Create a new detector class inheriting from a base interface
2. Implement `fit()` and `detect_anomalies()` methods
3. Add configuration parameters to `config.yaml`
4. Integrate into `AnomalyDetectionPipeline`
5. Add tests in `tests/test_anomaly_detection.py`

### Adding New Evaluation Metrics

1. Extend the `_evaluate_detections()` method
2. Add metric computation logic
3. Update visualization methods
4. Add configuration options

### Custom Data Sources

1. Modify `DataGenerator` class or create new data loader
2. Support different file formats (CSV, JSON, Parquet)
3. Add data preprocessing pipelines
4. Implement data validation

## Dependencies

### Core Libraries
- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning utilities
- **torch**: Deep learning framework

### Time Series Libraries
- **statsmodels**: Statistical modeling
- **pmdarima**: ARIMA modeling
- **prophet**: Facebook's forecasting tool
- **tslearn**: Time series machine learning
- **darts**: Time series forecasting
- **sktime**: Scikit-learn compatible time series

### Visualization
- **matplotlib**: Static plotting
- **seaborn**: Statistical visualization
- **plotly**: Interactive plotting
- **streamlit**: Web interface

### Utilities
- **pyyaml**: Configuration management
- **loguru**: Logging
- **pytest**: Testing framework

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{time_series_anomaly_detection,
  title={Time Series Anomaly Detection},
  author={kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Time-Series-Anomaly-Detection}
}
```

## Acknowledgments

- Built with modern Python data science stack
- Inspired by various anomaly detection research papers
- Uses state-of-the-art libraries and frameworks
- Follows best practices for reproducible research

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed and virtual environment is activated
2. **CUDA Issues**: PyTorch will automatically use CPU if CUDA is not available
3. **Memory Issues**: Reduce batch size or sequence length for large datasets
4. **Configuration Errors**: Check YAML syntax and parameter ranges

### Getting Help

- Check the test files for usage examples
- Review the configuration file for parameter descriptions
- Open an issue for bugs or feature requests
- Consult the documentation of individual libraries for advanced usage
# Time-Series-Anomaly-Detection
