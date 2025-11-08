"""
Main script for time series anomaly detection demonstration.

This script demonstrates the comprehensive anomaly detection pipeline
with multiple methods and visualization capabilities.
"""

import sys
import os
from pathlib import Path
import numpy as np
import yaml
from loguru import logger

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from anomaly_detection import AnomalyDetectionPipeline
from visualization import AnomalyVisualizer


def setup_logging(config: dict) -> None:
    """Setup logging configuration."""
    log_config = config.get('logging', {})
    logger.remove()  # Remove default handler
    
    # Add console handler
    logger.add(
        sys.stdout,
        level=log_config.get('level', 'INFO'),
        format=log_config.get('format', "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    )
    
    # Add file handler
    log_file = log_config.get('file', 'logs/anomaly_detection.log')
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_file,
        level=log_config.get('level', 'INFO'),
        format=log_config.get('format', "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"),
        rotation="10 MB"
    )


def main():
    """Main function to run the anomaly detection pipeline."""
    # Load configuration
    config_path = Path(__file__).parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    setup_logging(config)
    
    logger.info("Starting Time Series Anomaly Detection Pipeline")
    
    try:
        # Initialize pipeline
        pipeline = AnomalyDetectionPipeline(str(config_path))
        visualizer = AnomalyVisualizer(config)
        
        # Run detection
        logger.info("Running anomaly detection...")
        results = pipeline.run_detection()
        
        # Display results summary
        logger.info("Detection Results Summary:")
        for method, result in results['detections'].items():
            n_detected = len(result['anomalies'])
            logger.info(f"  {method.title()}: {n_detected} anomalies detected")
        
        # Display evaluation metrics if available
        if 'evaluation' in results and results['evaluation']:
            logger.info("Performance Metrics:")
            for method, metrics in results['evaluation'].items():
                logger.info(f"  {method.title()}: "
                          f"Precision={metrics['precision']:.3f}, "
                          f"Recall={metrics['recall']:.3f}, "
                          f"F1={metrics['f1_score']:.3f}")
        
        # Create visualizations
        logger.info("Creating visualizations...")
        
        # Static plots
        visualizer.plot_detection_results(
            results, 
            save_path="data/processed/detection_results.png"
        )
        
        # Interactive plots
        fig = visualizer.plot_interactive_results(
            results,
            save_path="data/processed/interactive_results.html"
        )
        
        # Evaluation metrics plot
        if 'evaluation' in results and results['evaluation']:
            visualizer.plot_evaluation_metrics(
                results['evaluation'],
                save_path="data/processed/evaluation_metrics.png"
            )
        
        # Score distributions plot
        visualizer.plot_score_distributions(
            results,
            save_path="data/processed/score_distributions.png"
        )
        
        logger.info("Pipeline completed successfully!")
        logger.info("Results saved to data/processed/ directory")
        
        # Print summary
        print("\n" + "="*60)
        print("ANOMALY DETECTION RESULTS SUMMARY")
        print("="*60)
        print(f"Signal length: {len(results['signal'])} points")
        print(f"True anomalies: {len(results.get('true_anomalies', []))}")
        print("\nDetection Results:")
        for method, result in results['detections'].items():
            print(f"  {method.title()}: {len(result['anomalies'])} anomalies")
        
        if 'evaluation' in results and results['evaluation']:
            print("\nPerformance Metrics:")
            for method, metrics in results['evaluation'].items():
                print(f"  {method.title()}: "
                      f"P={metrics['precision']:.3f}, "
                      f"R={metrics['recall']:.3f}, "
                      f"F1={metrics['f1_score']:.3f}")
        
        print("\nFiles generated:")
        print("  - data/processed/detection_results.png")
        print("  - data/processed/interactive_results.html")
        if 'evaluation' in results and results['evaluation']:
            print("  - data/processed/evaluation_metrics.png")
        print("  - data/processed/score_distributions.png")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
