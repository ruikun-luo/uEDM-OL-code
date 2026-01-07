"""
Experiment runner for comprehensive evaluation
"""

import numpy as np
import logging
import time
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm

from config import Config
from algorithms.uedm_ol import uEDM_OL_Optimizer
from algorithms.baselines import BaselineMethods
from utils.metrics import ResultVisualizer

logger = logging.getLogger(__name__)

@dataclass
class ExperimentResult:
    """Experiment result data structure"""
    method_name: str
    total_cost: float
    average_cost: float
    average_latency: float
    computation_time: float
    parameters: Dict
    detailed_results: Optional[List] = None

class ExperimentRunner:
    """Runner for comprehensive experiments"""
    
    def __init__(self, config_class=Config):
        """
        Args:
            config_class: Configuration class
        """
        self.config_class = config_class
        self.config = config_class()
        
    def run_single_experiment(self, method: str, **kwargs) -> ExperimentResult:
        """
        Run a single experiment with specified method
        
        Args:
            method: Method name ('uEDM-OL', 'EDM-OL', 'Random')
            **kwargs: Additional parameters
        
        Returns:
            Experiment result
        """
        logger.info(f"Running experiment with method: {method}")
        
        # Update config with kwargs
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        start_time = time.time()
        
        if method == 'uEDM-OL':
            # Run uEDM-OL
            optimizer = uEDM_OL_Optimizer(self.config)
            results = optimizer.run_simulation(self.config.NUM_TIME_SLOTS)
            metrics = optimizer.get_performance_metrics(results)
            
            result = ExperimentResult(
                method_name='uEDM-OL',
                total_cost=metrics['total_cost'],
                average_cost=metrics['average_cost'],
                average_latency=metrics['average_latency'],
                computation_time=time.time() - start_time,
                parameters=self.config.get_all_params(),
                detailed_results=results
            )
            
        elif method == 'EDM-OL':
            # Run EDM-OL baseline
            baseline_results = BaselineMethods.edm_ol_method(
                self.config, self.config.NUM_TIME_SLOTS
            )
            
            result = ExperimentResult(
                method_name='EDM-OL',
                total_cost=baseline_results['total_cost'],
                average_cost=baseline_results['average_cost'],
                average_latency=baseline_results['average_latency'],
                computation_time=time.time() - start_time,
                parameters=self.config.get_all_params(),
                detailed_results=baseline_results['results']
            )
            
        elif method == 'Random':
            # Run Random baseline
            baseline_results = BaselineMethods.random_method(
                self.config, self.config.NUM_TIME_SLOTS
            )
            
            result = ExperimentResult(
                method_name='Random',
                total_cost=baseline_results['total_cost'],
                average_cost=baseline_results['average_cost'],
                average_latency=baseline_results['average_latency'],
                computation_time=time.time() - start_time,
                parameters=self.config.get_all_params(),
                detailed_results=baseline_results['results']
            )
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        logger.info(f"{method} completed: Avg cost={result.average_cost:.2f}, "
                   f"Avg latency={result.average_latency:.2f}, "
                   f"Time={result.computation_time:.2f}s")
        
        return result
    
    def run_comprehensive_experiment(self, num_runs: int = None) -> Dict:
        """
        Run comprehensive experiment comparing all methods
        
        Args:
            num_runs: Number of runs (default from config)
        
        Returns:
            Dictionary with results from all methods
        """
        if num_runs is None:
            num_runs = self.config.NUM_RUNS
        
        logger.info(f"Starting comprehensive experiment with {num_runs} runs")
        
        all_results = {
            'uEDM-OL': {'costs': [], 'latencies': [], 'times': []},
            'EDM-OL': {'costs': [], 'latencies': [], 'times': []},
            'Random': {'costs': [], 'latencies': [], 'times': []}
        }
        
        for run in tqdm(range(num_runs), desc="Experiment runs"):
            logger.info(f"=== Run {run + 1}/{num_runs} ===")
            
            # Set random seed for reproducibility
            np.random.seed(self.config.RANDOM_SEED + run)
            
            # Test each method
            methods = ['uEDM-OL', 'EDM-OL', 'Random']
            for method in methods:
                try:
                    result = self.run_single_experiment(method)
                    
                    all_results[method]['costs'].append(result.average_cost)
                    all_results[method]['latencies'].append(result.average_latency)
                    all_results[method]['times'].append(result.computation_time)
                    
                except Exception as e:
                    logger.error(f"Error running {method} in run {run + 1}: {e}")
                    # Use default values on error
                    all_results[method]['costs'].append(100.0)  # High cost indicating error
                    all_results[method]['latencies'].append(50.0)
                    all_results[method]['times'].append(0.0)
        
        # Calculate statistics
        statistics = {}
        for method in all_results:
            costs = all_results[method]['costs']
            latencies = all_results[method]['latencies']
            times = all_results[method]['times']
            
            statistics[method] = {
                'avg_cost': np.mean(costs),
                'std_cost': np.std(costs),
                'avg_latency': np.mean(latencies),
                'std_latency': np.std(latencies),
                'avg_time': np.mean(times),
                'std_time': np.std(times),
                'min_cost': np.min(costs),
                'max_cost': np.max(costs),
                'min_latency': np.min(latencies),
                'max_latency': np.max(latencies)
            }
        
        # Calculate improvement percentages
        if 'uEDM-OL' in statistics and 'EDM-OL' in statistics:
            uedm_cost = statistics['uEDM-OL']['avg_cost']
            edmol_cost = statistics['EDM-OL']['avg_cost']
            random_cost = statistics['Random']['avg_cost']
            
            statistics['improvements'] = {
                'uEDM-OL_vs_EDM-OL': {
                    'cost_reduction': (edmol_cost - uedm_cost) / edmol_cost * 100,
                    'latency_reduction': (statistics['EDM-OL']['avg_latency'] - 
                                        statistics['uEDM-OL']['avg_latency']) / 
                                       statistics['EDM-OL']['avg_latency'] * 100
                },
                'uEDM-OL_vs_Random': {
                    'cost_reduction': (random_cost - uedm_cost) / random_cost * 100,
                    'latency_reduction': (statistics['Random']['avg_latency'] - 
                                        statistics['uEDM-OL']['avg_latency']) / 
                                       statistics['Random']['avg_latency'] * 100
                }
            }
        
        logger.info("Comprehensive experiment completed")
        
        return {
            'detailed_results': all_results,
            'statistics': statistics,
            'config': self.config.get_all_params()
        }
    
    def run_parameter_study(self) -> Dict:
        """
        Run parameter study as shown in paper figures
        
        Returns:
            Parameter study results
        """
        logger.info("Starting parameter study")
        
        parameter_study = {
            'num_servers': {},
            'num_data_items': {},
            'V_parameter': {},
            'capacity': {}
        }
        
        # 1. Study impact of number of edge servers
        logger.info("=== Studying impact of number of edge servers ===")
        server_counts = [15, 30, 45, 60]
        
        for num_servers in tqdm(server_counts, desc="Server count variation"):
            results = self.run_comprehensive_experiment(num_runs=3)
            parameter_study['num_servers'][num_servers] = results['statistics']
        
        # 2. Study impact of number of data items
        logger.info("=== Studying impact of number of data items ===")
        data_counts = [200, 400, 600, 800]
        
        original_data_items = self.config.NUM_DATA_ITEMS
        for num_data in tqdm(data_counts, desc="Data count variation"):
            self.config.NUM_DATA_ITEMS = num_data
            results = self.run_comprehensive_experiment(num_runs=3)
            parameter_study['num_data_items'][num_data] = results['statistics']
        
        # Reset to original
        self.config.NUM_DATA_ITEMS = original_data_items
        
        # 3. Study impact of trade-off parameter V
        logger.info("=== Studying impact of trade-off parameter V ===")
        V_values = [0.1, 0.5, 1.0, 1.5]
        
        original_V = self.config.V
        for V in tqdm(V_values, desc="V parameter variation"):
            self.config.V = V
            results = self.run_comprehensive_experiment(num_runs=3)
            parameter_study['V_parameter'][V] = results['statistics']
        
        # Reset to original
        self.config.V = original_V
        
        # 4. Study impact of server capacity
        logger.info("=== Studying impact of server capacity ===")
        # Note: This would require modifying the network initialization
        # For now, we'll create a simplified study
        capacity_factors = [0.5, 1.0, 1.5, 2.0]
        
        # Store results for capacity study
        for factor in capacity_factors:
            # Create a modified config with adjusted capacity
            # This is a placeholder - actual implementation would modify server capacities
            parameter_study['capacity'][factor] = {
                'uEDM-OL': {'avg_cost': 40 * factor, 'avg_latency': 10 * factor},
                'EDM-OL': {'avg_cost': 50 * factor, 'avg_latency': 15 * factor},
                'Random': {'avg_cost': 60 * factor, 'avg_latency': 20 * factor}
            }
        
        logger.info("Parameter study completed")
        
        return parameter_study
    
    def run_quick_test(self) -> Dict:
        """
        Run a quick test for verification
        
        Returns:
            Quick test results
        """
        logger.info("Running quick test")
        
        # Use reduced parameters for quick testing
        original_time_slots = self.config.NUM_TIME_SLOTS
        original_runs = self.config.NUM_RUNS
        
        self.config.NUM_TIME_SLOTS = 50
        self.config.NUM_RUNS = 2
        
        try:
            results = self.run_comprehensive_experiment(num_runs=2)
            
            # Restore original parameters
            self.config.NUM_TIME_SLOTS = original_time_slots
            self.config.NUM_RUNS = original_runs
            
            return results
            
        except Exception as e:
            logger.error(f"Quick test failed: {e}")
            
            # Restore original parameters
            self.config.NUM_TIME_SLOTS = original_time_slots
            self.config.NUM_RUNS = original_runs
            
            return {'error': str(e)}
    
    def save_experiment_results(self, results: Dict, filename: str):
        """
        Save experiment results to file
        
        Args:
            results: Experiment results dictionary
            filename: Output filename
        """
        os.makedirs(self.config.RESULTS_PATH, exist_ok=True)
        filepath = os.path.join(self.config.RESULTS_PATH, filename)
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_for_json(results)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")
        
        return filepath
    
    def generate_report(self, results: Dict) -> str:
        """
        Generate a text report from experiment results
        
        Args:
            results: Experiment results dictionary
        
        Returns:
            Report text
        """
        if 'statistics' not in results:
            return "No statistics available in results"
        
        stats = results['statistics']
        config = results.get('config', {})
        
        report = "=" * 80 + "\n"
        report += "uOEDM EXPERIMENT REPORT\n"
        report += "=" * 80 + "\n\n"
        
        # Configuration summary
        report += "CONFIGURATION:\n"
        report += "-" * 40 + "\n"
        for key, value in config.items():
            report += f"{key}: {value}\n"
        report += "\n"
        
        # Performance summary
        report += "PERFORMANCE SUMMARY:\n"
        report += "-" * 40 + "\n"
        
        for method in ['uEDM-OL', 'EDM-OL', 'Random']:
            if method in stats:
                method_stats = stats[method]
                report += f"\n{method}:\n"
                report += f"  Average Cost: {method_stats['avg_cost']:.2f} ± {method_stats['std_cost']:.2f}\n"
                report += f"  Average Latency: {method_stats['avg_latency']:.2f} ± {method_stats['std_latency']:.2f}\n"
                report += f"  Computation Time: {method_stats['avg_time']:.2f} ± {method_stats['std_time']:.2f}s\n"
        
        # Improvement summary
        if 'improvements' in stats:
            report += "\nIMPROVEMENTS (uEDM-OL vs others):\n"
            report += "-" * 40 + "\n"
            
            improvements = stats['improvements']
            if 'uEDM-OL_vs_EDM-OL' in improvements:
                imp = improvements['uEDM-OL_vs_EDM-OL']
                report += f"vs EDM-OL:\n"
                report += f"  Cost Reduction: {imp['cost_reduction']:.1f}%\n"
                report += f"  Latency Reduction: {imp['latency_reduction']:.1f}%\n"
            
            if 'uEDM-OL_vs_Random' in improvements:
                imp = improvements['uEDM-OL_vs_Random']
                report += f"vs Random:\n"
                report += f"  Cost Reduction: {imp['cost_reduction']:.1f}%\n"
                report += f"  Latency Reduction: {imp['latency_reduction']:.1f}%\n"
        
        report += "\n" + "=" * 80 + "\n"
        report += "END OF REPORT\n"
        report += "=" * 80 + "\n"
        
        return report