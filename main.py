"""
Main entry point for uOEDM system
"""

import argparse
import logging
import json
import os
import numpy as np
from datetime import datetime

from config import Config
from experiments.runner import ExperimentRunner
from utils.metrics import ResultVisualizer

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format=Config.LOG_FORMAT,
        handlers=[
            logging.FileHandler(f'uoedm_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
            logging.StreamHandler()
        ]
    )
    
    # Set numpy random seed
    np.random.seed(Config.RANDOM_SEED)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='uOEDM: Popularity Uncertainty-aware Online Edge Data Migration')
    
    parser.add_argument('--servers', type=int, default=Config.NUM_SERVERS,
                       help='Number of edge servers')
    parser.add_argument('--data-items', type=int, default=Config.NUM_DATA_ITEMS,
                       help='Number of data items')
    parser.add_argument('--time-slots', type=int, default=Config.NUM_TIME_SLOTS,
                       help='Number of time slots')
    parser.add_argument('--runs', type=int, default=Config.NUM_RUNS,
                       help='Number of experiment runs')
    parser.add_argument('--v-param', type=float, default=Config.V,
                       help='Lyapunov trade-off parameter V')
    parser.add_argument('--k-levels', type=int, default=Config.K,
                       help='Number of demand levels for uncertainty')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'quick', 'parameter_study'],
                       help='Experiment mode')
    
    return parser.parse_args()

def main():
    """Main function"""
    args = parse_arguments()
    setup_logging()
    
    logger = logging.getLogger(__name__)
    logger.info("Starting uOEDM: Popularity Uncertainty-aware Online Edge Data Migration")
    logger.info(f"Configuration: {args}")
    
    # Update config with command line arguments
    Config.NUM_SERVERS = args.servers
    Config.NUM_DATA_ITEMS = args.data_items
    Config.NUM_TIME_SLOTS = args.time_slots
    Config.NUM_RUNS = args.runs
    Config.V = args.v_param
    Config.K = args.k_levels
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    Config.RESULTS_PATH = args.output
    
    # Initialize experiment runner
    runner = ExperimentRunner()
    
    if args.mode == 'full':
        # Run comprehensive experiment
        logger.info("=== Running Comprehensive Experiment ===")
        main_results = runner.run_comprehensive_experiment()
        
        # Save results
        results_file = os.path.join(args.output, 'main_results.json')
        with open(results_file, 'w') as f:
            json.dump(main_results, f, indent=2, default=str)
        logger.info(f"Results saved to {results_file}")
        
        # Visualize results
        visualizer = ResultVisualizer(main_results)
        visualizer.plot_performance_comparison()
        visualizer.plot_time_series()
        
    elif args.mode == 'parameter_study':
        # Run parameter study
        logger.info("=== Running Parameter Study ===")
        param_results = runner.run_parameter_study()
        
        # Save results
        param_file = os.path.join(args.output, 'parameter_study.json')
        with open(param_file, 'w') as f:
            json.dump(param_results, f, indent=2, default=str)
        logger.info(f"Parameter study results saved to {param_file}")
        
        # Visualize parameter study
        visualizer = ResultVisualizer(param_results)
        visualizer.plot_parameter_sensitivity()
        
    else:  # quick mode
        # Quick test run
        logger.info("=== Running Quick Test ===")
        test_results = runner.run_quick_test()
        
        # Save results
        test_file = os.path.join(args.output, 'test_results.json')
        with open(test_file, 'w') as f:
            json.dump(test_results, f, indent=2, default=str)
        logger.info(f"Test results saved to {test_file}")
    
    logger.info("Experiment completed successfully!")

if __name__ == "__main__":
    main()