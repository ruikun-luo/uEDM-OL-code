"""
Metrics and visualization utilities
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import cm
import seaborn as sns

logger = logging.getLogger(__name__)

class ResultVisualizer:
    """Visualization tools for experiment results"""
    
    def __init__(self, results: Dict):
        """
        Args:
            results: Experiment results dictionary
        """
        self.results = results
        self.setup_plotting_style()
    
    def setup_plotting_style(self):
        """Setup matplotlib plotting style"""
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
            matplotlib.rcParams['figure.figsize'] = [12, 8]
            matplotlib.rcParams['font.size'] = 12
            matplotlib.rcParams['axes.titlesize'] = 14
            matplotlib.rcParams['axes.labelsize'] = 12
            matplotlib.rcParams['xtick.labelsize'] = 10
            matplotlib.rcParams['ytick.labelsize'] = 10
            matplotlib.rcParams['legend.fontsize'] = 10
        except:
            # Fallback to basic style
            pass
    
    def plot_performance_comparison(self, save_path: Optional[str] = None):
        """
        Plot performance comparison between methods
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if 'statistics' not in self.results:
            logger.warning("No statistics found in results")
            return
        
        stats = self.results['statistics']
        
        # Prepare data
        methods = ['uEDM-OL', 'EDM-OL', 'Random']
        colors = ['#2E86AB', '#A23B72', '#F18F01']  # Blue, Pink, Orange
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Performance Comparison of Different Methods', fontsize=16)
        
        # Plot 1: Average Cost
        ax1 = axes[0, 0]
        avg_costs = []
        cost_errors = []
        
        for method in methods:
            if method in stats:
                avg_costs.append(stats[method]['avg_cost'])
                cost_errors.append(stats[method]['std_cost'])
            else:
                avg_costs.append(0)
                cost_errors.append(0)
        
        bars1 = ax1.bar(methods, avg_costs, yerr=cost_errors, 
                       capsize=5, color=colors, alpha=0.8)
        ax1.set_ylabel('Average Cost')
        ax1.set_title('Average System Cost')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, avg_costs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Plot 2: Average Latency
        ax2 = axes[0, 1]
        avg_latencies = []
        latency_errors = []
        
        for method in methods:
            if method in stats:
                avg_latencies.append(stats[method]['avg_latency'])
                latency_errors.append(stats[method]['std_latency'])
            else:
                avg_latencies.append(0)
                latency_errors.append(0)
        
        bars2 = ax2.bar(methods, avg_latencies, yerr=latency_errors,
                       capsize=5, color=colors, alpha=0.8)
        ax2.set_ylabel('Average Latency (ms)')
        ax2.set_title('Average Data Retrieval Latency')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars2, avg_latencies):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Plot 3: Computation Time
        ax3 = axes[1, 0]
        avg_times = []
        time_errors = []
        
        for method in methods:
            if method in stats:
                avg_times.append(stats[method]['avg_time'])
                time_errors.append(stats[method]['std_time'])
            else:
                avg_times.append(0)
                time_errors.append(0)
        
        bars3 = ax3.bar(methods, avg_times, yerr=time_errors,
                       capsize=5, color=colors, alpha=0.8)
        ax3.set_ylabel('Computation Time (s)')
        ax3.set_title('Average Computation Time')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars3, avg_times):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Plot 4: Improvement Percentage
        ax4 = axes[1, 1]
        if 'improvements' in stats:
            improvements = stats['improvements']
            comparisons = ['vs EDM-OL', 'vs Random']
            cost_reductions = []
            latency_reductions = []
            
            if 'uEDM-OL_vs_EDM-OL' in improvements:
                cost_reductions.append(improvements['uEDM-OL_vs_EDM-OL']['cost_reduction'])
                latency_reductions.append(improvements['uEDM-OL_vs_EDM-OL']['latency_reduction'])
            else:
                cost_reductions.append(0)
                latency_reductions.append(0)
                
            if 'uEDM-OL_vs_Random' in improvements:
                cost_reductions.append(improvements['uEDM-OL_vs_Random']['cost_reduction'])
                latency_reductions.append(improvements['uEDM-OL_vs_Random']['latency_reduction'])
            else:
                cost_reductions.append(0)
                latency_reductions.append(0)
            
            x = np.arange(len(comparisons))
            width = 0.35
            
            bars4a = ax4.bar(x - width/2, cost_reductions, width, 
                            label='Cost Reduction', color='#2E86AB', alpha=0.8)
            bars4b = ax4.bar(x + width/2, latency_reductions, width,
                            label='Latency Reduction', color='#A23B72', alpha=0.8)
            
            ax4.set_xlabel('Comparison')
            ax4.set_ylabel('Improvement (%)')
            ax4.set_title('uEDM-OL Improvement Over Baselines')
            ax4.set_xticks(x)
            ax4.set_xticklabels(comparisons)
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bars in [bars4a, bars4b]:
                for bar in bars:
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.1f}%', ha='center', va='bottom')
        else:
            ax4.text(0.5, 0.5, 'No improvement data available',
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Improvement Analysis')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance comparison plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_time_series(self, method: str = 'uEDM-OL', save_path: Optional[str] = None):
        """
        Plot time series results for a specific method
        
        Args:
            method: Method name to plot
            save_path: Path to save the plot (optional)
        """
        # Check if detailed results are available
        if 'detailed_results' not in self.results:
            logger.warning("No detailed results found")
            return
        
        detailed_results = self.results['detailed_results']
        if method not in detailed_results:
            logger.warning(f"No results found for method: {method}")
            return
        
        method_results = detailed_results[method]
        
        # Extract time series data
        num_runs = len(method_results['costs'])
        if num_runs == 0:
            logger.warning(f"No data for method: {method}")
            return
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Time Series Analysis - {method}', fontsize=16)
        
        # Plot 1: Cost evolution across runs
        ax1 = axes[0, 0]
        costs = method_results['costs']
        runs = list(range(1, num_runs + 1))
        
        ax1.plot(runs, costs, 'o-', linewidth=2, markersize=8, color='#2E86AB')
        ax1.set_xlabel('Run Number')
        ax1.set_ylabel('Average Cost')
        ax1.set_title('Cost Evolution Across Runs')
        ax1.grid(True, alpha=0.3)
        
        # Add trend line
        if num_runs >= 2:
            z = np.polyfit(runs, costs, 1)
            p = np.poly1d(z)
            ax1.plot(runs, p(runs), 'r--', alpha=0.7, label=f'Trend: {z[0]:.2f}x + {z[1]:.2f}')
            ax1.legend()
        
        # Plot 2: Latency evolution across runs
        ax2 = axes[0, 1]
        latencies = method_results['latencies']
        
        ax2.plot(runs, latencies, 's-', linewidth=2, markersize=8, color='#A23B72')
        ax2.set_xlabel('Run Number')
        ax2.set_ylabel('Average Latency (ms)')
        ax2.set_title('Latency Evolution Across Runs')
        ax2.grid(True, alpha=0.3)
        
        # Add trend line
        if num_runs >= 2:
            z = np.polyfit(runs, latencies, 1)
            p = np.poly1d(z)
            ax2.plot(runs, p(runs), 'r--', alpha=0.7, label=f'Trend: {z[0]:.2f}x + {z[1]:.2f}')
            ax2.legend()
        
        # Plot 3: Computation time
        ax3 = axes[1, 0]
        times = method_results['times']
        
        ax3.bar(runs, times, color='#F18F01', alpha=0.8)
        ax3.set_xlabel('Run Number')
        ax3.set_ylabel('Computation Time (s)')
        ax3.set_title('Computation Time Per Run')
        ax3.grid(True, alpha=0.3)
        
        # Add average line
        avg_time = np.mean(times)
        ax3.axhline(y=avg_time, color='r', linestyle='--', label=f'Average: {avg_time:.2f}s')
        ax3.legend()
        
        # Plot 4: Distribution of results
        ax4 = axes[1, 1]
        
        # Create box plot for all three metrics
        data_to_plot = [costs, latencies, times]
        labels = ['Cost', 'Latency', 'Time']
        
        bp = ax4.boxplot(data_to_plot, labels=labels, patch_artist=True)
        
        # Customize box plot colors
        colors = ['#2E86AB', '#A23B72', '#F18F01']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax4.set_ylabel('Value')
        ax4.set_title('Distribution of Results')
        ax4.grid(True, alpha=0.3)
        
        # Add mean markers
        for i, data in enumerate(data_to_plot):
            mean = np.mean(data)
            ax4.plot(i + 1, mean, 'o', color='black', markersize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Time series plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_parameter_sensitivity(self, save_path: Optional[str] = None):
        """
        Plot parameter sensitivity analysis
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if 'parameter_study' not in self.results:
            logger.warning("No parameter study results found")
            return
        
        param_study = self.results['parameter_study']
        
        # Create figure with subplots for each parameter
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Parameter Sensitivity Analysis', fontsize=16)
        
        # Plot 1: Number of servers
        ax1 = axes[0, 0]
        if 'num_servers' in param_study:
            server_data = param_study['num_servers']
            server_counts = sorted(server_data.keys())
            
            for method in ['uEDM-OL', 'EDM-OL', 'Random']:
                costs = []
                for count in server_counts:
                    if method in server_data[count]:
                        costs.append(server_data[count][method]['avg_cost'])
                    else:
                        costs.append(0)
                
                ax1.plot(server_counts, costs, 'o-', label=method, linewidth=2, markersize=8)
            
            ax1.set_xlabel('Number of Edge Servers')
            ax1.set_ylabel('Average Cost')
            ax1.set_title('Impact of Number of Servers')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, 'No server count data',
                    ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title('Server Count Impact')
        
        # Plot 2: Number of data items
        ax2 = axes[0, 1]
        if 'num_data_items' in param_study:
            data_data = param_study['num_data_items']
            data_counts = sorted(data_data.keys())
            
            for method in ['uEDM-OL', 'EDM-OL', 'Random']:
                costs = []
                for count in data_counts:
                    if method in data_data[count]:
                        costs.append(data_data[count][method]['avg_cost'])
                    else:
                        costs.append(0)
                
                ax2.plot(data_counts, costs, 's-', label=method, linewidth=2, markersize=8)
            
            ax2.set_xlabel('Number of Data Items')
            ax2.set_ylabel('Average Cost')
            ax2.set_title('Impact of Number of Data Items')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, 'No data item count data',
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Data Item Count Impact')
        
        # Plot 3: Trade-off parameter V
        ax3 = axes[1, 0]
        if 'V_parameter' in param_study:
            V_data = param_study['V_parameter']
            V_values = sorted(V_data.keys())
            
            for method in ['uEDM-OL', 'EDM-OL', 'Random']:
                costs = []
                for V in V_values:
                    if method in V_data[V]:
                        costs.append(V_data[V][method]['avg_cost'])
                    else:
                        costs.append(0)
                
                ax3.plot(V_values, costs, '^-', label=method, linewidth=2, markersize=8)
            
            ax3.set_xlabel('Trade-off Parameter V')
            ax3.set_ylabel('Average Cost')
            ax3.set_title('Impact of Trade-off Parameter V')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No V parameter data',
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('V Parameter Impact')
        
        # Plot 4: Server capacity
        ax4 = axes[1, 1]
        if 'capacity' in param_study:
            capacity_data = param_study['capacity']
            capacity_factors = sorted(capacity_data.keys())
            
            for method in ['uEDM-OL', 'EDM-OL', 'Random']:
                costs = []
                for factor in capacity_factors:
                    if method in capacity_data[factor]:
                        costs.append(capacity_data[factor][method]['avg_cost'])
                    else:
                        costs.append(0)
                
                ax4.plot(capacity_factors, costs, 'd-', label=method, linewidth=2, markersize=8)
            
            ax4.set_xlabel('Capacity Factor')
            ax4.set_ylabel('Average Cost')
            ax4.set_title('Impact of Server Capacity')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No capacity data',
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Capacity Impact')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Parameter sensitivity plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_summary_table(self) -> str:
        """
        Create a summary table of results
        
        Returns:
            HTML table string
        """
        if 'statistics' not in self.results:
            return "No statistics available"
        
        stats = self.results['statistics']
        
        # Create HTML table
        html = """
        <style>
            .summary-table {
                border-collapse: collapse;
                width: 100%;
                margin: 20px 0;
            }
            .summary-table th, .summary-table td {
                border: 1px solid #ddd;
                padding: 8px;
                text-align: center;
            }
            .summary-table th {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
            }
            .summary-table tr:nth-child(even) {
                background-color: #f2f2f2;
            }
            .summary-table tr:hover {
                background-color: #ddd;
            }
            .best-value {
                font-weight: bold;
                color: #4CAF50;
            }
        </style>
        """
        
        html += '<table class="summary-table">\n'
        html += '<tr>\n'
        html += '<th>Method</th>\n'
        html += '<th>Avg Cost</th>\n'
        html += '<th>Std Cost</th>\n'
        html += '<th>Avg Latency</th>\n'
        html += '<th>Std Latency</th>\n'
        html += '<th>Avg Time (s)</th>\n'
        html += '</tr>\n'
        
        methods = ['uEDM-OL', 'EDM-OL', 'Random']
        
        # Find best values
        best_cost = float('inf')
        best_latency = float('inf')
        best_time = float('inf')
        
        for method in methods:
            if method in stats:
                cost = stats[method]['avg_cost']
                latency = stats[method]['avg_latency']
                time_val = stats[method]['avg_time']
                
                if cost < best_cost:
                    best_cost = cost
                if latency < best_latency:
                    best_latency = latency
                if time_val < best_time:
                    best_time = time_val
        
        # Add rows
        for method in methods:
            if method in stats:
                method_stats = stats[method]
                cost = method_stats['avg_cost']
                cost_std = method_stats['std_cost']
                latency = method_stats['avg_latency']
                latency_std = method_stats['std_latency']
                time_val = method_stats['avg_time']
                time_std = method_stats['std_time']
                
                html += '<tr>\n'
                html += f'<td>{method}</td>\n'
                
                # Cost cell
                if abs(cost - best_cost) < 1e-6:
                    html += f'<td class="best-value">{cost:.2f}</td>\n'
                else:
                    html += f'<td>{cost:.2f}</td>\n'
                
                html += f'<td>{cost_std:.2f}</td>\n'
                
                # Latency cell
                if abs(latency - best_latency) < 1e-6:
                    html += f'<td class="best-value">{latency:.2f}</td>\n'
                else:
                    html += f'<td>{latency:.2f}</td>\n'
                
                html += f'<td>{latency_std:.2f}</td>\n'
                
                # Time cell
                if abs(time_val - best_time) < 1e-6:
                    html += f'<td class="best-value">{time_val:.2f}</td>\n'
                else:
                    html += f'<td>{time_val:.2f}</td>\n'
                
                html += '</tr>\n'
        
        html += '</table>\n'
        
        # Add improvements if available
        if 'improvements' in stats:
            improvements = stats['improvements']
            html += '<h3>Improvements (uEDM-OL vs others):</h3>\n'
            html += '<ul>\n'
            
            if 'uEDM-OL_vs_EDM-OL' in improvements:
                imp = improvements['uEDM-OL_vs_EDM-OL']
                html += f'<li>vs EDM-OL: Cost reduction: {imp["cost_reduction"]:.1f}%, '
                html += f'Latency reduction: {imp["latency_reduction"]:.1f}%</li>\n'
            
            if 'uEDM-OL_vs_Random' in improvements:
                imp = improvements['uEDM-OL_vs_Random']
                html += f'<li>vs Random: Cost reduction: {imp["cost_reduction"]:.1f}%, '
                html += f'Latency reduction: {imp["latency_reduction"]:.1f}%</li>\n'
            
            html += '</ul>\n'
        
        return html