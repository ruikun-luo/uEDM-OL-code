"""
uEDM-OL: Online data migration algorithm (Algorithm 2)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import time
from dataclasses import dataclass
from tqdm import tqdm

from models.network import EdgeNetworkTopology
from models.uncertainty import DataPopularityUncertainty
from models.optimization import LyapunovOptimizer, MigrationCostModel
from models.migration import DataMigrationManager
from data.shanghai_telecom_loader import ShanghaiTelecomSimulator
from algorithms.uedm_du import uEDM_DU_Solver

logger = logging.getLogger(__name__)

@dataclass
class TimeSlotResult:
    """Result for a single time slot"""
    time_slot: int
    migration_applied: bool
    migration_cost: float
    total_cost: float
    latency: float
    virtual_queue: float
    cache_hit_ratio: float
    data_migrated: Optional[int] = None
    src_server: Optional[int] = None
    dst_server: Optional[int] = None

class uEDM_OL_Optimizer:
    """Main uEDM-OL optimizer"""
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config
        self.num_servers = config.NUM_SERVERS
        self.num_data_items = config.NUM_DATA_ITEMS
        
        # Initialize components
        logger.info("Initializing uEDM-OL components...")
        
        # Initialize Shanghai Telecom simulator
        self.simulator = ShanghaiTelecomSimulator(config)
        
        # Generate base stations
        base_stations = self.simulator.generate_base_stations(self.num_servers)
        
        # Initialize network topology
        self.network = EdgeNetworkTopology(config, base_stations)
        
        # Initialize uncertainty model
        self.uncertainty_model = DataPopularityUncertainty(config)
        
        # Initialize cost model
        self.cost_model = MigrationCostModel(
            C_e=config.C_e,
            C_c=config.C_c,
            C_u=config.C_u,
            L_beta=config.L_BETA,
            L_M=config.L_M
        )
        
        # Initialize Lyapunov optimizer
        self.lyapunov_optimizer = LyapunovOptimizer(config)
        
        # Initialize migration manager
        self.migration_manager = DataMigrationManager(config, self.network)
        
        # Initialize uEDM-DU solver
        self.du_solver = uEDM_DU_Solver(config)
        
        # Initialize caching state
        self.lambda_t = self.migration_manager.initialize_caching_state()
        
        # Initialize request history
        self.request_history = {}
        
        logger.info("uEDM-OL initialization completed")
    
    def generate_requests(self, time_slot: int) -> np.ndarray:
        """
        Generate requests for current time slot
        
        Args:
            time_slot: Current time slot
        
        Returns:
            Request matrix
        """
        # Generate requests using Shanghai Telecom patterns
        q_t = self.simulator.generate_requests(time_slot, self.num_data_items)
        
        # Update uncertainty model history
        for server_id in range(self.num_servers):
            for data_id in range(self.num_data_items):
                request_count = q_t[server_id, data_id]
                if request_count > 0:
                    self.uncertainty_model.update_history(server_id, data_id, request_count)
        
        return q_t
    
    def solve_uncertainty(self, time_slot: int) -> Dict:
        """
        Solve uncertainty optimization using uEDM-DU
        
        Args:
            time_slot: Current time slot
        
        Returns:
            Uncertainty optimization results
        """
        logger.debug(f"Time slot {time_slot}: Solving uncertainty optimization")
        
        # Prepare local histories for uEDM-DU
        local_histories = {}
        for server_id in range(self.num_servers):
            for data_id in range(self.num_data_items):
                key = (server_id, data_id)
                history = self.uncertainty_model.get_history(server_id, data_id)
                if history:
                    local_histories[key] = history
        
        # Get edge servers and data items
        edge_servers = list(range(self.num_servers))
        data_items = list(range(self.num_data_items))
        
        # Solve distributed uncertainty optimization
        start_time = time.time()
        du_result = self.du_solver.solve(edge_servers, data_items, local_histories)
        solve_time = time.time() - start_time
        
        # Calculate uncertainty penalty
        uncertainty_penalty = self.du_solver.calculate_uncertainty_penalty(
            du_result, self.cost_model
        )
        
        logger.debug(f"Uncertainty optimization completed in {solve_time:.2f}s, "
                    f"penalty: {uncertainty_penalty:.2f}")
        
        return {
            'result': du_result,
            'penalty': uncertainty_penalty,
            'solve_time': solve_time
        }
    
    def online_optimization_step(self, time_slot: int) -> TimeSlotResult:
        """
        Perform one time slot of online optimization
        
        Args:
            time_slot: Current time slot
        
        Returns:
            Optimization results for this time slot
        """
        logger.info(f"=== Processing time slot {time_slot + 1} ===")
        
        # Step 1: Generate requests for current time slot
        q_t = self.generate_requests(time_slot)
        
        # Step 2: Solve uncertainty optimization
        uncertainty_result = self.solve_uncertainty(time_slot)
        uncertainty_penalty = uncertainty_result['penalty']
        
        # Step 3: Generate candidate migration options
        migration_candidates = self.migration_manager.generate_migration_candidates(
            self.lambda_t, q_t, self.cost_model
        )
        
        # Step 4: Use Lyapunov optimization to select best migration
        if migration_candidates:
            # Prepare options for Lyapunov optimization
            lyapunov_options = []
            for candidate in migration_candidates:
                option = {
                    'candidate': candidate,
                    'latency': candidate['new_latency'],
                    'cost': candidate['migration_cost'],
                    'uncertainty_cost': uncertainty_penalty
                }
                lyapunov_options.append(option)
            
            # Run Lyapunov optimization
            lyapunov_result = self.lyapunov_optimizer.optimize_single_slot(
                lyapunov_options, uncertainty_penalty
            )
            
            best_option = lyapunov_result['decision']
            
            if best_option is not None:
                # Apply the migration
                candidate = best_option['candidate']
                self.lambda_t = self.migration_manager.apply_migration(candidate)
                
                migration_cost = candidate['migration_cost']
                total_latency = candidate['new_latency']
                total_cost = migration_cost + uncertainty_penalty
                
                # Update virtual queue
                self.lyapunov_optimizer.update_virtual_queue(total_latency)
                
                # Calculate cache hit ratio
                popularity_analysis = self.migration_manager.get_popularity_analysis(
                    self.lambda_t, q_t
                )
                cache_hit_ratio = popularity_analysis['cache_hit_ratio']
                
                result = TimeSlotResult(
                    time_slot=time_slot,
                    migration_applied=True,
                    migration_cost=migration_cost,
                    total_cost=total_cost,
                    latency=total_latency,
                    virtual_queue=self.lyapunov_optimizer.alpha,
                    cache_hit_ratio=cache_hit_ratio,
                    data_migrated=candidate['data_id'],
                    src_server=candidate['src_server'],
                    dst_server=candidate['dst_server']
                )
                
                logger.info(f"Migration applied: data {candidate['data_id']} from "
                           f"server {candidate['src_server']} to {candidate['dst_server']}, "
                           f"cost: {migration_cost:.2f}, latency: {total_latency:.2f}")
            else:
                # No migration applied
                result = TimeSlotResult(
                    time_slot=time_slot,
                    migration_applied=False,
                    migration_cost=0.0,
                    total_cost=uncertainty_penalty,
                    latency=0.0,
                    virtual_queue=self.lyapunov_optimizer.alpha,
                    cache_hit_ratio=0.0
                )
                logger.debug("No migration applied")
        else:
            # No migration candidates
            result = TimeSlotResult(
                time_slot=time_slot,
                migration_applied=False,
                migration_cost=0.0,
                total_cost=uncertainty_penalty,
                latency=0.0,
                virtual_queue=self.lyapunov_optimizer.alpha,
                cache_hit_ratio=0.0
            )
            logger.debug("No migration candidates available")
        
        return result
    
    def run_simulation(self, num_time_slots: int) -> List[TimeSlotResult]:
        """
        Run full simulation for multiple time slots
        
        Args:
            num_time_slots: Number of time slots to simulate
        
        Returns:
            List of results for each time slot
        """
        results = []
        
        logger.info(f"Starting simulation for {num_time_slots} time slots")
        
        for t in tqdm(range(num_time_slots), desc="Time slots"):
            result = self.online_optimization_step(t)
            results.append(result)
            
            # Log progress every 20 time slots
            if (t + 1) % 20 == 0:
                recent_results = results[-20:]
                avg_cost = np.mean([r.total_cost for r in recent_results])
                avg_latency = np.mean([r.latency for r in recent_results])
                migrations_applied = sum(1 for r in recent_results if r.migration_applied)
                
                logger.info(f"Progress: {t + 1}/{num_time_slots} slots, "
                           f"Avg cost: {avg_cost:.2f}, Avg latency: {avg_latency:.2f}, "
                           f"Migrations: {migrations_applied}/20")
        
        logger.info("Simulation completed")
        
        return results
    
    def get_performance_metrics(self, results: List[TimeSlotResult]) -> Dict:
        """
        Calculate performance metrics from simulation results
        
        Args:
            results: List of time slot results
        
        Returns:
            Performance metrics dictionary
        """
        if not results:
            return {}
        
        total_cost = sum(r.total_cost for r in results)
        total_migration_cost = sum(r.migration_cost for r in results)
        avg_latency = np.mean([r.latency for r in results])
        avg_cost = np.mean([r.total_cost for r in results])
        
        migrations_applied = sum(1 for r in results if r.migration_applied)
        migration_ratio = migrations_applied / len(results) if results else 0
        
        # Get migration statistics
        migration_stats = self.migration_manager.get_migration_statistics()
        
        # Get final cache hit ratio (average of last 10 slots)
        last_results = results[-min(10, len(results)):]
        avg_cache_hit_ratio = np.mean([r.cache_hit_ratio for r in last_results])
        
        # Calculate cost savings (simplified)
        # In practice, compare with baseline
        cost_savings = 0.0  # Placeholder
        
        return {
            'total_time_slots': len(results),
            'total_cost': total_cost,
            'total_migration_cost': total_migration_cost,
            'average_cost': avg_cost,
            'average_latency': avg_latency,
            'migrations_applied': migrations_applied,
            'migration_ratio': migration_ratio,
            'average_cache_hit_ratio': avg_cache_hit_ratio,
            'final_virtual_queue': results[-1].virtual_queue if results else 0,
            'migration_statistics': migration_stats,
            'cost_savings': cost_savings
        }
    
    def save_results(self, results: List[TimeSlotResult], filepath: str):
        """
        Save simulation results to file
        
        Args:
            results: List of time slot results
            filepath: Path to save results
        """
        import json
        
        # Convert results to serializable format
        serializable_results = []
        for result in results:
            serializable_results.append({
                'time_slot': result.time_slot,
                'migration_applied': result.migration_applied,
                'migration_cost': result.migration_cost,
                'total_cost': result.total_cost,
                'latency': result.latency,
                'virtual_queue': result.virtual_queue,
                'cache_hit_ratio': result.cache_hit_ratio,
                'data_migrated': result.data_migrated,
                'src_server': result.src_server,
                'dst_server': result.dst_server
            })
        
        # Calculate performance metrics
        metrics = self.get_performance_metrics(results)
        
        # Save to file
        data_to_save = {
            'results': serializable_results,
            'metrics': metrics,
            'config': self.config.get_all_params()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data_to_save, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")
        
        return metrics
    
    def visualize_results(self, results: List[TimeSlotResult], save_dir: str = None):
        """
        Visualize simulation results
        
        Args:
            results: List of time slot results
            save_dir: Directory to save plots (optional)
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            
            # Create figure with subplots
            fig, axes = plt.subplots(3, 2, figsize=(15, 12))
            fig.suptitle('uEDM-OL Simulation Results', fontsize=16)
            
            # Extract data
            time_slots = [r.time_slot for r in results]
            costs = [r.total_cost for r in results]
            latencies = [r.latency for r in results]
            migration_costs = [r.migration_cost for r in results]
            virtual_queues = [r.virtual_queue for r in results]
            cache_hit_ratios = [r.cache_hit_ratio for r in results]
            
            # Plot 1: Total cost over time
            ax1 = axes[0, 0]
            ax1.plot(time_slots, costs, 'b-', linewidth=2)
            ax1.set_xlabel('Time Slot')
            ax1.set_ylabel('Total Cost')
            ax1.set_title('Total System Cost Over Time')
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Latency over time
            ax2 = axes[0, 1]
            ax2.plot(time_slots, latencies, 'r-', linewidth=2)
            ax2.axhline(y=self.config.L_AVG, color='g', linestyle='--', 
                       label=f'Target: {self.config.L_AVG}')
            ax2.set_xlabel('Time Slot')
            ax2.set_ylabel('Latency')
            ax2.set_title('Data Retrieval Latency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Migration cost over time
            ax3 = axes[1, 0]
            ax3.bar(time_slots, migration_costs, alpha=0.7, color='orange')
            ax3.set_xlabel('Time Slot')
            ax3.set_ylabel('Migration Cost')
            ax3.set_title('Migration Cost Per Time Slot')
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Virtual queue evolution
            ax4 = axes[1, 1]
            ax4.plot(time_slots, virtual_queues, 'purple', linewidth=2)
            ax4.set_xlabel('Time Slot')
            ax4.set_ylabel('Virtual Queue')
            ax4.set_title('Lyapunov Virtual Queue Evolution')
            ax4.grid(True, alpha=0.3)
            
            # Plot 5: Cache hit ratio
            ax5 = axes[2, 0]
            ax5.plot(time_slots, cache_hit_ratios, 'g-', linewidth=2)
            ax5.set_xlabel('Time Slot')
            ax5.set_ylabel('Cache Hit Ratio')
            ax5.set_title('Cache Hit Ratio Over Time')
            ax5.set_ylim([0, 1])
            ax5.grid(True, alpha=0.3)
            
            # Plot 6: Migration statistics
            ax6 = axes[2, 1]
            migration_stats = self.migration_manager.get_migration_statistics()
            migration_labels = ['Total', 'Cost', 'Benefit', 'Net']
            migration_values = [
                migration_stats['total_migrations'],
                migration_stats['total_cost'],
                migration_stats['total_benefit'],
                migration_stats['net_benefit']
            ]
            
            bars = ax6.bar(migration_labels, migration_values, color=['blue', 'red', 'green', 'orange'])
            ax6.set_ylabel('Value')
            ax6.set_title('Migration Statistics')
            
            # Add value labels on bars
            for bar, value in zip(bars, migration_values):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.1f}', ha='center', va='bottom')
            
            ax6.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_dir:
                import os
                os.makedirs(save_dir, exist_ok=True)
                save_path = f"{save_dir}/uEDM_OL_results.png"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Visualization saved to {save_path}")
            else:
                plt.show()
            
            plt.close()
            
        except ImportError:
            logger.warning("Matplotlib not available. Skipping visualization.")