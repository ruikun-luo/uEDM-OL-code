"""
Baseline methods for comparison
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import random
from dataclasses import dataclass
import time

from models.network import EdgeNetworkTopology
from models.optimization import MigrationCostModel
from models.migration import DataMigrationManager
from data.shanghai_telecom_loader import ShanghaiTelecomSimulator

logger = logging.getLogger(__name__)

@dataclass
class BaselineConfig:
    """Configuration for baseline methods"""
    method_name: str = "Random"
    use_popularity: bool = False
    use_prediction: bool = False
    prediction_window: int = 5

class BaselineMethods:
    """Implementation of baseline methods"""
    
    @staticmethod
    def random_method(config, num_time_slots: int) -> Dict:
        """
        Random baseline method
        
        Args:
            config: Configuration object
            num_time_slots: Number of time slots
        
        Returns:
            Performance metrics
        """
        logger.info("Running Random baseline method")
        
        # Initialize components
        simulator = ShanghaiTelecomSimulator(config)
        base_stations = simulator.generate_base_stations(config.NUM_SERVERS)
        network = EdgeNetworkTopology(config, base_stations)
        migration_manager = DataMigrationManager(config, network)
        cost_model = MigrationCostModel()
        
        # Initialize caching state
        lambda_t = migration_manager.initialize_caching_state()
        
        results = []
        total_cost = 0.0
        total_latency = 0.0
        
        for t in range(num_time_slots):
            # Generate requests
            q_t = simulator.generate_requests(t, config.NUM_DATA_ITEMS)
            
            # Random migration decisions
            num_servers = config.NUM_SERVERS
            num_data = config.NUM_DATA_ITEMS
            
            # Randomly decide whether to migrate
            if random.random() < 0.3:  # 30% chance of migration
                # Randomly select a data item to migrate
                data_id = random.randint(0, num_data - 1)
                
                # Find current caching servers
                current_servers = [i for i in range(num_servers) 
                                 if lambda_t[i, data_id] == 1]
                
                if current_servers:
                    src_server = random.choice(current_servers)
                    
                    # Randomly select destination server
                    dst_server = random.randint(0, num_servers - 1)
                    while dst_server == src_server:
                        dst_server = random.randint(0, num_servers - 1)
                    
                    # Check destination capacity
                    dst_server_obj = network.servers[dst_server]
                    if dst_server_obj.has_capacity():
                        # Apply migration
                        temp_lambda = lambda_t.copy()
                        temp_lambda[src_server, data_id] = 0
                        temp_lambda[dst_server, data_id] = 1
                        
                        # Calculate costs
                        hops = network.get_shortest_path_hops(src_server, dst_server)
                        migration_cost = cost_model.C_e * hops if hops <= cost_model.L_M else cost_model.C_c
                        
                        # Update caching state
                        lambda_t = temp_lambda
                        migration_manager.update_caching_state(lambda_t)
                    else:
                        migration_cost = 0.0
                else:
                    migration_cost = 0.0
            else:
                migration_cost = 0.0
            
            # Calculate latency and penalty
            l_jm = network.calculate_latency_matrix(lambda_t)
            latency_penalty = cost_model.calculate_latency_penalty(l_jm, q_t)
            effective_latency = cost_model.calculate_effective_latency(l_jm, q_t)
            
            # Calculate total cost
            slot_cost = migration_cost + latency_penalty
            total_cost += slot_cost
            total_latency += effective_latency
            
            # Store result
            results.append({
                'time_slot': t,
                'cost': slot_cost,
                'migration_cost': migration_cost,
                'latency': effective_latency,
                'cache_hit_ratio': 0.0  # Simplified
            })
        
        # Calculate metrics
        avg_cost = total_cost / num_time_slots if num_time_slots > 0 else 0
        avg_latency = total_latency / num_time_slots if num_time_slots > 0 else 0
        
        return {
            'method': 'Random',
            'total_cost': total_cost,
            'average_cost': avg_cost,
            'average_latency': avg_latency,
            'results': results
        }
    
    @staticmethod
    def edm_ol_method(config, num_time_slots: int) -> Dict:
        """
        EDM-OL baseline method (without uncertainty)
        
        Args:
            config: Configuration object
            num_time_slots: Number of time slots
        
        Returns:
            Performance metrics
        """
        logger.info("Running EDM-OL baseline method")
        
        # Initialize components
        simulator = ShanghaiTelecomSimulator(config)
        base_stations = simulator.generate_base_stations(config.NUM_SERVERS)
        network = EdgeNetworkTopology(config, base_stations)
        migration_manager = DataMigrationManager(config, network)
        cost_model = MigrationCostModel()
        
        # Initialize caching state
        lambda_t = migration_manager.initialize_caching_state()
        
        # Request history for prediction
        request_history = {}
        
        results = []
        total_cost = 0.0
        total_latency = 0.0
        
        for t in range(num_time_slots):
            # Generate requests
            q_t = simulator.generate_requests(t, config.NUM_DATA_ITEMS)
            
            # Update request history
            for server_id in range(config.NUM_SERVERS):
                for data_id in range(config.NUM_DATA_ITEMS):
                    key = (server_id, data_id)
                    if key not in request_history:
                        request_history[key] = []
                    request_history[key].append(q_t[server_id, data_id])
                    
                    # Keep only recent history
                    if len(request_history[key]) > 10:
                        request_history[key] = request_history[key][-10:]
            
            # Simple prediction: moving average
            predicted_popularity = np.zeros((config.NUM_SERVERS, config.NUM_DATA_ITEMS))
            for server_id in range(config.NUM_SERVERS):
                for data_id in range(config.NUM_DATA_ITEMS):
                    key = (server_id, data_id)
                    history = request_history.get(key, [])
                    if history:
                        predicted_popularity[server_id, data_id] = np.mean(history[-5:])
                    else:
                        predicted_popularity[server_id, data_id] = q_t[server_id, data_id]
            
            # Migration decisions based on predicted popularity
            migration_cost = 0.0
            num_servers = config.NUM_SERVERS
            num_data = config.NUM_DATA_ITEMS
            
            # For each data item, consider migration if predicted popularity changes significantly
            for data_id in range(num_data):
                current_servers = [i for i in range(num_servers) 
                                 if lambda_t[i, data_id] == 1]
                
                if not current_servers:
                    continue
                
                # Find server with highest predicted popularity
                max_popularity = -1
                best_server = -1
                
                for server_id in range(num_servers):
                    pred_pop = predicted_popularity[server_id, data_id]
                    if pred_pop > max_popularity:
                        max_popularity = pred_pop
                        best_server = server_id
                
                # If best server is not currently caching, consider migration
                if best_server not in current_servers and best_server != -1:
                    # Check if migration is beneficial
                    src_server = current_servers[0]  # Simple: migrate from first caching server
                    current_pop = np.sum(predicted_popularity[current_servers, data_id])
                    new_pop = predicted_popularity[best_server, data_id]
                    
                    # Only migrate if significant improvement
                    if new_pop > current_pop * 1.2:  # 20% improvement threshold
                        # Check destination capacity
                        dst_server_obj = network.servers[best_server]
                        if dst_server_obj.has_capacity():
                            # Calculate migration cost
                            hops = network.get_shortest_path_hops(src_server, best_server)
                            migration_cost += cost_model.C_e * hops if hops <= cost_model.L_M else cost_model.C_c
                            
                            # Update caching state
                            lambda_t[src_server, data_id] = 0
                            lambda_t[best_server, data_id] = 1
                            
                            # Update server states
                            src_server_obj = network.servers[src_server]
                            if data_id in src_server_obj.cached_data:
                                src_server_obj.evict_data(data_id)
                            dst_server_obj.cache_data(data_id)
            
            # Calculate latency and penalty
            l_jm = network.calculate_latency_matrix(lambda_t)
            latency_penalty = cost_model.calculate_latency_penalty(l_jm, q_t)
            effective_latency = cost_model.calculate_effective_latency(l_jm, q_t)
            
            # Calculate total cost
            slot_cost = migration_cost + latency_penalty
            total_cost += slot_cost
            total_latency += effective_latency
            
            # Store result
            results.append({
                'time_slot': t,
                'cost': slot_cost,
                'migration_cost': migration_cost,
                'latency': effective_latency,
                'cache_hit_ratio': 0.0  # Simplified
            })
        
        # Calculate metrics
        avg_cost = total_cost / num_time_slots if num_time_slots > 0 else 0
        avg_latency = total_latency / num_time_slots if num_time_slots > 0 else 0
        
        return {
            'method': 'EDM-OL',
            'total_cost': total_cost,
            'average_cost': avg_cost,
            'average_latency': avg_latency,
            'results': results
        }
    
    @staticmethod
    def run_all_baselines(config, num_time_slots: int = 200) -> Dict:
        """
        Run all baseline methods
        
        Args:
            config: Configuration object
            num_time_slots: Number of time slots
        
        Returns:
            Dictionary with results from all baseline methods
        """
        results = {}
        
        # Run Random baseline
        random_results = BaselineMethods.random_method(config, num_time_slots)
        results['Random'] = random_results
        
        # Run EDM-OL baseline
        edmol_results = BaselineMethods.edm_ol_method(config, num_time_slots)
        results['EDM-OL'] = edmol_results
        
        # Run uEDM-OL for comparison
        try:
            from algorithms.uedm_ol import uEDM_OL_Optimizer
            logger.info("Running uEDM-OL for comparison")
            
            uedm_optimizer = uEDM_OL_Optimizer(config)
            uedm_results_list = uedm_optimizer.run_simulation(num_time_slots)
            uedm_metrics = uedm_optimizer.get_performance_metrics(uedm_results_list)
            
            results['uEDM-OL'] = {
                'method': 'uEDM-OL',
                'total_cost': uedm_metrics['total_cost'],
                'average_cost': uedm_metrics['average_cost'],
                'average_latency': uedm_metrics['average_latency'],
                'metrics': uedm_metrics
            }
        except ImportError as e:
            logger.warning(f"Could not run uEDM-OL: {e}")
        
        return results