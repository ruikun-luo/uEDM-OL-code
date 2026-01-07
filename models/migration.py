"""
Data migration management system
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from dataclasses import dataclass
import random

logger = logging.getLogger(__name__)

@dataclass
class MigrationDecision:
    """Migration decision data structure"""
    data_id: int
    src_server: int
    dst_server: int
    migration_cost: float
    expected_benefit: float
    priority: float = 0.0
    timestamp: int = 0

class DataMigrationManager:
    """Manager for data migration operations"""
    
    def __init__(self, config, network):
        """
        Args:
            config: Configuration object
            network: Edge network topology
        """
        self.config = config
        self.network = network
        self.migration_history: List[MigrationDecision] = []
        self.current_lambda: Optional[np.ndarray] = None
        
    def initialize_caching_state(self) -> np.ndarray:
        """Initialize random caching strategy"""
        num_servers = self.config.NUM_SERVERS
        num_data = self.config.NUM_DATA_ITEMS
        
        lambda_t = np.zeros((num_servers, num_data), dtype=int)
        
        # Initialize random caching
        for server_id in range(num_servers):
            server = self.network.servers[server_id]
            capacity = server.storage_capacity
            
            # Randomly select data items to cache
            available_data = list(range(num_data))
            random.shuffle(available_data)
            
            cached_count = 0
            for data_id in available_data:
                if cached_count >= capacity:
                    break
                
                if lambda_t[server_id, data_id] == 0:
                    lambda_t[server_id, data_id] = 1
                    cached_count += 1
                    server.cache_data(data_id)
        
        self.current_lambda = lambda_t
        return lambda_t
    
    def get_caching_state(self) -> np.ndarray:
        """Get current caching state"""
        if self.current_lambda is None:
            return self.initialize_caching_state()
        return self.current_lambda
    
    def update_caching_state(self, lambda_t: np.ndarray):
        """Update caching state"""
        self.current_lambda = lambda_t
        
        # Update server states
        num_servers, num_data = lambda_t.shape
        for server_id in range(num_servers):
            server = self.network.servers[server_id]
            server.cached_data.clear()
            server.current_load = 0
            
            for data_id in range(num_data):
                if lambda_t[server_id, data_id] == 1:
                    server.cache_data(data_id)
    
    def generate_migration_candidates(self, lambda_t: np.ndarray, 
                                    q_t: np.ndarray, cost_model) -> List[Dict]:
        """
        Generate candidate migration options
        
        Args:
            lambda_t: Current caching state
            q_t: Request matrix
            cost_model: Migration cost model
        
        Returns:
            List of migration candidate dictionaries
        """
        num_servers, num_data = lambda_t.shape
        candidates = []
        
        # For each data item, consider migrating from low-popularity to high-popularity servers
        for data_id in range(num_data):
            # Find current caching servers
            current_servers = [i for i in range(num_servers) 
                             if lambda_t[i, data_id] == 1]
            
            if not current_servers:
                continue
            
            # Calculate popularity at each server
            server_popularities = []
            for server_id in range(num_servers):
                popularity = q_t[server_id, data_id]
                server_popularities.append((server_id, popularity))
            
            # Sort by popularity (descending)
            server_popularities.sort(key=lambda x: x[1], reverse=True)
            
            # Consider top popular servers as migration targets
            top_k = min(3, len(server_popularities))
            for dst_server, dst_pop in server_popularities[:top_k]:
                # Skip if already caching
                if dst_server in current_servers:
                    continue
                
                # Check destination server capacity
                dst_server_obj = self.network.servers[dst_server]
                if not dst_server_obj.has_capacity():
                    continue
                
                # Evaluate migration from each current server
                for src_server in current_servers:
                    if src_server != dst_server:
                        candidate = self.evaluate_migration(
                            data_id, src_server, dst_server, lambda_t, q_t, cost_model
                        )
                        if candidate:
                            candidates.append(candidate)
        
        return candidates
    
    def evaluate_migration(self, data_id: int, src_server: int, dst_server: int,
                         lambda_t: np.ndarray, q_t: np.ndarray, cost_model) -> Optional[Dict]:
        """
        Evaluate a specific migration option
        
        Args:
            data_id: Data item ID
            src_server: Source server ID
            dst_server: Destination server ID
            lambda_t: Current caching state
            q_t: Request matrix
            cost_model: Migration cost model
        
        Returns:
            Migration evaluation dictionary or None if invalid
        """
        # Create temporary caching state
        temp_lambda = lambda_t.copy()
        temp_lambda[src_server, data_id] = 0
        temp_lambda[dst_server, data_id] = 1
        
        # Check capacity constraints
        dst_server_obj = self.network.servers[dst_server]
        dst_load = np.sum(temp_lambda[dst_server, :])
        if dst_load > dst_server_obj.storage_capacity:
            return None
        
        # Calculate latency matrices
        current_l_jm = self.network.calculate_latency_matrix(lambda_t)
        new_l_jm = self.network.calculate_latency_matrix(temp_lambda)
        
        # Calculate migration cost
        hops = self.network.get_shortest_path_hops(src_server, dst_server)
        migration_cost = cost_model.C_e * hops
        
        # Calculate whether to use cloud (simplified)
        use_cloud = hops > cost_model.L_M
        if use_cloud:
            migration_cost = cost_model.C_c
        
        # Calculate latency penalties
        current_penalty = cost_model.calculate_latency_penalty(current_l_jm, q_t)
        new_penalty = cost_model.calculate_latency_penalty(new_l_jm, q_t)
        
        # Calculate effective latencies
        current_latency = cost_model.calculate_effective_latency(current_l_jm, q_t)
        new_latency = cost_model.calculate_effective_latency(new_l_jm, q_t)
        
        # Calculate total costs
        current_total = migration_cost + current_penalty
        new_total = migration_cost + new_penalty
        
        # Calculate benefit
        benefit = current_penalty - new_penalty  # Reduction in penalty
        net_benefit = benefit - migration_cost
        
        return {
            'data_id': data_id,
            'src_server': src_server,
            'dst_server': dst_server,
            'migration_cost': migration_cost,
            'current_penalty': current_penalty,
            'new_penalty': new_penalty,
            'benefit': benefit,
            'net_benefit': net_benefit,
            'current_latency': current_latency,
            'new_latency': new_latency,
            'latency_reduction': current_latency - new_latency,
            'new_lambda': temp_lambda,
            'use_cloud': use_cloud,
            'hops': hops
        }
    
    def apply_migration(self, migration_decision: Dict) -> np.ndarray:
        """
        Apply migration decision to update caching state
        
        Args:
            migration_decision: Migration decision dictionary
        
        Returns:
            Updated caching state
        """
        if self.current_lambda is None:
                       logger.error("No current caching state to update")
            return None
        
        data_id = migration_decision['data_id']
        src_server = migration_decision['src_server']
        dst_server = migration_decision['dst_server']
        new_lambda = migration_decision['new_lambda']
        
        # Update caching state
        self.current_lambda = new_lambda
        
        # Update server states
        src_server_obj = self.network.servers[src_server]
        dst_server_obj = self.network.servers[dst_server]
        
        # Update source server
        if data_id in src_server_obj.cached_data:
            src_server_obj.evict_data(data_id)
        
        # Update destination server
        if data_id not in dst_server_obj.cached_data:
            dst_server_obj.cache_data(data_id)
        
        # Record migration
        migration_record = MigrationDecision(
            data_id=data_id,
            src_server=src_server,
            dst_server=dst_server,
            migration_cost=migration_decision['migration_cost'],
            expected_benefit=migration_decision['benefit'],
            priority=migration_decision.get('net_benefit', 0.0)
        )
        self.migration_history.append(migration_record)
        
        logger.info(f"Applied migration: data {data_id} from server {src_server} to {dst_server}, "
                   f"cost: {migration_decision['migration_cost']}, "
                   f"benefit: {migration_decision['benefit']}")
        
        return new_lambda
    
    def get_migration_statistics(self) -> Dict:
        """Get migration statistics"""
        if not self.migration_history:
            return {
                'total_migrations': 0,
                'total_cost': 0.0,
                'total_benefit': 0.0,
                'avg_cost': 0.0,
                'avg_benefit': 0.0
            }
        
        total_migrations = len(self.migration_history)
        total_cost = sum(m.migration_cost for m in self.migration_history)
        total_benefit = sum(m.expected_benefit for m in self.migration_history)
        
        return {
            'total_migrations': total_migrations,
            'total_cost': total_cost,
            'total_benefit': total_benefit,
            'avg_cost': total_cost / total_migrations if total_migrations > 0 else 0,
            'avg_benefit': total_benefit / total_migrations if total_migrations > 0 else 0,
            'net_benefit': total_benefit - total_cost,
            'migration_decisions': [
                {
                    'data_id': m.data_id,
                    'src': m.src_server,
                    'dst': m.dst_server,
                    'cost': m.migration_cost,
                    'benefit': m.expected_benefit
                }
                for m in self.migration_history[-10:]  # Last 10 migrations
            ]
        }
    
    def get_popularity_analysis(self, lambda_t: np.ndarray, q_t: np.ndarray) -> Dict:
        """
        Analyze data popularity distribution
        
        Args:
            lambda_t: Caching state
            q_t: Request matrix
        
        Returns:
            Popularity analysis dictionary
        """
        num_servers, num_data = lambda_t.shape
        
        # Calculate global popularity for each data item
        global_popularity = {}
        for data_id in range(num_data):
            total_requests = np.sum(q_t[:, data_id])
            global_popularity[data_id] = total_requests
        
        # Sort by popularity
        sorted_popularity = sorted(global_popularity.items(), key=lambda x: x[1], reverse=True)
        
        # Calculate cache hit ratio
        total_requests = np.sum(q_t)
        served_from_cache = 0
        for server_id in range(num_servers):
            for data_id in range(num_data):
                if lambda_t[server_id, data_id] == 1 and q_t[server_id, data_id] > 0:
                    served_from_cache += q_t[server_id, data_id]
        
        cache_hit_ratio = served_from_cache / total_requests if total_requests > 0 else 0
        
        # Find top popular data items not cached
        cached_data = set()
        for server_id in range(num_servers):
            for data_id in range(num_data):
                if lambda_t[server_id, data_id] == 1:
                    cached_data.add(data_id)
        
        uncached_popular = []
        for data_id, popularity in sorted_popularity:
            if data_id not in cached_data and popularity > 0:
                uncached_popular.append((data_id, popularity))
                if len(uncached_popular) >= 10:  # Top 10 uncached
                    break
        
        return {
            'total_requests': total_requests,
            'served_from_cache': served_from_cache,
            'cache_hit_ratio': cache_hit_ratio,
            'top_popular_data': sorted_popularity[:10],
            'top_uncached_popular': uncached_popular,
            'num_cached_items': len(cached_data),
            'cache_coverage': len(cached_data) / num_data if num_data > 0 else 0
        }