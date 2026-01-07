"""
Optimization models for uOEDM system
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
import logging
from dataclasses import dataclass
import math

logger = logging.getLogger(__name__)

@dataclass
class MigrationCostModel:
    """Migration cost calculation model"""
    
    C_e: float = 1.0  # Unit cost of data migration between edge servers
    C_c: float = 10.0  # Unit cost of data migration from cloud to edge server
    C_u: float = 1.0  # Penalty cost per unit of data per hop
    L_beta: float = 5.0  # Latency threshold for penalty
    L_M: float = 10.0  # Cloud to edge latency in hops
    
    def calculate_migration_cost(self, gamma: np.ndarray, l_jm: np.ndarray, 
                               Y_im: np.ndarray) -> float:
        """
        Calculate migration cost according to Eq. (6)
        """
        if gamma.size == 0 or l_jm.size == 0 or Y_im.size == 0:
            return 0.0
        
        cost_edge = self.C_e * np.sum(gamma * l_jm * Y_im)
        cost_cloud = self.C_c * np.sum(1 - Y_im)
        return float(cost_edge + cost_cloud)
    
    def calculate_latency_penalty(self, l_jm: np.ndarray, q_jm: np.ndarray) -> float:
        """
        Calculate latency penalty according to Eq. (9)
        """
        if l_jm.size == 0 or q_jm.size == 0:
            return 0.0
        
        # Indicator for penalty (Eq. 7)
        n_jm = (l_jm >= self.L_beta).astype(float)
        
        # Latency penalty indicator (Eq. 8)
        theta_jm = l_jm * n_jm
        
        # Total penalty (Eq. 9)
        penalty = self.C_u * np.sum(theta_jm * q_jm)
        return float(penalty)
    
    def calculate_effective_latency(self, l_jm: np.ndarray, q_jm: np.ndarray) -> float:
        """
        Calculate average effective latency (Eq. in paper)
        """
        if l_jm.size == 0 or q_jm.size == 0:
            return 0.0
        
        n_jm = (l_jm >= self.L_beta).astype(float)
        theta_jm = l_jm * n_jm
        
        # Avoid division by zero
        total_penalized_requests = np.sum(q_jm * n_jm)
        if total_penalized_requests == 0:
            return 0.0
        
        effective_latency = np.sum(theta_jm * q_jm) / total_penalized_requests
        return float(effective_latency)

class LyapunovOptimizer:
    """Lyapunov optimization for online data migration"""
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.V = config.V
        self.L_avg = config.L_AVG
        self.L_max = config.L_MAX
        self.alpha = 0.0  # Virtual queue length (accumulated latency)
        
    def update_virtual_queue(self, l_alpha_t: float) -> float:
        """
        Update virtual queue according to Eq. (27)
        """
        self.alpha = max(self.alpha + l_alpha_t - self.L_avg, 0.0)
        return self.alpha
    
    def lyapunov_function(self) -> float:
        """
        Quadratic Lyapunov function (Eq. 33)
        """
        return 0.5 * self.alpha ** 2
    
    def calculate_drift_plus_penalty(self, l_alpha_t: float, system_cost: float) -> float:
        """
        Calculate drift-plus-penalty upper bound (Eq. 37)
        
        Args:
            l_alpha_t: Average effective latency at time slot t
            system_cost: System cost at time slot t
        
        Returns:
            Drift-plus-penalty value
        """
        # Drift upper bound (Eq. 36)
        constant_term = 0.5 * (self.L_max ** 2 + self.L_avg ** 2)
        drift_bound = constant_term + self.alpha * (l_alpha_t - self.L_avg)
        
        # Drift-plus-penalty (Eq. 37)
        drift_plus_penalty = drift_bound + self.V * system_cost
        
        return drift_plus_penalty
    
    def calculate_drift(self, l_alpha_t: float) -> float:
        """
        Calculate Lyapunov drift (Eq. 34-36)
        """
        # Simplified drift calculation
        drift = 0.5 * (l_alpha_t - self.L_avg) ** 2 + self.alpha * (l_alpha_t - self.L_avg)
        return drift
    
    def optimize_single_slot(self, migration_options: List[Dict], 
                           uncertainty_penalty: float) -> Dict:
        """
        Optimize for single time slot (Algorithm 2 logic)
        
        Args:
            migration_options: List of possible migration decisions with costs
            uncertainty_penalty: Penalty from uncertainty optimization
        
        Returns:
            Optimal migration decision
        """
        if not migration_options:
            return {'decision': None, 'value': float('inf')}
        
        best_decision = None
        best_value = float('inf')
        
        for option in migration_options:
            l_alpha_t = option.get('latency', 0.0)
            migration_cost = option.get('cost', 0.0)
            uncertainty_cost = option.get('uncertainty_cost', uncertainty_penalty)
            
            # Calculate system cost (Eq. 10)
            system_cost = migration_cost + uncertainty_cost
            
            # Calculate drift-plus-penalty
            dp_value = self.calculate_drift_plus_penalty(l_alpha_t, system_cost)
            
            if dp_value < best_value:
                best_value = dp_value
                best_decision = option
        
        return {
            'decision': best_decision,
            'value': best_value,
            'virtual_queue': self.alpha,
            'V_parameter': self.V
        }
    
    def reset(self):
        """Reset the optimizer state"""
        self.alpha = 0.0
    
    def get_state(self) -> Dict:
        """Get current optimizer state"""
        return {
            'virtual_queue': self.alpha,
            'V_parameter': self.V,
            'L_avg': self.L_avg,
            'L_max': self.L_max
        }

class OptimizationProblem:
    """Formal optimization problem formulation"""
    
    @staticmethod
    def formulate_uEDM_problem(lambda_t: np.ndarray, q_t: np.ndarray,
                             network, cost_model) -> Dict:
        """
        Formulate the uEDM optimization problem (P1 in paper)
        
        Args:
            lambda_t: Current caching state
            q_t: Current request matrix
            network: Edge network topology
            cost_model: Migration cost model
        
        Returns:
            Problem formulation dictionary
        """
        num_servers, num_data = lambda_t.shape
        
        # Calculate latency matrix
        l_jm = network.calculate_latency_matrix(lambda_t)
        
        # Calculate migration cost
        # Note: Simplified - actual implementation would use gamma and Y
        migration_cost = 0.0  # Placeholder
        
        # Calculate latency penalty
        latency_penalty = cost_model.calculate_latency_penalty(l_jm, q_t)
        
        # Calculate effective latency
        effective_latency = cost_model.calculate_effective_latency(l_jm, q_t)
        
        # Total system cost (Eq. 10)
        total_cost = migration_cost + latency_penalty
        
        # Constraints
        constraints = []
        
        # Capacity constraints (Eq. 2)
        for server_id in range(num_servers):
            server = network.servers[server_id]
            current_load = np.sum(lambda_t[server_id, :])
            constraints.append({
                'type': 'capacity',
                'server_id': server_id,
                'current_load': current_load,
                'capacity': server.storage_capacity,
                'violation': max(0, current_load - server.storage_capacity)
            })
        
        return {
            'total_cost': total_cost,
            'migration_cost': migration_cost,
            'latency_penalty': latency_penalty,
            'effective_latency': effective_latency,
            'constraints': constraints,
            'l_jm_matrix': l_jm,
            'num_servers': num_servers,
            'num_data': num_data
        }
    
    @staticmethod
    def check_constraints(lambda_t: np.ndarray, network) -> Dict:
        """
        Check if caching state satisfies constraints
        
        Returns:
            Dictionary with constraint satisfaction information
        """
        num_servers, num_data = lambda_t.shape
        violations = []
        satisfied = True
        
        for server_id in range(num_servers):
            server = network.servers[server_id]
            current_load = np.sum(lambda_t[server_id, :])
            
            if current_load > server.storage_capacity:
                satisfied = False
                violations.append({
                    'server_id': server_id,
                    'current_load': current_load,
                    'capacity': server.storage_capacity,
                    'excess': current_load - server.storage_capacity
                })
        
        return {
            'satisfied': satisfied,
            'violations': violations,
            'num_violations': len(violations),
            'total_load': np.sum(lambda_t),
            'total_capacity': sum(s.storage_capacity for s in network.servers.values())
        }