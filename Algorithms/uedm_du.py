"""
uEDM-DU: Distributed uncertainty optimization algorithm (Algorithm 1)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ADMMParameters:
    """ADMM algorithm parameters"""
    rho: float = 0.1  # Penalty parameter
    max_iterations: int = 100
    convergence_threshold: float = 1e-4
    verbose: bool = False

class uEDM_DU_Solver:
    """Distributed optimization solver for data popularity uncertainty"""
    
    def __init__(self, config, admm_params: Optional[ADMMParameters] = None):
        """
        Args:
            config: Configuration object
            admm_params: ADMM algorithm parameters
        """
        self.config = config
        
        if admm_params is None:
            self.admm_params = ADMMParameters(
                rho=config.RHO,
                max_iterations=config.MAX_ITERATIONS,
                convergence_threshold=config.CONVERGENCE_THRESHOLD
            )
        else:
            self.admm_params = admm_params
        
        self.K = config.K  # Number of demand levels
        
    def initialize_variables(self, edge_servers: List[int], 
                           data_items: List[int]) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """
        Initialize optimization variables
        
        Returns:
            Tuple of (p, q_hat, q, zeta, beta) dictionaries
        """
        p = {}  # Local probability distributions
        q_hat = {}  # Local copy of q
        q = {}  # Global q variables
        zeta = {}  # Auxiliary variables
        beta = {}  # Lagrange multipliers
        
        # Initialize with uniform distributions
        for server in edge_servers:
            for data in data_items:
                key = (server, data)
                p[key] = np.ones(self.K) / self.K
                q_hat[key] = np.zeros(self.K)
                q[key] = np.zeros(self.K)
                zeta[key] = 0.0
                beta[key] = np.zeros(self.K)
        
        return p, q_hat, q, zeta, beta
    
    def update_local_variables(self, key: Tuple[int, int], p: np.ndarray, 
                             q_hat: np.ndarray, zeta: float, q: np.ndarray,
                             beta: np.ndarray, history: List[float], 
                             demand_levels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Update local variables for a single (server, data) pair (Eq. 24)
        """
        K = self.K
        
        # Update probability distribution p
        if history:
            # Use recent history to update distribution
            recent_history = history[-min(10, len(history)):]
            hist_mean = np.mean(recent_history)
            hist_std = np.std(recent_history) if len(recent_history) > 1 else 1.0
            
            # Create Gaussian-like distribution around historical mean
            p_new = np.exp(-0.5 * ((demand_levels - hist_mean) / hist_std) ** 2)
            p_new = p_new / (p_new.sum() + 1e-10)
        else:
            p_new = np.ones(K) / K
        
        # Update q_hat (Eq. 24 simplified)
        q_hat_new = q + beta / self.admm_params.rho
        
        # Update zeta (expected value under p_new)
        zeta_new = np.sum(p_new * demand_levels)
        
        return p_new, q_hat_new, zeta_new
    
    def update_global_variables(self, q_hat: Dict, beta: Dict, 
                              edge_servers: List[int], data_items: List[int]) -> Dict:
        """
        Update global variables by aggregating local information (Eq. 25)
        """
        q_new = {}
        
        for server in edge_servers:
            for data in data_items:
                key = (server, data)
                # Simple averaging update
                q_new[key] = q_hat[key] - beta[key] / self.admm_params.rho
        
        return q_new
    
    def update_dual_variables(self, q_hat: Dict, q: Dict, beta: Dict,
                            edge_servers: List[int], data_items: List[int]) -> Dict:
        """
        Update dual variables (Eq. 26)
        """
        beta_new = {}
        
        for server in edge_servers:
            for data in data_items:
                key = (server, data)
                beta_new[key] = beta[key] + self.admm_params.rho * (q_hat[key] - q[key])
        
        return beta_new
    
    def check_convergence(self, q_hat: Dict, q: Dict, 
                         edge_servers: List[int], data_items: List[int]) -> float:
        """
        Check convergence of ADMM algorithm
        """
        total_diff = 0.0
        count = 0
        
        for server in edge_servers:
            for data in data_items:
                key = (server, data)
                diff = np.linalg.norm(q_hat[key] - q[key])
                total_diff += diff
                count += 1
        
        return total_diff / count if count > 0 else 0.0
    
    def solve(self, edge_servers: List[int], data_items: List[int],
              local_histories: Dict[Tuple[int, int], List[float]]) -> Dict:
        """
        Solve distributed uncertainty optimization (Algorithm 1)
        
        Args:
            edge_servers: List of edge server IDs
            data_items: List of data item IDs
            local_histories: Dictionary mapping (server_id, data_id) to request history
        
        Returns:
            Optimal q values (demand estimates)
        """
        logger.info("Starting uEDM-DU optimization")
        
        # Initialize variables
        p, q_hat, q, zeta, beta = self.initialize_variables(edge_servers, data_items)
        
        # Pre-compute demand levels
        demand_levels_cache = {}
        for key in local_histories:
            history = local_histories[key]
            if history:
                min_req = min(history)
                max_req = max(history)
                if max_req <= min_req:
                    max_req = min_req + 1
                demand_levels_cache[key] = np.linspace(min_req, max_req * 1.2, self.K)
            else:
                demand_levels_cache[key] = np.linspace(0, 1, self.K)
        
        # Main ADMM loop
        for iteration in range(self.admm_params.max_iterations):
            # Step 1: Update local variables in parallel
            p_new = {}
            q_hat_new = {}
            zeta_new = {}
            
            for server in edge_servers:
                for data in data_items:
                    key = (server, data)
                    history = local_histories.get(key, [])
                    demand_levels = demand_levels_cache.get(key, np.linspace(0, 1, self.K))
                    
                    p_val, q_hat_val, zeta_val = self.update_local_variables(
                        key, p[key], q_hat[key], zeta[key], q[key], beta[key],
                        history, demand_levels
                    )
                    
                    p_new[key] = p_val
                    q_hat_new[key] = q_hat_val
                    zeta_new[key] = zeta_val
            
            p, q_hat, zeta = p_new, q_hat_new, zeta_new
            
            # Step 2: Update global variables
            q = self.update_global_variables(q_hat, beta, edge_servers, data_items)
            
            # Step 3: Update dual variables
            beta = self.update_dual_variables(q_hat, q, beta, edge_servers, data_items)
            
            # Check convergence
            if iteration % 10 == 0:
                convergence = self.check_convergence(q_hat, q, edge_servers, data_items)
                
                if self.admm_params.verbose:
                    logger.debug(f"Iteration {iteration}, Convergence: {convergence:.6f}")
                
                if convergence < self.admm_params.convergence_threshold:
                    logger.info(f"uEDM-DU converged after {iteration} iterations")
                    break
        
        # Calculate expected demand estimates
        demand_estimates = {}
        for server in edge_servers:
            for data in data_items:
                key = (server, data)
                # Expected value under optimized distribution
                demand_levels = demand_levels_cache.get(key, np.linspace(0, 1, self.K))
                expected_demand = np.sum(p[key] * demand_levels)
                demand_estimates[key] = expected_demand
        
        logger.info("uEDM-DU optimization completed")
        
        return {
            'demand_estimates': demand_estimates,
            'probability_distributions': p,
            'global_variables': q,
            'local_variables': q_hat,
            'auxiliary_variables': zeta,
            'dual_variables': beta
        }
    
    def calculate_uncertainty_penalty(self, optimization_result: Dict,
                                    cost_model) -> float:
        """
        Calculate uncertainty penalty from optimization results
        
        Args:
            optimization_result: Results from solve() method
            cost_model: Migration cost model
        
        Returns:
            Uncertainty penalty term
        """
        demand_estimates = optimization_result['demand_estimates']
        
        # Simple penalty calculation: sum of expected demands weighted by cost
        total_penalty = 0.0
        for (server_id, data_id), expected_demand in demand_estimates.items():
            # Penalty proportional to expected demand
            penalty = cost_model.C_u * expected_demand
            total_penalty += penalty
        
        return total_penalty
    
    def get_uncertainty_metrics(self, optimization_result: Dict) -> Dict:
        """Get uncertainty quantification metrics"""
        p_distributions = optimization_result['probability_distributions']
        
        metrics = {
            'entropy_values': {},
            'variance_values': {},
            'confidence_intervals': {}
        }
        
        for key, p in p_distributions.items():
            # Calculate entropy (uncertainty measure)
            entropy = -np.sum(p * np.log(p + 1e-10))
            metrics['entropy_values'][key] = entropy
            
            # Calculate variance
            # For simplicity, use index as proxy for demand level
            indices = np.arange(len(p))
            mean = np.sum(indices * p)
            variance = np.sum(p * (indices - mean) ** 2)
            metrics['variance_values'][key] = variance
            
            # Calculate 95% confidence interval
            cumulative = np.cumsum(p)
            lower_idx = np.where(cumulative >= 0.025)[0]
            upper_idx = np.where(cumulative >= 0.975)[0]
            
            lower = lower_idx[0] if len(lower_idx) > 0 else 0
            upper = upper_idx[0] if len(upper_idx) > 0 else len(p) - 1
            
            metrics['confidence_intervals'][key] = (lower, upper)
        
        return metrics