"""
Data popularity uncertainty modeling using Distributionally Robust Optimization (DRO)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from enum import Enum
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass

logger = logging.getLogger(__name__)

class DistanceMetric(Enum):
    """Distance metrics for uncertainty sets"""
    KANTOROVICH = "kantorovich"
    WASSERSTEIN = "wasserstein"
    TOTAL_VARIATION = "total_variation"
    KL_DIVERGENCE = "kl_divergence"

@dataclass
class UncertaintySet:
    """Uncertainty set configuration"""
    metric: DistanceMetric = DistanceMetric.KANTOROVICH
    theta: float = 0.1  # Radius of uncertainty set
    K: int = 10  # Number of discrete demand levels
    confidence_level: float = 0.95

class DataPopularityUncertainty:
    """Data popularity uncertainty modeling using DRO"""
    
    def __init__(self, config, uncertainty_set: Optional[UncertaintySet] = None):
        """
        Args:
            config: Configuration object
            uncertainty_set: Uncertainty set configuration
        """
        self.config = config
        
        if uncertainty_set is None:
            self.uncertainty_set = UncertaintySet(
                metric=DistanceMetric.KANTOROVICH,
                theta=config.THETA,
                K=config.K,
                confidence_level=0.95
            )
        else:
            self.uncertainty_set = uncertainty_set
        
        self.history_window = config.HISTORY_WINDOW
        self.request_histories: Dict[Tuple[int, int], List[float]] = {}
        
    def update_history(self, server_id: int, data_id: int, request_count: float):
        """Update request history for a (server, data) pair"""
        key = (server_id, data_id)
        if key not in self.request_histories:
            self.request_histories[key] = []
        
        self.request_histories[key].append(request_count)
        
        # Keep only recent history
        if len(self.request_histories[key]) > self.history_window:
            self.request_histories[key] = self.request_histories[key][-self.history_window:]
    
    def get_history(self, server_id: int, data_id: int) -> List[float]:
        """Get request history for a (server, data) pair"""
        return self.request_histories.get((server_id, data_id), [])
    
    def construct_reference_distribution(self, request_history: List[float]) -> np.ndarray:
        """
        Construct reference distribution from request history (Eq. 14)
        
        Args:
            request_history: List of historical request counts
        
        Returns:
            Reference probability distribution over K bins
        """
        K = self.uncertainty_set.K
        
        if len(request_history) == 0:
            return np.ones(K) / K
        
        # Discretize sample space into K bins
        max_request = max(request_history) if request_history else 1
        min_request = min(request_history) if request_history else 0
        
        # Ensure positive range
        if max_request <= min_request:
            max_request = min_request + 1
        
        bin_edges = np.linspace(min_request, max_request * 1.2, K + 1)
        
        # Count observations in each bin
        counts = np.zeros(K)
        for req in request_history[-self.history_window:]:
            for k in range(K):
                if bin_edges[k] <= req < bin_edges[k + 1]:
                    counts[k] += 1
                    break
            else:
                # If request equals max_request * 1.2, put in last bin
                counts[-1] += 1
        
        # Empirical probabilities
        total = counts.sum()
        if total > 0:
            p_ref = counts / total
        else:
            p_ref = np.ones(K) / K
            
        return p_ref
    
    def calculate_kantorovich_distance(self, p_ref: np.ndarray, p_actual: np.ndarray,
                                     demand_levels: np.ndarray) -> float:
        """
        Calculate Kantorovich distance between two distributions (Eq. 16-17)
        
        Args:
            p_ref: Reference distribution
            p_actual: Actual distribution
            demand_levels: Demand levels for each bin
        
        Returns:
            Kantorovich distance
        """
        # Simple implementation using Earth Mover's Distance approximation
        K = len(p_ref)
        
        # Create cost matrix (absolute difference between bin centers)
        cost_matrix = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                cost_matrix[i, j] = abs(demand_levels[i] - demand_levels[j])
        
        # Use linear sum assignment for simplified EMD calculation
        try:
            # This is a simplified version - actual EMD requires solving a linear program
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            distance = cost_matrix[row_ind, col_ind].sum() / K
        except:
            # Fallback to simple L1 distance
            distance = np.sum(np.abs(p_ref - p_actual))
        
        return distance
    
    def construct_confidence_set(self, p_ref: np.ndarray, demand_levels: np.ndarray) -> List[np.ndarray]:
        """
        Construct confidence set using Kantorovich distance (Eq. 15)
        
        Returns:
            List of distributions within the confidence set
        """
        # Generate candidate distributions within distance theta
        candidates = []
        n_candidates = 50
        
        for _ in range(n_candidates):
            # Generate random perturbation
            perturbation = np.random.normal(0, 0.05, self.uncertainty_set.K)
            perturbation = perturbation - perturbation.mean()  # Ensure sum to 0
            p_candidate = p_ref + perturbation
            
            # Ensure non-negative and normalize
            p_candidate = np.maximum(p_candidate, 0)
            p_candidate = p_candidate / (p_candidate.sum() + 1e-10)
            
            # Check if within confidence set
            distance = self.calculate_kantorovich_distance(p_ref, p_candidate, demand_levels)
            if distance <= self.uncertainty_set.theta:
                candidates.append(p_candidate)
        
        return candidates if candidates else [p_ref]
    
    def get_worst_case_distribution(self, p_ref: np.ndarray, demand_levels: np.ndarray,
                                   cost_function: callable) -> np.ndarray:
        """
        Find worst-case distribution within confidence set
        
        Args:
            p_ref: Reference distribution
            demand_levels: Demand levels for each bin
            cost_function: Function that takes distribution and returns cost
        
        Returns:
            Worst-case distribution
        """
        candidates = self.construct_confidence_set(p_ref, demand_levels)
        
        worst_dist = p_ref
        worst_cost = -float('inf')
        
        for candidate in candidates:
            cost = cost_function(candidate, demand_levels)
            if cost > worst_cost:
                worst_cost = cost
                worst_dist = candidate
        
        return worst_dist
    
    def get_demand_levels(self, request_history: List[float]) -> np.ndarray:
        """Get demand levels for distribution discretization"""
        if not request_history:
            return np.linspace(0, 1, self.uncertainty_set.K)
        
        min_req = min(request_history)
        max_req = max(request_history)
        
        if max_req <= min_req:
            max_req = min_req + 1
        
        return np.linspace(min_req, max_req * 1.2, self.uncertainty_set.K)