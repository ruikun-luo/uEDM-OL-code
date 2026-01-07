"""
Edge network topology model
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass, field
import random

logger = logging.getLogger(__name__)

@dataclass
class EdgeServer:
    """Edge server configuration"""
    server_id: int
    storage_capacity: int
    location: Tuple[float, float]
    coverage_radius: float = 750.0
    base_station_id: Optional[int] = None
    current_load: int = 0
    cached_data: set = field(default_factory=set)
    
    def has_capacity(self) -> bool:
        """Check if server has available capacity"""
        return self.current_load < self.storage_capacity
    
    def cache_data(self, data_id: int) -> bool:
        """Cache data item if capacity allows"""
        if self.has_capacity() and data_id not in self.cached_data:
            self.cached_data.add(data_id)
            self.current_load += 1
            return True
        return False
    
    def evict_data(self, data_id: int) -> bool:
        """Evict data item from cache"""
        if data_id in self.cached_data:
            self.cached_data.remove(data_id)
            self.current_load -= 1
            return True
        return False

class EdgeNetworkTopology:
    """Edge network topology manager"""
    
    def __init__(self, config, base_stations: List[Dict] = None):
        """
        Args:
            config: Configuration object
            base_stations: List of base station dictionaries (optional)
        """
        self.config = config
        self.num_servers = config.NUM_SERVERS
        self.graph = nx.Graph()
        self.servers: Dict[int, EdgeServer] = {}
        
        # Initialize servers
        self._initialize_servers(base_stations)
        
        # Create network connections
        self._create_network_topology()
    
    def _initialize_servers(self, base_stations: Optional[List[Dict]]):
        """Initialize edge servers"""
        for i in range(self.num_servers):
            if base_stations and i < len(base_stations):
                station = base_stations[i]
                location = (station['latitude'], station['longitude'])
                coverage_radius = station['coverage_radius']
                base_station_id = station['id']
            else:
                # Generate random location
                location = (random.uniform(0, 1000), random.uniform(0, 1000))
                coverage_radius = self.config.COVERAGE_RADIUS
                base_station_id = i
            
            # Generate storage capacity
            capacity = random.randint(100, 200)
            
            server = EdgeServer(
                server_id=i,
                storage_capacity=capacity,
                location=location,
                coverage_radius=coverage_radius,
                base_station_id=base_station_id
            )
            
            self.servers[i] = server
            self.graph.add_node(i, server=server)
    
    def _create_network_topology(self):
        """Create network topology with connections between servers"""
        positions = {i: server.location for i, server in self.servers.items()}
        
        # Calculate distances between servers
        distances = {}
        for i in range(self.num_servers):
            for j in range(i + 1, self.num_servers):
                pos_i = np.array(positions[i])
                pos_j = np.array(positions[j])
                distance = np.linalg.norm(pos_i - pos_j)
                distances[(i, j)] = distance
        
        # Connect servers based on distance and probability
        for (i, j), distance in distances.items():
            connection_prob = self.config.CONNECTION_PROBABILITY * np.exp(-distance / 500)
            
            if random.random() < connection_prob:
                # Intra-edge latency between 5-10ms as per paper
                latency = random.uniform(*self.config.INTRA_EDGE_LATENCY_RANGE)
                
                # Add edge with weight as latency
                self.graph.add_edge(i, j, weight=latency, hops=1, distance=distance)
    
    def get_shortest_path_hops(self, src: int, dst: int) -> int:
        """Get number of hops between servers"""
        try:
            if src == dst:
                return 0
            
            path = nx.shortest_path(self.graph, source=src, target=dst, weight=None)
            return len(path) - 1
        except nx.NetworkXNoPath:
            return float('inf')
    
    def get_shortest_path_latency(self, src: int, dst: int) -> float:
        """Get latency between servers"""
        try:
            if src == dst:
                return 0
            
            return nx.shortest_path_length(self.graph, source=src, target=dst, weight='weight')
        except nx.NetworkXNoPath:
            return float('inf')
    
    def get_cloud_latency(self, server_id: int) -> float:
        """Get latency from cloud to edge server"""
        return random.uniform(*self.config.CLOUD_EDGE_LATENCY_RANGE)
    
    def get_nearest_server_with_data(self, request_server: int, data_id: int, 
                                   caching_state: np.ndarray) -> Tuple[Optional[int], int]:
        """
        Find nearest server caching the requested data
        
        Args:
            request_server: Server where request originates
            data_id: Requested data ID
            caching_state: Current caching state matrix
        
        Returns:
            Tuple of (server_id, hops) or (None, inf) if not found
        """
        min_hops = float('inf')
        nearest_server = None
        
        for server_id in range(self.num_servers):
            if caching_state[server_id, data_id] == 1:
                hops = self.get_shortest_path_hops(request_server, server_id)
                if hops < min_hops:
                    min_hops = hops
                    nearest_server = server_id
        
        return nearest_server, min_hops
    
    def calculate_latency_matrix(self, caching_state: np.ndarray) -> np.ndarray:
        """
        Calculate latency matrix l_jm (Eq. 4 in paper)
        
        Args:
            caching_state: Binary matrix indicating data caching
            
        Returns:
            Latency matrix of shape (num_servers, num_data_items)
        """
        num_servers, num_data = caching_state.shape
        latency_matrix = np.zeros((num_servers, num_data))
        
        for server_j in range(num_servers):
            for data_m in range(num_data):
                # Find nearest server caching this data
                nearest_server, hops = self.get_nearest_server_with_data(
                    server_j, data_m, caching_state
                )
                
                if nearest_server is not None:
                    latency_matrix[server_j, data_m] = hops
                else:
                    # Data not cached anywhere, use cloud latency
                    latency_matrix[server_j, data_m] = self.config.L_M
        
        return latency_matrix
    
    def get_server_load_distribution(self) -> Dict:
        """Get current load distribution across servers"""
        loads = []
        capacities = []
        
        for server in self.servers.values():
            loads.append(server.current_load)
            capacities.append(server.storage_capacity)
        
        return {
            'loads': loads,
            'capacities': capacities,
            'utilization': [l/c if c > 0 else 0 for l, c in zip(loads, capacities)]
        }
    
    def visualize_network(self, save_path: Optional[str] = None):
        """Visualize network topology"""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 8))
            
            # Get positions
            pos = {i: self.servers[i].location for i in range(self.num_servers)}
            
            # Draw network
            nx.draw(self.graph, pos, with_labels=True, node_size=300, 
                   node_color='lightblue', font_size=8, font_weight='bold')
            
            # Draw edge weights
            edge_labels = nx.get_edge_attributes(self.graph, 'weight')
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=6)
            
            plt.title("Edge Network Topology")
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Network visualization saved to {save_path}")
            else:
                plt.show()
                
            plt.close()
            
        except ImportError:
            logger.warning("Matplotlib not installed. Skipping visualization.")
    
    def save_topology(self, filepath: str):
        """Save network topology to file"""
        import json
        
        topology_data = {
            'servers': [
                {
                    'server_id': s.server_id,
                    'capacity': s.storage_capacity,
                    'location': s.location,
                    'coverage_radius': s.coverage_radius,
                    'base_station_id': s.base_station_id,
                    'current_load': s.current_load,
                    'cached_data': list(s.cached_data)
                }
                for s in self.servers.values()
            ],
            'edges': [
                {
                    'source': u,
                    'target': v,
                    'weight': data['weight'],
                    'hops': data['hops'],
                    'distance': data.get('distance', 0)
                }
                for u, v, data in self.graph.edges(data=True)
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(topology_data, f, indent=2)
        
        logger.info(f"Network topology saved to {filepath}")
    
    def load_topology(self, filepath: str):
        """Load network topology from file"""
        import json
        
        with open(filepath, 'r') as f:
            topology_data = json.load(f)
        
        # Clear existing data
        self.servers.clear()
        self.graph.clear()
        
        # Load servers
        for server_data in topology_data['servers']:
            server = EdgeServer(
                server_id=server_data['server_id'],
                storage_capacity=server_data['capacity'],
                location=tuple(server_data['location']),
                coverage_radius=server_data['coverage_radius'],
                base_station_id=server_data['base_station_id'],
                current_load=server_data['current_load']
            )
            server.cached_data = set(server_data['cached_data'])
            
            self.servers[server.server_id] = server
            self.graph.add_node(server.server_id, server=server)
        
        # Load edges
        for edge_data in topology_data['edges']:
            self.graph.add_edge(
                edge_data['source'],
                edge_data['target'],
                weight=edge_data['weight'],
                hops=edge_data['hops'],
                distance=edge_data.get('distance', 0)
            )
        
        logger.info(f"Network topology loaded from {filepath}")