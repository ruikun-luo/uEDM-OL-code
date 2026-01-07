"""
Basic tests for uOEDM system
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import Config
from models.network import EdgeNetworkTopology
from models.uncertainty import DataPopularityUncertainty
from models.optimization import MigrationCostModel, LyapunovOptimizer
from models.migration import DataMigrationManager

class TestConfig(unittest.TestCase):
    """Test configuration"""
    
    def test_config_parameters(self):
        """Test that config parameters are set"""
        config = Config()
        self.assertIsInstance(config.NUM_SERVERS, int)
        self.assertIsInstance(config.NUM_DATA_ITEMS, int)
        self.assertGreater(config.NUM_SERVERS, 0)
        self.assertGreater(config.NUM_DATA_ITEMS, 0)

class TestNetwork(unittest.TestCase):
    """Test network functionality"""
    
    def setUp(self):
        self.config = Config()
        self.network = EdgeNetworkTopology(self.config)
    
    def test_network_creation(self):
        """Test network creation"""
        self.assertEqual(len(self.network.servers), self.config.NUM_SERVERS)
        self.assertGreater(len(self.network.graph.nodes), 0)
    
    def test_shortest_path(self):
        """Test shortest path calculation"""
        # Test with existing nodes
        if self.config.NUM_SERVERS >= 2:
            hops = self.network.get_shortest_path_hops(0, 1)
            self.assertIsInstance(hops, (int, float))
    
    def test_latency_matrix(self):
        """Test latency matrix calculation"""
        num_servers = self.config.NUM_SERVERS
        num_data = min(10, self.config.NUM_DATA_ITEMS)
        
        # Create random caching state
        lambda_t = np.zeros((num_servers, num_data))
        for i in range(min(num_servers, 5)):
            for j in range(min(num_data, 5)):
                lambda_t[i, j] = 1
        
        l_jm = self.network.calculate_latency_matrix(lambda_t)
        self.assertEqual(l_jm.shape, (num_servers, num_data))

class TestUncertainty(unittest.TestCase):
    """Test uncertainty modeling"""
    
    def setUp(self):
        self.config = Config()
        self.uncertainty = DataPopularityUncertainty(self.config)
    
    def test_reference_distribution(self):
        """Test reference distribution construction"""
        history = [1.0, 2.0, 3.0, 4.0, 5.0]
        p_ref = self.uncertainty.construct_reference_distribution(history)
        
        self.assertEqual(len(p_ref), self.config.K)
        self.assertAlmostEqual(np.sum(p_ref), 1.0, places=6)
    
    def test_history_update(self):
        """Test request history update"""
        self.uncertainty.update_history(0, 0, 10.0)
        history = self.uncertainty.get_history(0, 0)
        
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0], 10.0)

class TestOptimization(unittest.TestCase):
    """Test optimization models"""
    
    def setUp(self):
        self.config = Config()
        self.cost_model = MigrationCostModel()
        self.lyapunov = LyapunovOptimizer(self.config)
    
    def test_cost_calculation(self):
        """Test migration cost calculation"""
        # Test with dummy data
        gamma = np.array([[1, 0], [0, 1]])
        l_jm = np.array([[1, 2], [3, 4]])
        Y_im = np.array([[1, 1], [1, 1]])
        
        cost = self.cost_model.calculate_migration_cost(gamma, l_jm, Y_im)
        self.assertIsInstance(cost, float)
    
    def test_lyapunov_optimizer(self):
        """Test Lyapunov optimizer"""
        # Test virtual queue update
        initial_alpha = self.lyapunov.alpha
        self.lyapunov.update_virtual_queue(10.0)
        self.assertNotEqual(self.lyapunov.alpha, initial_alpha)
        
        # Test drift calculation
        drift = self.lyapunov.calculate_drift(15.0)
        self.assertIsInstance(drift, float)

class TestMigration(unittest.TestCase):
    """Test migration management"""
    
    def setUp(self):
        self.config = Config()
        self.config.NUM_SERVERS = 5
        self.config.NUM_DATA_ITEMS = 10
        
        from models.network import EdgeNetworkTopology
        self.network = EdgeNetworkTopology(self.config)
        self.migration_manager = DataMigrationManager(self.config, self.network)
    
    def test_caching_initialization(self):
        """Test caching state initialization"""
        lambda_t = self.migration_manager.initialize_caching_state()
        self.assertEqual(lambda_t.shape, (self.config.NUM_SERVERS, self.config.NUM_DATA_ITEMS))
        
        # Check that total cached items doesn't exceed total capacity
        total_capacity = sum(s.storage_capacity for s in self.network.servers.values())
        total_cached = np.sum(lambda_t)
        self.assertLessEqual(total_cached, total_capacity)
    
    def test_migration_evaluation(self):
        """Test migration evaluation"""
        # Initialize caching state
        lambda_t = self.migration_manager.initialize_caching_state()
        
        # Create dummy request matrix
        q_t = np.random.rand(self.config.NUM_SERVERS, self.config.NUM_DATA_ITEMS)
        
        from models.optimization import MigrationCostModel
        cost_model = MigrationCostModel()
        
        # Generate migration candidates
        candidates = self.migration_manager.generate_migration_candidates(lambda_t, q_t, cost_model)
        self.assertIsInstance(candidates, list)

def run_all_tests():
    """Run all tests"""
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTest(unittest.makeSuite(TestConfig))
    suite.addTest(unittest.makeSuite(TestNetwork))
    suite.addTest(unittest.makeSuite(TestUncertainty))
    suite.addTest(unittest.makeSuite(TestOptimization))
    suite.addTest(unittest.makeSuite(TestMigration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)