"""
Configuration file for uOEDM system
"""

class Config:
    """Global configuration"""
    
    # Experiment settings
    NUM_SERVERS = 30
    NUM_DATA_ITEMS = 400
    NUM_TIME_SLOTS = 200
    NUM_RUNS = 5
    
    # Network settings
    COVERAGE_RADIUS = 750.0  # meters
    INTRA_EDGE_LATENCY_RANGE = (5, 10)  # ms
    CLOUD_EDGE_LATENCY_RANGE = (60, 90)  # ms
    CONNECTION_PROBABILITY = 0.3
    
    # Cost model parameters
    C_e = 1.0  # Unit cost of data migration between edge servers
    C_c = 10.0  # Unit cost of data migration from cloud to edge
    C_u = 1.0  # Penalty cost per unit of data per hop
    L_BETA = 5  # Latency threshold for penalty
    L_M = 10  # Cloud to edge latency in hops
    
    # Uncertainty model parameters
    K = 10  # Number of discrete demand levels
    THETA = 0.1  # Tolerance for Kantorovich distance
    HISTORY_WINDOW = 100
    
    # Lyapunov optimization parameters
    V = 0.5  # Trade-off parameter
    L_AVG = 20.0  # Long-term average latency constraint
    L_MAX = 100.0  # Maximum per-slot latency
    
    # ADMM parameters
    RHO = 0.1  # Penalty parameter for ADMM
    MAX_ITERATIONS = 100
    CONVERGENCE_THRESHOLD = 1e-4
    
    # Random seeds for reproducibility
    RANDOM_SEED = 42
    
    # Logging settings
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Path settings
    DATA_PATH = "data/shanghai_telecom"
    RESULTS_PATH = "results"
    
    @classmethod
    def get_all_params(cls):
        """Get all configuration parameters"""
        return {k: v for k, v in cls.__dict__.items() 
                if not k.startswith('_') and not callable(v)}