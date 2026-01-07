"""
Shanghai Telecom dataset loader and simulator
Based on the Shanghai Telecom dataset
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
import os

logger = logging.getLogger(__name__)

@dataclass
class UserRequest:
    """User request record"""
    user_id: int
    base_station_id: int
    timestamp: datetime
    data_item_id: Optional[int] = None
    request_count: int = 1

class ShanghaiTelecomSimulator:
    """Simulator for Shanghai Telecom dataset patterns"""
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config
        self.users = []
        self.base_stations = []
        self.request_patterns = {}
        
        # Initialize simulation parameters
        self.num_users = 9481  # From paper
        self.num_base_stations = 3233  # From paper
        self.total_records = 7200000  # 7.2 million records
        
        # Time parameters
        self.start_time = datetime(2023, 1, 1)
        self.end_time = self.start_time + timedelta(days=180)  # 6 months
        
        # Spatial parameters
        self.city_center = (31.2304, 121.4737)  # Shanghai coordinates
        self.city_radius = 20  # km
        
        # Initialize patterns
        self._initialize_patterns()
    
    def _initialize_patterns(self):
        """Initialize request patterns"""
        
        # Daily patterns: commute hours, lunch breaks, evening peaks
        self.daily_pattern = {
            'morning_peak': (7, 9, 2.0),   # 7-9 AM, intensity 2.0
            'midday': (12, 14, 1.5),       # 12-2 PM, intensity 1.5
            'evening_peak': (17, 20, 2.5), # 5-8 PM, intensity 2.5
            'night': (22, 24, 0.5),        # 10 PM-12 AM, intensity 0.5
            'default': 1.0
        }
        
        # Weekly patterns: weekdays vs weekends
        self.weekly_pattern = {
            'weekday': 1.2,
            'weekend': 0.8
        }
        
        # Spatial patterns: business districts, residential areas, transit hubs
        self.spatial_patterns = {
            'business': {'intensity': 2.0, 'radius': 2.0},
            'residential': {'intensity': 1.0, 'radius': 3.0},
            'transit': {'intensity': 3.0, 'radius': 1.0},
            'commercial': {'intensity': 1.8, 'radius': 2.5},
            'default': {'intensity': 1.0, 'radius': 5.0}
        }
        
        # Data item popularity distribution (Zipf-like)
        self.popularity_alpha = 1.2  # Zipf parameter
        
    def generate_base_stations(self, num_servers: int) -> List[Dict]:
        """
        Generate base stations with geographical attributes
        
        Args:
            num_servers: Number of edge servers/base stations
        
        Returns:
            List of base station dictionaries
        """
        base_stations = []
        
        for i in range(num_servers):
            # Generate random position around city center
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(0, self.city_radius)
            
            lat = self.city_center[0] + radius * np.cos(angle) / 110.574
            lon = self.city_center[1] + radius * np.sin(angle) / (111.320 * np.cos(np.radians(lat)))
            
            # Assign area type based on distance from center
            distance = radius
            if distance < 5:
                area_type = 'business'
            elif distance < 10:
                area_type = 'commercial'
            elif distance < 15:
                area_type = 'residential'
            else:
                area_type = 'default'
            
            # Assign transit hub status with probability
            is_transit = np.random.random() < 0.1  # 10% are transit hubs
            
            base_stations.append({
                'id': i,
                'latitude': lat,
                'longitude': lon,
                'area_type': 'transit' if is_transit else area_type,
                'coverage_radius': self.config.COVERAGE_RADIUS,
                'user_density': self._get_area_intensity(area_type, is_transit)
            })
        
        return base_stations
    
    def _get_area_intensity(self, area_type: str, is_transit: bool) -> float:
        """Get request intensity for area type"""
        if is_transit:
            return self.spatial_patterns['transit']['intensity']
        return self.spatial_patterns.get(area_type, self.spatial_patterns['default'])['intensity']
    
    def _get_time_intensity(self, hour: int, is_weekend: bool) -> float:
        """Get request intensity for time of day"""
        base_intensity = self.daily_pattern['default']
        
        for period, (start, end, intensity) in self.daily_pattern.items():
            if isinstance(intensity, tuple):
                if start <= hour < end:
                    base_intensity = intensity[2]
                    break
        
        # Adjust for weekday/weekend
        if is_weekend:
            base_intensity *= self.weekly_pattern['weekend']
        else:
            base_intensity *= self.weekly_pattern['weekday']
        
        return base_intensity
    
    def generate_requests(self, time_slot: int, num_data_items: int) -> np.ndarray:
        """
        Generate requests for a time slot following Shanghai Telecom patterns
        
        Args:
            time_slot: Current time slot (0-indexed)
            num_data_items: Number of data items
        
        Returns:
            Request matrix of shape (num_servers, num_data_items)
        """
        num_servers = len(self.base_stations)
        request_matrix = np.zeros((num_servers, num_data_items))
        
        # Convert time slot to datetime
        slot_duration = 15  # 15 minutes per slot
        total_minutes = time_slot * slot_duration
        current_time = self.start_time + timedelta(minutes=total_minutes)
        
        # Get time parameters
        hour = current_time.hour
        is_weekend = current_time.weekday() >= 5  # Saturday or Sunday
        
        # Generate base popularity for data items (Zipf distribution)
        ranks = np.arange(1, num_data_items + 1)
        base_popularity = 1 / (ranks ** self.popularity_alpha)
        base_popularity = base_popularity / base_popularity.sum() * 100  # Scale
        
        # Add temporal trends (some items become temporarily popular)
        temporal_factor = np.ones(num_data_items)
        if time_slot % 96 == 0:  # Every day
            # Randomly select some items to become popular
            hot_items = np.random.choice(num_data_items, size=5, replace=False)
            temporal_factor[hot_items] = np.random.uniform(2.0, 5.0, size=5)
        
        # Add spatial trends (some items popular in specific areas)
        spatial_factor = np.ones((num_servers, num_data_items))
        for server_id, station in enumerate(self.base_stations):
            area_type = station['area_type']
            
            # Different area types have different content preferences
            if area_type == 'business':
                # Business areas prefer work-related content
                work_items = np.random.choice(num_data_items, size=20, replace=False)
                spatial_factor[server_id, work_items] *= 1.5
            elif area_type == 'residential':
                # Residential areas prefer entertainment
                entertainment_items = np.random.choice(num_data_items, size=20, replace=False)
                spatial_factor[server_id, entertainment_items] *= 1.8
            elif area_type == 'transit':
                # Transit hubs have diverse, fast-changing preferences
                transit_items = np.random.choice(num_data_items, size=10, replace=False)
                spatial_factor[server_id, transit_items] *= np.random.uniform(1.0, 3.0, size=10)
        
        # Generate requests for each server and data item
        for server_id in range(num_servers):
            station = self.base_stations[server_id]
            
            # Base intensity from spatial pattern
            spatial_intensity = station['user_density']
            
            # Time intensity
            time_intensity = self._get_time_intensity(hour, is_weekend)
            
            # Total intensity for this server
            total_intensity = spatial_intensity * time_intensity
            
            # Generate requests for each data item
            for data_id in range(num_data_items):
                # Base popularity
                base = base_popularity[data_id]
                
                # Apply temporal and spatial factors
                popularity = base * temporal_factor[data_id] * spatial_factor[server_id, data_id]
                
                # Add random noise
                noise = np.random.normal(0, 0.3)
                
                # Calculate final request count (Poisson-like)
                lambda_param = total_intensity * popularity / 100 + 0.1
                requests = np.random.poisson(lambda_param) + max(0, noise)
                
                request_matrix[server_id, data_id] = requests
        
        return request_matrix
    
    def save_simulation_data(self, filepath: str):
        """Save simulation configuration and patterns"""
        import json
        
        data = {
            'base_stations': self.base_stations,
            'patterns': {
                'daily': self.daily_pattern,
                'weekly': self.weekly_pattern,
                'spatial': self.spatial_patterns
            },
            'parameters': {
                'num_users': self.num_users,
                'num_base_stations': self.num_base_stations,
                'total_records': self.total_records,
                'popularity_alpha': self.popularity_alpha
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Simulation data saved to {filepath}")
    
    def load_simulation_data(self, filepath: str):
        """Load simulation configuration and patterns"""
        import json
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.base_stations = data['base_stations']
        self.daily_pattern = data['patterns']['daily']
        self.weekly_pattern = data['patterns']['weekly']
        self.spatial_patterns = data['patterns']['spatial']
        
        logger.info(f"Simulation data loaded from {filepath}")

class RealDatasetLoader:
    """Loader for real Shanghai Telecom dataset (placeholder)"""
    
    @staticmethod
    def load_dataset(filepath: str) -> pd.DataFrame:
        """
        Load Shanghai Telecom dataset
        
        Note: This is a placeholder. In practice, you would load the actual dataset.
        """
        logger.warning("Using simulated data. For real data, implement this method.")
        
        # Return empty DataFrame with expected columns
        columns = ['user_id', 'base_station_id', 'timestamp', 'activity_type', 'duration']
        return pd.DataFrame(columns=columns)
    
    @staticmethod
    def preprocess_data(df: pd.DataFrame) -> Dict:
        """Preprocess dataset for edge computing simulation"""
        # Placeholder implementation
        return {
            'user_locations': {},
            'request_patterns': {},
            'temporal_distribution': {}
        }