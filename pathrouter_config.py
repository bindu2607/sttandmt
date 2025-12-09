# ============================================================================
# PATHROUTER v2.0 - CONFIGURATION MODULE
# ============================================================================

import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class PathRouterConfig:
    """Main configuration for PathRouter"""
    
    # Session management
    max_sessions: int = 1000
    session_timeout_sec: float = 300.0  # 5 minutes
    idle_cleanup_interval_sec: float = 60.0
    
    # Lane management
    max_lanes_per_session: int = 10
    lane_monitor_interval_sec: float = 1.0
    lane_stall_timeout_sec: float = 5.0
    max_lane_errors: int = 5
    
    # Async/Queue management
    max_queue_size: int = 1000
    queue_timeout_sec: float = 30.0
    
    # Path selection
    path_selection_timeout_ms: float = 5.0
    
    # Health scoring
    health_check_interval_sec: float = 1.0
    health_score_threshold: float = 30.0  # Below this = unhealthy
    
    # Metrics
    metrics_window_size: int = 100
    latency_percentile: float = 95.0
    
    # Recovery
    max_retry_attempts: int = 3
    backoff_base_sec: float = 2.0
    max_backoff_sec: float = 30.0
    
    # Performance tuning
    enable_caching: bool = True
    cache_size: int = 10000
    cache_ttl_sec: float = 300.0
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = "./pathrouter.log"
    
    # Language pairs
    supported_language_pairs: Dict[str, list] = None
    
    def __post_init__(self):
        if self.supported_language_pairs is None:
            self.supported_language_pairs = {
                'en': ['hi', 'es', 'fr'],
                'hi': ['en', 'es', 'fr'],
                'es': ['en', 'hi', 'fr'],
                'fr': ['en', 'hi', 'es']
            }
    
    @classmethod
    def from_env(cls) -> 'PathRouterConfig':
        """Load config from environment variables"""
        return cls(
            max_sessions=int(os.getenv('PR_MAX_SESSIONS', '1000')),
            session_timeout_sec=float(os.getenv('PR_SESSION_TIMEOUT', '300')),
            max_lanes_per_session=int(os.getenv('PR_MAX_LANES', '10')),
            queue_timeout_sec=float(os.getenv('PR_QUEUE_TIMEOUT', '30')),
            log_level=os.getenv('PR_LOG_LEVEL', 'INFO'),
            log_file=os.getenv('PR_LOG_FILE', './pathrouter.log')
        )
    
    @classmethod
    def from_json(cls, filepath: str) -> 'PathRouterConfig':
        """Load config from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)
    
    def to_json(self, filepath: str):
        """Save config to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(asdict(self), f, indent=2)
    
    def validate(self) -> bool:
        """Validate configuration"""
        errors = []
        
        if self.max_sessions < 10:
            errors.append("max_sessions must be >= 10")
        
        if self.session_timeout_sec < 10:
            errors.append("session_timeout_sec must be >= 10")
        
        if self.queue_timeout_sec < 5:
            errors.append("queue_timeout_sec must be >= 5")
        
        if self.max_retry_attempts < 1:
            errors.append("max_retry_attempts must be >= 1")
        
        if errors:
            print("Configuration errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        return True

# Default configuration
DEFAULT_CONFIG = PathRouterConfig()

# Production configuration
PRODUCTION_CONFIG = PathRouterConfig(
    max_sessions=5000,
    session_timeout_sec=600.0,
    max_lanes_per_session=20,
    queue_timeout_sec=45.0,
    health_score_threshold=20.0,
    enable_caching=True,
    cache_size=50000,
    log_level="INFO"
)

# Development configuration
DEV_CONFIG = PathRouterConfig(
    max_sessions=100,
    session_timeout_sec=120.0,
    max_lanes_per_session=5,
    queue_timeout_sec=15.0,
    health_score_threshold=50.0,
    enable_caching=True,
    log_level="DEBUG"
)

def get_config(env: str = "development") -> PathRouterConfig:
    """Get configuration for environment"""
    if env == "production":
        return PRODUCTION_CONFIG
    elif env == "development":
        return DEV_CONFIG
    else:
        return DEFAULT_CONFIG
