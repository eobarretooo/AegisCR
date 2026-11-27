"""AegisCR: Autonomous AI Agent Architecture for Clash Royale.

Phases 1 & 2: Core Foundation, Contracts, Thread-Safe Capture, and Belief State.
"""

__version__ = "0.1.0"
__schema_version__ = "1.0.0"

from aegiscr.config import AegisConfig, load_config
from aegiscr.exceptions import AegisError

__all__ = ["AegisConfig", "AegisError", "__schema_version__", "__version__"]
