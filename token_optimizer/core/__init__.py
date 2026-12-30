from .client import GeminiClient, GeminiClientError, GenerateResult, get_client
from .config import Settings, get_settings
from .hashing import (
    hamming_distance,
    is_near_duplicate,
    normalize_for_hashing,
    sha256_fingerprint,
    simhash,
)

__all__ = [
    "sha256_fingerprint",
    "normalize_for_hashing",
    "simhash",
    "hamming_distance",
    "is_near_duplicate",
    "Settings",
    "get_settings",
    "GeminiClient",
    "GeminiClientError",
    "GenerateResult",
    "get_client",
]