"""Config loading and validation."""
import json
from typing import Any, Dict

REQUIRED_KEYS = ["width", "height", "fps", "duration_seconds"]


class ConfigError(ValueError):
    pass


def load_config(path: str) -> Dict[str, Any]:
    """Load and validate JSON config file."""
    with open(path, "r") as f:
        cfg = json.load(f)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"Missing required config keys: {missing}")
    return cfg
