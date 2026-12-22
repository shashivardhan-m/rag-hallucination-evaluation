"""Shared JSON loading, float sanitization, and summary provenance helpers."""

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional


def sanitize_floats(obj: Any) -> Any:
    """Recursively replace inf, -inf, and nan with JSON-compliant finite numbers."""
    if isinstance(obj, float):
        if math.isinf(obj):
            return 999999.0 if obj > 0 else -999999.0
        if math.isnan(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_floats(v) for v in obj]
    return obj


def load_json_if_exists(path: Any, sanitize: bool = True) -> Optional[Dict[str, Any]]:
    """Read a JSON object from disk if it exists, returning None on missing or invalid files."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sanitize_floats(data) if sanitize else data
    except Exception:
        return None


def is_completed_real_summary(summary: Optional[Dict[str, Any]]) -> bool:
    """Return True when an experiment summary represents a completed non-simulated LLM run."""
    return bool(
        summary
        and summary.get("status") == "completed"
        and not (summary.get("fallback_status") or {}).get("llm_is_simulation", False)
    )
