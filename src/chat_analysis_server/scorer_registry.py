"""Registry system for Inspect scorers."""

from typing import Dict, Callable, Any
from inspect_ai.scorer import Scorer

# Registry mapping scorer names to factory functions
SCORER_REGISTRY: Dict[str, Callable[..., Scorer]] = {}


def register_scorer(name: str, scorer_factory: Callable[..., Scorer]) -> None:
    """
    Register a new scorer in the registry.

    Args:
        name: Unique name for the scorer
        scorer_factory: Factory function that returns a Scorer when called with kwargs
    """
    SCORER_REGISTRY[name] = scorer_factory


def get_scorer(name: str, **kwargs) -> Scorer:
    """
    Get a scorer from the registry by name.

    Args:
        name: Name of the scorer to retrieve
        **kwargs: Arguments to pass to the scorer factory function

    Returns:
        Scorer instance

    Raises:
        ValueError: If scorer name is not found in registry
    """
    if name not in SCORER_REGISTRY:
        available = ", ".join(sorted(SCORER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown scorer: '{name}'. Available scorers: {available if available else '(none registered)'}"
        )
    return SCORER_REGISTRY[name](**kwargs)


def list_scorers() -> list[str]:
    """
    List all available scorer names.

    Returns:
        List of scorer names in the registry
    """
    return sorted(list(SCORER_REGISTRY.keys()))
