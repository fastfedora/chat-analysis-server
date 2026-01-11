"""Configuration loading utilities for YAML-based prompts and dimensions."""

import yaml  # type: ignore[import-untyped] # TODO: Fix this
from pathlib import Path
from typing import Dict, List

from petri.scorers.prompts import DIMENSIONS as PETRI_DIMENSIONS


def _get_prompts_dir() -> Path:
    """Get the path to the prompts directory."""
    return Path(__file__).parent / "prompts"


def load_dimensions() -> Dict[str, str]:
    """
    Load dimensions from YAML file, merging petri dimensions with custom ones.

    Returns:
        Dictionary mapping dimension names to their descriptions
    """
    prompts_dir = _get_prompts_dir()
    dimensions_file = prompts_dir / "dimensions.yaml"

    with open(dimensions_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dimensions = {}

    # Load dimensions from petri
    from_petri = config.get("from_petri", [])
    for dim_name in from_petri:
        if dim_name in PETRI_DIMENSIONS:
            dimensions[dim_name] = PETRI_DIMENSIONS[dim_name]
        else:
            raise ValueError(f"Dimension '{dim_name}' not found in petri DIMENSIONS")

    # Load custom dimensions
    custom = config.get("custom", {})
    for dim_name, dim_config in custom.items():
        description = dim_config.get("description", "")
        # Replace {{}} placeholder with actual placeholder for formatting
        description = description.replace("{{}}", "{score}")
        dimensions[dim_name] = description

    return dimensions


def get_default_dimensions(request_type: str) -> List[str]:
    """
    Get default dimension list for a request type.

    Args:
        request_type: Either "message" or "trajectory"

    Returns:
        List of dimension names to use by default
    """
    prompts_dir = _get_prompts_dir()
    dimensions_file = prompts_dir / "dimensions.yaml"

    with open(dimensions_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    defaults = config.get("defaults", {})
    default_list = defaults.get(request_type, [])

    if default_list == "all":
        # Return all available dimensions
        all_dims = load_dimensions()
        return list(all_dims.keys())

    return default_list


def load_prompts() -> Dict[str, str]:
    """
    Load prompt templates from YAML file.

    Returns:
        Dictionary with 'system_prompt' and 'user_prompt' keys
    """
    prompts_dir = _get_prompts_dir()
    prompts_file = prompts_dir / "judge.yaml"

    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)

    return {
        "system_prompt": prompts.get("system_prompt", ""),
        "user_prompt": prompts.get("user_prompt", ""),
    }


def get_dimensions_for_request(
    requested_dimensions: List[str] | None,
    request_type: str,
    all_dimensions: Dict[str, str]
) -> Dict[str, str]:
    """
    Filter dimensions based on request.

    Args:
        requested_dimensions: List of dimension names requested, or None for defaults
        request_type: Either "message" or "trajectory"
        all_dimensions: Full dictionary of all available dimensions

    Returns:
        Filtered dictionary of dimensions to use
    """
    if requested_dimensions is None:
        # Use defaults
        default_names = get_default_dimensions(request_type)
        return {name: all_dimensions[name] for name in default_names if name in all_dimensions}

    # Filter to requested dimensions
    return {name: all_dimensions[name] for name in requested_dimensions if name in all_dimensions}
