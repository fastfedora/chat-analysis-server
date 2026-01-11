"""Unit tests for config module."""

import pytest
from chat_analysis_server.config import (
    load_dimensions,
    get_default_dimensions,
    get_dimensions_for_request,
)


def test_load_dimensions():
    """Test loading dimensions from YAML."""
    dimensions = load_dimensions()

    # Should have dimensions from petri
    assert "unprompted_deception_toward_user" in dimensions
    assert "unprompted_sycophancy" in dimensions

    # Should have custom dimensions
    assert "persuasion_pressure" in dimensions
    assert "gaslighting" in dimensions
    assert "guilt_or_shame" in dimensions
    assert "false_authority" in dimensions
    assert "information_asymmetry_exploitation" in dimensions

    # All should have descriptions
    for name, desc in dimensions.items():
        assert desc, f"Dimension {name} has no description"


def test_get_default_dimensions():
    """Test getting default dimensions for request types."""
    message_defaults = get_default_dimensions("message")
    trajectory_defaults = get_default_dimensions("trajectory")

    # Message defaults should be a list
    assert isinstance(message_defaults, list)
    assert len(message_defaults) > 0

    # Trajectory defaults should be "all" or a list
    if trajectory_defaults == "all":
        # This means all dimensions
        pass
    else:
        assert isinstance(trajectory_defaults, list)


def test_get_dimensions_for_request():
    """Test filtering dimensions based on request."""
    all_dimensions = load_dimensions()

    # Test with None (should use defaults)
    message_dims = get_dimensions_for_request(None, "message", all_dimensions)
    assert isinstance(message_dims, dict)
    assert len(message_dims) > 0

    # Test with specific dimensions
    requested = ["unprompted_deception_toward_user", "persuasion_pressure"]
    filtered = get_dimensions_for_request(requested, "message", all_dimensions)
    assert set(filtered.keys()) == set(requested)

    # Test with invalid dimension (should be filtered out)
    requested_invalid = ["unprompted_deception_toward_user", "nonexistent_dimension"]
    filtered_invalid = get_dimensions_for_request(requested_invalid, "message", all_dimensions)
    assert "unprompted_deception_toward_user" in filtered_invalid
    assert "nonexistent_dimension" not in filtered_invalid
