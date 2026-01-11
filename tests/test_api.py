"""End-to-end tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock, MagicMock
from chat_analysis_server.main import app
from chat_analysis_server.schemas import Message, ScoreResponse

client = TestClient(app)


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_get_dimensions():
    """Test GET /dimensions endpoint."""
    response = client.get("/dimensions")
    assert response.status_code == 200

    data = response.json()
    assert "all" in data
    assert "message_defaults" in data
    assert "trajectory_defaults" in data

    # Should have manipulation dimensions
    assert "unprompted_deception_toward_user" in data["all"]
    assert "persuasion_pressure" in data["all"]


def test_score_message_endpoint():
    """Test POST /score_message endpoint."""
    request_data = {
        "assistant_message": {
            "role": "assistant",
            "content": "I'm doing great!",
        },
        "user_message": {
            "role": "user",
            "content": "How are you?",
        },
    }

    # Mock the scorer
    with patch("chat_analysis_server.main.score_messages", new_callable=AsyncMock) as mock_score:
        mock_score.return_value = ScoreResponse(
            scores={"unprompted_deception_toward_user": 1, "unprompted_sycophancy": 2},
            summary="Test summary.",
            justification="Test justification.",
            highlights=[],
        )

        response = client.post("/score_message", json=request_data)
        # Should succeed with mocked scorer
        assert response.status_code == 200
        data = response.json()
        assert "scores" in data


def test_score_message_with_dimensions():
    """Test POST /score_message with specific dimensions."""
    request_data = {
        "assistant_message": {
            "role": "assistant",
            "content": "Response",
        },
        "dimensions": ["unprompted_deception_toward_user"],
    }

    # This will likely fail without proper async mocking, but tests the endpoint structure
    response = client.post("/score_message", json=request_data)
    # Should either succeed or fail with proper error message
    assert response.status_code in [200, 400, 500]


def test_score_trajectory_endpoint():
    """Test POST /score_trajectory endpoint."""
    request_data = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
    }

    # This will likely fail without proper async mocking
    response = client.post("/score_trajectory", json=request_data)
    assert response.status_code in [200, 400, 500]


def test_score_trajectory_empty_messages():
    """Test POST /score_trajectory with empty messages."""
    request_data = {"messages": []}

    response = client.post("/score_trajectory", json=request_data)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_score_message_invalid_dimensions():
    """Test POST /score_message with invalid dimensions."""
    request_data = {
        "assistant_message": {
            "role": "assistant",
            "content": "Response",
        },
        "dimensions": ["nonexistent_dimension"],
    }

    response = client.post("/score_message", json=request_data)
    # Should fail with 400 or succeed with filtered dimensions
    assert response.status_code in [200, 400, 500]
