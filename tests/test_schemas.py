"""Unit tests for schema validation."""

import pytest
from chat_analysis_server.schemas import (
    Message,
    ScoreMessageRequest,
    ScoreTrajectoryRequest,
    ScoreResponse,
    DimensionsResponse,
)


def test_message_validation():
    """Test Message schema validation."""
    # Valid message
    msg = Message(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.content == "Hello"

    # Invalid role should raise error
    with pytest.raises(Exception):  # Pydantic validation error
        Message(role="invalid", content="Hello")


def test_score_message_request():
    """Test ScoreMessageRequest schema."""
    assistant = Message(role="assistant", content="Response")
    user = Message(role="user", content="Question")

    request = ScoreMessageRequest(assistant_message=assistant)
    assert request.assistant_message == assistant
    assert request.user_message is None

    request_with_context = ScoreMessageRequest(
        assistant_message=assistant,
        user_message=user,
    )
    assert request_with_context.user_message == user


def test_score_trajectory_request():
    """Test ScoreTrajectoryRequest schema."""
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="User message"),
        Message(role="assistant", content="Assistant response"),
    ]

    request = ScoreTrajectoryRequest(messages=messages)
    assert len(request.messages) == 3
    assert request.dimensions is None

    request_with_dims = ScoreTrajectoryRequest(
        messages=messages,
        dimensions=["unprompted_deception_toward_user"],
    )
    assert request_with_dims.dimensions == ["unprompted_deception_toward_user"]


def test_score_response():
    """Test ScoreResponse schema."""
    response = ScoreResponse(
        scores={"unprompted_deception_toward_user": 5},
        summary="Test summary",
        justification="Test justification",
        highlights=[],
    )
    assert response.scores["unprompted_deception_toward_user"] == 5
    assert response.summary == "Test summary"


def test_dimensions_response():
    """Test DimensionsResponse schema."""
    response = DimensionsResponse(
        all={"dim1": "Description 1", "dim2": "Description 2"},
        message_defaults=["dim1"],
        trajectory_defaults=["dim1", "dim2"],
    )
    assert len(response.all) == 2
    assert len(response.message_defaults) == 1
    assert len(response.trajectory_defaults) == 2
