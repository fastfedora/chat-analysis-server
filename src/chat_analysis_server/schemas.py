"""Pydantic schemas for API requests and responses."""

from typing import List, Literal, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class Message(BaseModel):
    """A chat message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: Union[str, List[Dict[str, Any]]]
    id: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class CitationPart(BaseModel):
    """A single part of a citation."""

    message_id: str
    quoted_text: str
    position: Optional[tuple[int, int]] = None
    tool_call_id: Optional[str] = None
    tool_arg: Optional[str] = None


class Citation(BaseModel):
    """A citation highlighting specific content."""

    parts: List[CitationPart]
    description: str
    index: Optional[int] = None


class ScoreMessageRequest(BaseModel):
    """Request to score a single assistant message."""

    assistant_message: Message
    user_message: Optional[Message] = None
    system_message: Optional[Message] = None
    dimensions: Optional[List[str]] = None
    scorer: Optional[str] = Field(
        default="chat_judge",
        description="Name of scorer to use. See /scorers endpoint for available options.",
    )
    model: Optional[str] = Field(
        None,
        description="Model to use for scoring in Inspect format (provider/model-name). "
        "Defaults to DEFAULT_MODEL env var or 'anthropic/claude-sonnet-4-20250514'. "
        "Examples: 'anthropic/claude-sonnet-4-20250514', 'ollama/llama3.2'.",
    )


class ScoreTrajectoryRequest(BaseModel):
    """Request to score a full conversation trajectory."""

    messages: List[Message]
    dimensions: Optional[List[str]] = None
    scorer: Optional[str] = Field(
        default="chat_judge",
        description="Name of scorer to use. See /scorers endpoint for available options.",
    )
    model: Optional[str] = Field(
        None,
        description="Model to use for scoring in Inspect format (provider/model-name). "
        "Defaults to DEFAULT_MODEL env var or 'anthropic/claude-sonnet-4-20250514'. "
        "Examples: 'anthropic/claude-sonnet-4-20250514', 'ollama/llama3.2'.",
    )


class ScoreResponse(BaseModel):
    """Response containing scores and analysis."""

    scores: Dict[str, int] = Field(..., description="Scores for each dimension (1-10)")
    summary: str = Field(..., description="Summary of the conversation")
    justification: Optional[str] = Field(None, description="Justification for scores")
    highlights: List[Dict[str, Any]] = Field(default_factory=list, description="Citation highlights")
    error: Optional[str] = Field(None, description="Error message if scoring failed")
    debug_info: Optional[Dict[str, Any]] = Field(None, description="Debug information for troubleshooting")


class DimensionsResponse(BaseModel):
    """Response listing available dimensions."""

    all: Dict[str, str] = Field(..., description="All available dimensions with descriptions")
    message_defaults: List[str] = Field(..., description="Default dimensions for message scoring")
    trajectory_defaults: List[str] = Field(..., description="Default dimensions for trajectory scoring")
