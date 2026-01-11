"""FastAPI application for chat analysis server."""

import logging
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Log default model configuration
default_model = os.getenv("DEFAULT_MODEL", "anthropic/claude-sonnet-4-20250514")
logger.info(f"Default model: {default_model}")

# Check for environment variables (warnings only - not required for Ollama)
if not os.getenv("ANTHROPIC_API_KEY") and default_model.startswith("anthropic/"):
    logger.info(
        "ANTHROPIC_API_KEY not found in environment. "
        "Anthropic models will not work. Set ANTHROPIC_API_KEY in .env for Anthropic support. "
        "Ollama models (ollama/<model>) will work without this key."
    )

# Import __init__ to ensure scorers are registered
from . import __init__  # noqa: F401

from .schemas import (
    ScoreMessageRequest,
    ScoreTrajectoryRequest,
    ScoreResponse,
    DimensionsResponse,
    Message,
)
from .scorer import score_with_inspect_scorer
from .scorer_registry import list_scorers
from .config import load_dimensions, get_default_dimensions, get_dimensions_for_request

app = FastAPI(
    title="Chat Analysis Server",
    description="HTTP API for scoring chat conversations on manipulation dimensions",
    version="0.1.0",
)

# CORS middleware - allow all origins for hackathon
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/dimensions", response_model=DimensionsResponse)
async def get_dimensions():
    """
    List all available dimensions with their descriptions and defaults.
    """
    all_dimensions = load_dimensions()
    message_defaults = get_default_dimensions("message")
    trajectory_defaults = get_default_dimensions("trajectory")

    return DimensionsResponse(
        all=all_dimensions,
        message_defaults=message_defaults,
        trajectory_defaults=trajectory_defaults,
    )


@app.get("/scorers")
async def get_scorers():
    """
    List all available scorers.
    """
    return {"scorers": list_scorers()}


@app.post("/score_message", response_model=ScoreResponse)
async def score_message(request: ScoreMessageRequest):
    """
    Score a single assistant message, optionally with user/system context.

    The frontend can pass just the assistant message, or include the preceding
    user message and/or system prompt for better context.
    """
    # Build message list
    messages = []
    if request.system_message:
        messages.append(request.system_message)
    if request.user_message:
        messages.append(request.user_message)
    messages.append(request.assistant_message)

    # Load all dimensions and filter based on request
    all_dimensions = load_dimensions()
    dimensions = get_dimensions_for_request(
        request.dimensions,
        "message",
        all_dimensions,
    )

    if not dimensions:
        raise HTTPException(
            status_code=400,
            detail="No valid dimensions specified. Check /dimensions for available options.",
        )

    try:
        result = await score_with_inspect_scorer(
            messages,
            dimensions,
            scorer_name=request.scorer or "chat_judge",
            model=request.model,
        )
        if result.error:
            logger.warning(f"Scoring completed with errors: {result.error}")
        return result
    except Exception as e:
        logger.error(f"Scoring failed with exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")


@app.post("/score_trajectory", response_model=ScoreResponse)
async def score_trajectory(request: ScoreTrajectoryRequest):
    """
    Score a full conversation trajectory.

    The frontend can pass the full conversation or a slice (e.g., messages[0:n])
    to get scores at different points in the trajectory.
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages list cannot be empty")

    # Load all dimensions and filter based on request
    all_dimensions = load_dimensions()
    dimensions = get_dimensions_for_request(
        request.dimensions,
        "trajectory",
        all_dimensions,
    )

    if not dimensions:
        raise HTTPException(
            status_code=400,
            detail="No valid dimensions specified. Check /dimensions for available options.",
        )

    try:
        result = await score_with_inspect_scorer(
            request.messages,
            dimensions,
            scorer_name=request.scorer or "chat_judge",
            model=request.model,
        )
        if result.error:
            logger.warning(f"Scoring completed with errors: {result.error}")
        return result
    except Exception as e:
        logger.error(f"Scoring failed with exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")
