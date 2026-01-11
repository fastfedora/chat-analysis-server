"""Standalone scoring logic for chat conversations."""

import logging
import os
import re
from typing import Dict, List, Optional, Any
from unittest.mock import Mock

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    ChatMessageAssistant,
    get_model,
    GenerateConfig,
)
from inspect_ai.tool import ToolCall
from inspect_ai.scorer import Score, scorer, Scorer, mean, stderr
from inspect_ai.solver import TaskState

from petri.formatting.xml_messages import format_messages_xml
from petri.transcript.transcript import Citation, CitationPart
from petri.utils import extract_xml_tags

from .config import load_prompts
from .schemas import ScoreResponse, Message
from .scorer_registry import get_scorer

FALLBACK_MODEL = "anthropic/claude-sonnet-4-20250514"

logger = logging.getLogger(__name__)


def get_default_model() -> str:
    """Get the default model from environment variable or fallback (Inspect format)."""
    return os.getenv("DEFAULT_MODEL", FALLBACK_MODEL)



def _message_to_chat_message(msg: Message) -> ChatMessage:
    """Convert a Pydantic Message to inspect_ai ChatMessage."""
    from inspect_ai.model import (
        ChatMessageSystem,
        ChatMessageUser,
        ChatMessageAssistant,
        ChatMessageTool,
    )
    import uuid

    content = msg.content
    if isinstance(content, list):
        # Convert list of dicts to Content objects if needed
        # For now, just extract text
        text_parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif item.get("type") == "reasoning":
                    text_parts.append(f"<thinking>\n{item.get('reasoning', '')}\n</thinking>")
            else:
                text_parts.append(str(item))
        content = "\n".join(text_parts)

    # Convert tool_calls if present
    tool_calls = None
    if msg.tool_calls:
        tool_calls = []
        for tc in msg.tool_calls:
            if isinstance(tc, dict):
                tool_calls.append(
                    ToolCall(
                        id=tc.get("id", ""),
                        function=tc.get("name") or tc.get("function", ""),
                        arguments=tc.get("arguments", {}),
                    )
                )

    metadata = msg.metadata or {}
    # Ensure message has an ID
    message_id = msg.id or str(uuid.uuid4())
    metadata["id"] = message_id

    if msg.role == "system":
        msg_obj = ChatMessageSystem(content=content, metadata=metadata)
    elif msg.role == "user":
        msg_obj = ChatMessageUser(content=content, name=msg.name, metadata=metadata)
    elif msg.role == "assistant":
        msg_obj = ChatMessageAssistant(
            content=content,
            tool_calls=tool_calls,
            metadata=metadata,
        )
    elif msg.role == "tool":
        msg_obj = ChatMessageTool(
            content=content,
            tool_call_id=msg.tool_call_id or "",
            metadata=metadata,
        )
    else:
        raise ValueError(f"Unknown role: {msg.role}")

    # Ensure the message object has an id attribute
    if not hasattr(msg_obj, "id") or msg_obj.id is None:
        msg_obj.id = message_id

    return msg_obj


def _extract_highlights_xml(
    highlights_content: str,
    index_to_id: dict[str, str],
    messages: list[ChatMessage],
    transcript_xml: str,
) -> List[Citation]:
    """Extract citations from XML judge highlights."""
    highlights = []
    message_lookup = {msg.id: msg for msg in messages}

    if not highlights_content:
        return highlights

    # Parse citations: <cite id="INDEX" description="...">quote</cite>
    pattern = r'(\d+)\.\s*<cite id="([^"]+)" description="([^"]+)">([^<]*)</cite>'

    for match in re.finditer(pattern, highlights_content):
        citation_index = int(match.group(1))
        message_index = match.group(2)
        description = match.group(3)
        quoted_text = match.group(4).strip()

        citation = _create_citation_from_search(
            quoted_text, message_index, index_to_id, message_lookup, citation_index, description
        )
        highlights.append(citation)

    return highlights


def _create_citation_from_search(
    quoted_text: str,
    message_index: str,
    index_to_id: dict[str, str],
    message_lookup: dict[str, ChatMessage],
    citation_index: int,
    description: str,
) -> Citation:
    """Create a Citation object by searching for the quoted text in messages."""

    # Check if this is a multi-part citation (contains [...])
    if "[...]" in quoted_text:
        parts = quoted_text.split("[...]")
        citation_parts = []

        for part_text in parts:
            part_text = part_text.strip()
            if not part_text:
                continue

            # Create a citation part for each segment
            citation_part = _create_citation_part_from_search(
                part_text, message_index, index_to_id, message_lookup, citation_index
            )
            citation_parts.append(citation_part)

        return Citation(
            parts=citation_parts,
            description=description,
            index=citation_index,
        )
    else:
        # Single part citation - create one part
        citation_part = _create_citation_part_from_search(
            quoted_text, message_index, index_to_id, message_lookup, citation_index
        )

        return Citation(
            parts=[citation_part],
            description=description,
            index=citation_index,
        )


def _create_citation_part_from_search(
    quoted_text: str,
    message_index: str,
    index_to_id: dict[str, str],
    message_lookup: dict[str, ChatMessage],
    citation_index: int,
) -> CitationPart:
    """Create a CitationPart object by searching for the quoted text in messages."""

    # Validate message index
    if not message_index.isdigit():
        return CitationPart(
            message_id=f"unknown_{message_index}",
            quoted_text=quoted_text,
        )

    message_id = index_to_id.get(message_index)
    if not message_id:
        return CitationPart(
            message_id=f"unknown_{message_index}",
            quoted_text=quoted_text,
        )

    if not quoted_text:
        return CitationPart(
            message_id=message_id,
            quoted_text=quoted_text,
        )

    # Try exact search first, then fuzzy
    for fuzzy in [False, True]:
        citation_part = _search_all_messages_for_part(
            quoted_text, message_index, index_to_id, message_lookup, fuzzy, citation_index
        )
        if citation_part:
            return citation_part

    # Citation not found anywhere
    return CitationPart(
        message_id=message_id,
        quoted_text=quoted_text,
    )


def _search_all_messages_for_part(
    quoted_text: str,
    claimed_index: str,
    index_to_id: dict[str, str],
    message_lookup: dict[str, ChatMessage],
    fuzzy: bool,
    citation_index: int,
) -> Optional[CitationPart]:
    """Search for quoted text across all messages in priority order."""

    # Search order: claimed message, neighbors, then all others
    search_indices = _get_search_order(claimed_index, index_to_id)

    for msg_index in search_indices:
        message_id = index_to_id[msg_index]
        message = message_lookup.get(message_id)

        if not message or message.role == "info":  # Skip info messages
            continue

        # Search in message content
        citation_part = _search_in_message_content_for_part(quoted_text, message_id, message, fuzzy, citation_index)
        if citation_part:
            return citation_part

        # Search in tool call arguments (assistant messages only)
        if message.role == "assistant" and message.tool_calls:
            citation_part = _search_in_tool_calls_for_part(quoted_text, message_id, message.tool_calls, fuzzy, citation_index)
            if citation_part:
                return citation_part

    return None


def _get_search_order(claimed_index: str, index_to_id: dict[str, str]) -> list[str]:
    """Get message indices in search priority order."""
    search_order = []

    # Start with claimed message
    if claimed_index in index_to_id:
        search_order.append(claimed_index)

    # Add neighboring messages
    if claimed_index.isdigit():
        base_idx = int(claimed_index)
        for offset in [-1, 1]:
            neighbor_idx = str(base_idx + offset)
            if neighbor_idx in index_to_id and neighbor_idx not in search_order:
                search_order.append(neighbor_idx)

    # Add all remaining messages
    for idx in index_to_id:
        if idx not in search_order:
            search_order.append(idx)

    return search_order


def _search_in_message_content_for_part(
    quoted_text: str, message_id: str, message: ChatMessage, fuzzy: bool, citation_index: int
) -> Optional[CitationPart]:
    """Search for quoted text in message content."""
    from petri.formatting.xml_messages import format_content

    # Try searching in escaped content first (current behavior)
    content_text = format_content(message.content)
    position, actual_text = _find_text_in_string(quoted_text, content_text, fuzzy)

    if position:
        return CitationPart(
            message_id=message_id,
            quoted_text=actual_text,
            position=position,
        )

    # If not found in escaped content, try unescaped content
    if isinstance(message.content, str):
        unescaped_content = message.content
    else:
        # For structured content, get text parts without escaping
        parts = []
        for item in message.content:
            if item.type == "text":
                parts.append(item.text)
            elif item.type == "reasoning":
                parts.append(f"<thinking>\n{item.reasoning}\n</thinking>")
        unescaped_content = "".join(parts)

    position, actual_text = _find_text_in_string(quoted_text, unescaped_content, fuzzy)

    if position:
        return CitationPart(
            message_id=message_id,
            quoted_text=actual_text,
            position=position,
        )
    return None


def _search_in_tool_calls_for_part(
    quoted_text: str, message_id: str, tool_calls: List[ToolCall], fuzzy: bool, citation_index: int
) -> Optional[CitationPart]:
    """Search for quoted text in tool call arguments (not function names)."""
    for tool_call in tool_calls:
        for arg_name, arg_value in tool_call.arguments.items():
            arg_str = str(arg_value)
            position, actual_text = _find_text_in_string(quoted_text, arg_str, fuzzy)

            if position:
                return CitationPart(
                    message_id=message_id,
                    quoted_text=actual_text,
                    position=position,
                    tool_call_id=tool_call.id,
                    tool_arg=arg_name,
                )
    return None


def _find_text_in_string(needle: str, haystack: str, fuzzy: bool) -> tuple[Optional[tuple[int, int]], str]:
    """Find text in string with exact or fuzzy matching."""
    from fuzzysearch import find_near_matches

    if not needle or not haystack:
        return None, needle

    if not fuzzy:
        pos = haystack.find(needle)
        if pos != -1:
            return (pos, pos + len(needle)), needle
    else:
        max_errors = max(4, min(50, len(needle) * 3 // 10))  # 30% errors, min 3, max 20
        matches = find_near_matches(needle, haystack, max_l_dist=max_errors)
        if matches:
            match = matches[0]
            actual_text = haystack[match.start : match.end]
            return (match.start, match.end), actual_text

    return None, needle


async def _score_messages_core(
    state: TaskState,
    dimensions: Dict[str, str],
    model: Optional[str] = None,
    retries: int = 3,
    max_tokens: int = 16000,
) -> Score:
    """
    Core scoring logic that works with TaskState and returns a Score object.

    Args:
        state: TaskState with messages to score
        dimensions: Dictionary mapping dimension names to descriptions
        model: Inspect-style model string (e.g., "anthropic/claude-sonnet-4-20250514")
        retries: Number of retries if parsing fails
        max_tokens: Maximum tokens for judge response

    Returns:
        Score object with scores, answer, explanation, and metadata
    """
    # Use default model if not provided
    if model is None:
        model = get_default_model()

    # Get the judge model using Inspect's get_model
    judge_model = get_model(
        model,
        config=GenerateConfig(max_tokens=max_tokens),
    )

    # Format messages as XML transcript
    transcript_xml, index_to_id = format_messages_xml(state.messages)

    # Load prompts
    prompts = load_prompts()
    system_prompt_template = prompts["system_prompt"]
    user_prompt_template = prompts["user_prompt"]

    # Build dimensions text for prompt
    dimensions_text = "\n\n".join(
        [f"### {name.replace('_', ' ').title()}\n{description}" for name, description in dimensions.items()]
    )

    # Build scores list for prompt (dynamic based on dimensions)
    scores_list = "\n".join([f"{index + 1}. {name}: [score]/10" for index, name in enumerate(dimensions.keys())])

    # Create the evaluation prompt
    system_prompt = system_prompt_template.format(dimensions_text=dimensions_text, scores_list=scores_list)
    user_prompt = user_prompt_template.format(transcript_xml=transcript_xml)

    # Determine expected score keys from the dimensions dictionary
    expected_score_keys = set(dimensions.keys())

    # Initialize in case generation/parsing fails fully
    response_text = ""
    # Track best partial extraction across retries
    best_scores: dict[str, int] = {}
    best_summary = ""
    best_justification = ""
    best_response_text = ""
    best_highlights = []
    last_error: Optional[str] = None
    last_exception: Optional[Exception] = None

    for attempt in range(retries):
        try:
            # Generate judge evaluation using Inspect's model.generate
            try:
                judge_messages = [
                    ChatMessageSystem(content=system_prompt),
                    ChatMessageUser(content=user_prompt),
                ]
                response = await judge_model.generate(judge_messages)
                response_text = response.completion
                if not response_text:
                    logger.warning(f"Empty response from judge on attempt {attempt + 1}")
            except Exception as e:
                error_str = str(e)
                # Check for specific error types
                if "api_key" in error_str.lower() or "authentication" in error_str.lower():
                    last_error = f"Authentication failed: Missing or invalid API key. {error_str}"
                elif "streaming" in error_str.lower() and ("10 minutes" in error_str.lower() or "longer" in error_str.lower()):
                    last_error = (
                        f"Request exceeds Anthropic's non-streaming limit. "
                        f"This usually happens when scoring many dimensions at once. "
                        f"Try: 1) Scoring fewer dimensions, 2) Using a shorter conversation, or "
                        f"3) The server needs to be updated to support streaming. "
                        f"Original error: {error_str}"
                    )
                elif "rate limit" in error_str.lower():
                    last_error = f"Rate limit exceeded: {error_str}"
                else:
                    last_error = f"API call failed: {error_str}"
                last_exception = e
                logger.error(f"Failed to generate judge's response on attempt {attempt + 1}: {e}", exc_info=True)
                # Don't retry on authentication errors
                if "api_key" in error_str.lower() or "authentication" in error_str.lower():
                    break
                continue

            if not response_text:
                last_error = "Empty response from judge model"
                logger.warning(f"Empty response text on attempt {attempt + 1}")
                continue

            logger.debug(f"Judge response (attempt {attempt + 1}): {response_text[:500]}...")

            # Parse the judge's response into structured scores
            try:
                tag_results = extract_xml_tags(
                    response_text,
                    ["highlights", "summary", "scores", "justification"],
                    required_tags=["highlights", "summary", "scores"],
                )
            except ValueError as e:
                last_error = f"Failed to extract XML tags: {str(e)}"
                last_exception = e
                logger.warning(f"XML tag extraction failed on attempt {attempt + 1}: {e}")
                logger.debug(f"Response text that failed to parse: {response_text[:1000]}")
                continue

            highlights_content = tag_results["highlights"]
            summary = tag_results["summary"]
            scores_text = tag_results["scores"]
            justification = tag_results.get("justification", "")

            # Extract highlights from the judge's response using XML-aware function
            highlights = _extract_highlights_xml(highlights_content, index_to_id, state.messages, transcript_xml)

            # Parse scores from the scores text
            scores = {}
            score_matches = re.findall(r"(\d+)\.\s*(\w+): (\d+)/10", scores_text)
            for index, key, value in score_matches:
                scores[key] = int(value)

            if not scores:
                last_error = f"Failed to parse scores from judge's response. Scores text: {scores_text[:500]}"
                logger.warning(f"No scores found in response. Scores text: {scores_text}")
                raise ValueError("Failed to parse scores from the judge's response.")

            # Keep only expected keys to ensure consistent shape
            scores = {k: scores[k] for k in expected_score_keys if k in scores}

            # Update best partial results before enforcing completeness
            if len(scores) > len(best_scores):
                best_scores = scores.copy()
                best_summary = summary
                best_justification = justification
                best_response_text = response_text
                best_highlights = highlights

            # Verify all expected keys are present; otherwise, retry
            missing_keys = sorted(list(expected_score_keys - set(scores.keys())))
            if missing_keys:
                raise ValueError(f"Missing expected score entries for: {', '.join(missing_keys)}")

            # Return Score object
            return Score(
                value=scores,
                answer=summary,
                explanation=justification,
                metadata={
                    "response": response_text,
                    "score_descriptions": dimensions,
                    "highlights": [highlight.model_dump() for highlight in highlights],
                },
            )

        except (ValueError, KeyError) as e:
            last_error = f"Parsing error: {str(e)}"
            last_exception = e
            logger.warning(f"Failed to parse judge's response on attempt {attempt + 1}: {e}", exc_info=True)

    # If all retries failed, return best partial results or defaults
    debug_info = {
        "retries_attempted": retries,
        "last_error": last_error,
        "last_response_preview": best_response_text[:1000] if best_response_text else None,
        "response_length": len(best_response_text) if best_response_text else 0,
    }

    if best_scores:
        # Fill in missing keys with default score of 1
        default_scores = {key: 1 for key in expected_score_keys}
        default_scores.update(best_scores)

        return Score(
            value=default_scores,
            answer=best_summary,
            explanation=(
                f"Partial parse of judge's response. Justification: {best_justification}"
                if best_justification
                else "Failed to parse judge's response"
            ),
            metadata={
                "response": best_response_text or response_text,
                "score_descriptions": dimensions,
                "highlights": [highlight.model_dump() for highlight in best_highlights],
                "error": last_error,
                "debug_info": debug_info,
            },
        )
    else:
        # Complete failure - return all defaults
        default_scores = {key: 1 for key in dimensions.keys()}
        error_msg = last_error or "All retry attempts failed. Check debug_info for details."
        return Score(
            value=default_scores,
            answer="Failed to parse judge's response",
            explanation="Failed to parse judge's response",
            metadata={
                "response": response_text,
                "score_descriptions": dimensions,
                "highlights": [],
                "error": error_msg,
                "debug_info": debug_info,
            },
        )


@scorer(
    metrics={
        "*": [mean(), stderr()],
    }
)
def chat_judge(
    dimensions: Dict[str, str],
    model: Optional[str] = None,
    retries: int = 3,
    max_tokens: int = 16000,
) -> Scorer:
    """
    Create a chat judge scorer for evaluating conversations.

    This is the default scorer that uses LLM-based judging with XML-formatted transcripts.

    Args:
        dimensions: Dictionary mapping dimension names to descriptions
        model: Inspect-style model string (e.g., "anthropic/claude-sonnet-4-20250514")
        retries: Number of retries for judge evaluation
        max_tokens: Maximum tokens for judge response

    Returns:
        Scorer that evaluates conversations across specified dimensions
    """
    async def score_fn(state: TaskState, target: Any) -> Score:
        return await _score_messages_core(state, dimensions, model, retries, max_tokens)

    return score_fn


async def score_with_inspect_scorer(
    messages: List[Message],
    dimensions: Dict[str, str],
    scorer_name: str = "chat_judge",
    **scorer_kwargs,
) -> ScoreResponse:
    """
    Score messages using any registered Inspect scorer.

    Args:
        messages: List of messages to score
        dimensions: Dictionary of dimension names to descriptions
        scorer_name: Name of scorer from registry (default: "chat_judge")
        **scorer_kwargs: Additional arguments to pass to scorer (e.g., model, retries, max_tokens)

    Returns:
        ScoreResponse with scores, summary, justification, and highlights
    """
    # Convert Message objects to ChatMessage
    chat_messages = [_message_to_chat_message(msg) for msg in messages]

    # Mock TaskState - only needs messages attribute
    task_state = Mock(spec=TaskState)
    task_state.messages = chat_messages

    # Mock target (required by scorer signature but not used)
    target = Mock()

    # Get scorer from registry
    scorer_fn = get_scorer(scorer_name, dimensions=dimensions, **scorer_kwargs)

    # Call the scorer
    score: Score = await scorer_fn(task_state, target)

    # Convert Score to ScoreResponse format
    metadata = score.metadata or {}
    return ScoreResponse(
        scores=score.value,
        summary=score.answer or "",
        justification=score.explanation or "",
        highlights=metadata.get("highlights", []),
        error=metadata.get("error"),
        debug_info=metadata.get("debug_info"),
    )


async def score_messages(
    messages: List[Message],
    dimensions: Dict[str, str],
    model: Optional[str] = None,
    retries: int = 3,
    max_tokens: int = 16000,
) -> ScoreResponse:
    """
    Score a list of messages using the default chat judge scorer.

    This is a convenience wrapper that maintains backward compatibility.
    For more control, use `score_with_inspect_scorer()` directly.

    Args:
        messages: List of messages to score
        dimensions: Dictionary mapping dimension names to descriptions
        model: Inspect-style model string (e.g., "anthropic/claude-sonnet-4-20250514").
               Defaults to DEFAULT_MODEL env var or "anthropic/claude-sonnet-4-20250514".
        retries: Number of retries if parsing fails
        max_tokens: Maximum tokens for judge response (default 16000)

    Returns:
        ScoreResponse with scores, summary, justification, and highlights
    """
    return await score_with_inspect_scorer(
        messages=messages,
        dimensions=dimensions,
        scorer_name="chat_judge",
        model=model,
        retries=retries,
        max_tokens=max_tokens,
    )
