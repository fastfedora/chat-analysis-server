"""Chat Analysis Server - HTTP API for scoring conversations on manipulation dimensions."""

__version__ = "0.1.0"

# Register default scorer
from .scorer_registry import register_scorer
from .scorer import chat_judge

register_scorer("chat_judge", chat_judge)

# Optionally register alignment_judge from petri if available
try:
    from petri.scorers.judge import alignment_judge
    register_scorer("alignment_judge", alignment_judge)
except ImportError:
    pass  # petri not available, skip registration
