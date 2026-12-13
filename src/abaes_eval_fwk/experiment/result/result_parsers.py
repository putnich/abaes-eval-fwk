"""Validates and converts extracted LLM JSON responses into LLMAssessment domain objects."""

import logging

from abaes_eval_fwk.core.models.assessment import (
    LLMAssessment,
    PredictedScore,
    Statistics,
    TokenUsage,
)
from abaes_eval_fwk.core.models.rubric import HOLISTIC_CRITERION, Criterion

logger = logging.getLogger(__name__)


def parse_grading_result(
    result: dict,
    score_min: float,
    score_max: float,
    usage: TokenUsage,
    nominal: bool = False,
    criterion: Criterion = HOLISTIC_CRITERION,
) -> LLMAssessment:
    """Validate numeric score boundaries and parse LLM dictionary into a LLMAssessment object. A `nominal` score is a class code, so a fractional one is rejected rather than rounded."""
    score = float(result["score"])
    if not (score_min <= score <= score_max):
        raise ValueError(f"score {score} out of range [{score_min}, {score_max}]")
    if nominal and not score.is_integer():
        raise ValueError(f"score {score} is not a label code; nominal scores must be whole numbers")
    logger.debug("  parsed score=%.1f", score)
    return LLMAssessment(
        score=PredictedScore(raw_score=score),
        justification=result.get("justification", ""),
        confidence=result.get("confidence"),
        reasoning=result.get("reasoning"),
        branch=result.get("branch", ""),
        pool_average_score=result.get("pool_average_score", ""),
        statistics=Statistics(token_usage=usage),
        criterion=criterion,
    )
