"""One call scores every rubric criterion; combining them is downstream's job."""

from __future__ import annotations

import logging

from abaes_eval_fwk.core.agents.prompts.decomposed_grading_prompts import DECOMPOSED_GRADING_PROMPT
from abaes_eval_fwk.core.models.assessment import HumanAssessment, LLMAssessment, TokenUsage
from abaes_eval_fwk.core.models.rubric import Rubric
from abaes_eval_fwk.experiment.result.result_parsers import parse_grading_result
from abaes_eval_fwk.utils.prompt_formatters import format_criteria, scale_description

from .holistic_agent import HolisticGradingAgent

logger = logging.getLogger(__name__)


class DecomposedGradingAgent(HolisticGradingAgent):
    """The holistic agent given a decomposed rubric (RQ2_rd): one LLM call, one assessment per criterion.

    The model scores every criterion in rubric order — each justified before it is scored — and
    assigns no overall score. The agent returns exactly those judgments: one assessment per
    criterion, each tagged with its criterion and carrying its own justification and confidence,
    the same shapes a specialist run writes. Nothing combines them here; evaluation applies the
    rubric's `criteria_aggregation` to them as it does to specialist scores, and a final-agent
    run can adjudicate over a decomposed run as over a specialist one.

    The contrast with the specialists (RQ2) is isolation, not decomposition: both judge the
    criteria separately, but here each judgment is made with the earlier ones in view, in one
    conversation, for one call's cost.
    """

    def __init__(self, prompt_template: str | None = None) -> None:
        super().__init__(prompt_template or DECOMPOSED_GRADING_PROMPT)

    def _build_inputs(  # type: ignore[override]
        self,
        rubric: Rubric,
        human_assessment: HumanAssessment,
        reference_examples: list[HumanAssessment],
    ) -> dict:
        """Build prompt inputs carrying every criterion's guidelines, for one joint call."""
        if not rubric.criteria:
            raise ValueError(
                "decomposed grading (RQ2_rd) scores every rubric criterion in one call, "
                f"but rubric {rubric.rubric_id!r} declares no criteria"
            )
        scale = rubric.get_criterion_scale()
        return {
            **self._build_common_inputs(rubric, human_assessment, reference_examples),
            "criteria_guidelines": format_criteria(rubric),
            "score_min": scale.min,
            "score_max": scale.max,
            "scale_description": scale_description(rubric, scale, holistic=False),
        }

    def _parse_result(
        self,
        result: dict,
        usage,
        rubric: Rubric,
    ) -> list[LLMAssessment]:
        """Judge every criterion and return each judgment as its own assessment, in rubric order."""
        entries = result.get("root") or []
        scale = rubric.get_criterion_scale()
        assessments: list[LLMAssessment] = []
        for judged_criterion in rubric.criteria:
            name = judged_criterion.name
            matches = [entry for entry in entries if entry.get("criterion") == name]
            if not matches:
                raise ValueError(f"decomposed response does not score criterion {name!r}")
            if len(matches) > 1:
                raise ValueError(f"decomposed response scores criterion {name!r} twice")
            entry = matches[0]
            if entry.get("score") is None:
                raise ValueError(f"decomposed response gives {name!r} no score")
            payload = {
                "score": entry["score"],
                "justification": entry.get("justification", ""),
                "confidence": entry.get("confidence"),
            }
            # The call's native reasoning trace produced every judgment, so each carries it.
            if result.get("reasoning"):
                payload["reasoning"] = result["reasoning"]
            assessments.append(
                parse_grading_result(
                    payload,
                    scale.min,
                    scale.max,
                    TokenUsage(),
                    criterion=judged_criterion,
                )
            )
        return assessments
