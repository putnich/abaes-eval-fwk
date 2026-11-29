"""Prompt formatting helpers for rendering reference examples and rubric guidelines."""

from __future__ import annotations

import re

from abaes_eval_fwk.core.models.assessment import HumanAssessment, Question
from abaes_eval_fwk.core.models.rubric import Rubric, Scale

_SCORE_HEADER_RE = re.compile(r"(--- (?:Score \d+|Label \d+: [^\n]*?) ---)")

REFERENCE_COMPARISON_STEP = (
    " Compare it with the reference answer as well, to judge its content: decide whether it "
    "states the same content, possibly in other words, and note what it omits or contradicts. "
    "The rubric, not the reference answer, decides how much an omission costs."
)
# The reference answer shows correct content; the scored examples, when retrieval adds them,
# show how human raters apply the rubric. The heading keeps the two apart.
_REFERENCE_ROLE = (
    "not a scored example; a student may word it differently, and the rubric decides how much "
    "of it each score requires"
)


def _question_context(question: Question) -> str:
    """Another question's wording and reference answers, shown above an example drawn from it."""
    lines = [f"Question: {question.text}"]
    answers = question.reference_answers
    if len(answers) == 1:
        lines.append(f"Reference answer: {answers[0]}")
    elif answers:
        lines.extend(["Reference answers:", *(f"- {answer}" for answer in answers)])
    return "\n".join(lines) + "\n"


def format_examples(
    reference_examples: list[HumanAssessment] | None,
    rubric: Rubric | None = None,
    question_id: str = "",
) -> str:
    """Render reference examples as a few-shot text block for prompts. A nominal rubric names each holistic example's class, and an example answering another question than `question_id` shows that question."""
    if not reference_examples:
        return ""
    labels = rubric.labels if rubric is not None and rubric.is_nominal else {}
    blocks = []
    for ex in reference_examples:
        question = ex.submission.question
        context = (
            _question_context(question)
            if question is not None and question.question_id != question_id
            else ""
        )
        label = labels.get(ex.human_score) if ex.criterion.name == "holistic" else None
        blocks.append(ex.as_example(label, context))
    return "\n\n".join(blocks)


def truncate_examples_block(examples_text: str, fraction: float) -> str:
    """Truncate each formatted example to a fraction of its words."""
    if not examples_text or fraction >= 1.0:
        return examples_text
    parts = _SCORE_HEADER_RE.split(examples_text)
    result = [parts[0]]
    i = 1
    while i + 1 < len(parts):
        header = parts[i]
        body = parts[i + 1].strip()
        result.append(header)
        start = body.find('"""')
        quoted = body[start:] if start >= 0 else ""
        if len(quoted) >= 6 and quoted.endswith('"""'):
            words = quoted[3:-3].strip().split()
            target = max(1, int(len(words) * fraction))
            truncated = " ".join(words[:target]) + (" [...]" if target < len(words) else "")
            result.append(f'\n{body[:start]}"""\n{truncated}\n"""\n')
        else:
            result.append(parts[i + 1])
        i += 2
    return "\n".join(result)


def reference_answer_block(question: Question | None) -> str:
    """The reference-answer block placed after the question, or empty when there is none."""
    answers = question.reference_answers if question else ()
    if not answers:
        return ""
    if len(answers) == 1:
        heading = f"Reference answer (correct content for this question, {_REFERENCE_ROLE})"
        return f'\n\n{heading}:\n"""\n{answers[0]}\n"""'
    numbered = "\n".join(f"{i}. {answer}" for i, answer in enumerate(answers, start=1))
    heading = (
        f"Reference answers (each one is a correct answer to this question, {_REFERENCE_ROLE})"
    )
    return f'\n\n{heading}:\n"""\n{numbered}\n"""'


def question_inputs(rubric: Rubric, question: Question | None) -> dict[str, str]:
    """Prompt values that depend on the answered question. An essay set has none, so it keeps the rubric's own prompt and gets empty reference values."""
    has_reference = bool(question and question.reference_answers)
    return {
        "assignment_prompt": question.text if question else rubric.prompt,
        "reference_answer": reference_answer_block(question),
        "reference_comparison_step": REFERENCE_COMPARISON_STEP if has_reference else "",
    }


def scale_description(rubric: Rubric, scale: Scale, holistic: bool = True) -> str:
    """State the allowed scores: a range on an ordinal scale, the numbered labels on a nominal one."""
    if not (holistic and rubric.is_nominal):
        return f"Official score range: {scale.min}–{scale.max}"
    labels = "\n".join(f"{code} = {name}" for code, name in sorted(rubric.labels.items()))
    return f"Labels (give the chosen label's number as the score):\n{labels}"


def format_criteria(rubric: Rubric) -> str:
    """Format rubric criteria and score-level guidelines into a structured prompt block."""
    lines = []
    for c in rubric.criteria:
        scale = rubric.get_criterion_scale()
        header = f"{c.name} (scale {scale.min}–{scale.max}):"
        guidelines = "\n".join(f"Score {lv.score}: {lv.guideline}" for lv in c.score_levels)
        lines.append(f"{header}\n{guidelines}")
    return "\n\n".join(lines)
