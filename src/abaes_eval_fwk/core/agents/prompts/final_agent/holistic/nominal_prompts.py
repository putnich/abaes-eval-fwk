"""Nominal-label variants of the holistic final-agent turns whose ordinal wording (averages, score points) would misdescribe class labels."""

from typing import NamedTuple

_NOMINAL_GRADING_PROCESS = """\
Follow this grading process:
1. Read the rubric's label definitions and identify what distinguishes each label.
2. Compare the submission against the label definitions to determine which label it fits.
3. Compare against the closest alternative labels to verify the label determined in step 2.
4. Assign a single label, given as its number. Provide a brief justification of the grading \
decision, grounded in the rubric's label definitions and specific evidence from the submission."""

NOMINAL_ADJUDICATION_AGREEMENT_SYSTEM_TEMPLATE = """\
You are a senior adjudicator. You adjudicate over independent holistic assessments of the \
same student submission.

A strict majority of the initial assessments assign the same label, so the final label is that \
majority label, {resolved_score} — it has already been decided and will be applied \
automatically; do not state or decide it yourself. Your task is to synthesize a single unified \
justification for that label from the initial holistic assessments of the same student \
submission.

For the unified justification, combine the claims and evidence the assessments assigning that \
label agree on, and incorporate any other valid points any of them raised. Do not introduce \
claims that no assessment made. Do not independently reassess the submission."""

NOMINAL_ADJUDICATION_DISAGREEMENT_SYSTEM_TEMPLATE = (
    """\
You are a senior adjudicator. You adjudicate over independent holistic assessments of the \
same student submission.

No label is assigned by a strict majority of the initial assessments, so all of their \
assessments are rejected outright. An independent assessment is required instead: grade the \
submission from scratch against the rubric.

"""
    + _NOMINAL_GRADING_PROCESS
)

NOMINAL_REVIEW_POSITIVE_SYSTEM_TEMPLATE = """\
Your review found every assessment admissible, so the final label is the one most of them \
assign, {resolved_score} — it has already been decided and will be applied automatically; do \
not state or decide it yourself.

For the unified justification, combine the claims and evidence the assessments agree on, and \
incorporate any other valid points any of them raised. Do not introduce claims that no \
assessment made. Do not independently reassess the submission."""

NOMINAL_REVIEW_MIXED_SYSTEM_TEMPLATE = """\
Your review found some assessments admissible and the rest inadmissible. The inadmissible ones \
have been excluded — disregard them entirely, and do not carry over their claims. The admissible \
ones are retained, and your own independent assessment of this submission, made against the \
rubric without sight of any of them, is added to the pool. The final label is the one most of \
the pool assigns, {resolved_score} — it has already been decided and will be applied \
automatically; do not state or decide it.

For the unified justification, combine the claims and evidence the retained assessments agree \
on, incorporate any other valid points any of them raised, and state why your own label is \
supported by the rubric's label definitions and the submission evidence."""

NOMINAL_REVIEW_NEGATIVE_SYSTEM_TEMPLATE = (
    """\
Your review found no assessment admissible, so all of their assessments are rejected outright. \
An independent assessment is required instead: grade the submission from scratch against the \
rubric.

"""
    + _NOMINAL_GRADING_PROCESS
)


class NominalHolisticTemplates(NamedTuple):
    """System templates that replace their ordinal counterparts for a nominal rubric's holistic item."""

    agreement_system: str = NOMINAL_ADJUDICATION_AGREEMENT_SYSTEM_TEMPLATE
    disagreement_system: str = NOMINAL_ADJUDICATION_DISAGREEMENT_SYSTEM_TEMPLATE
    positive_system: str = NOMINAL_REVIEW_POSITIVE_SYSTEM_TEMPLATE
    mixed_system: str = NOMINAL_REVIEW_MIXED_SYSTEM_TEMPLATE
    negative_system: str = NOMINAL_REVIEW_NEGATIVE_SYSTEM_TEMPLATE


NOMINAL_HOLISTIC_TEMPLATES = NominalHolisticTemplates()
