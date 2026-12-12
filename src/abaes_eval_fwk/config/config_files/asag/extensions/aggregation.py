"""Criteria aggregations for the asag rubrics, named in a rubric as `criteria_aggregation: extensions.aggregation:<function>`.

SemEval label decision lists over binary facet criteria: the facets follow the 5-way label
definitions of Dzikovska et al. (2013) and the first rule that matches decides the label; the 3-
and 2-way schemes then collapse it as the task does. Ordinal rubrics combine the same content
criteria, graded on their own scale, by their minimum.
"""

from __future__ import annotations

from collections.abc import Mapping

FACETS = ("domain_content", "addresses_question", "contradicts_reference", "complete")

# 5-way codes: 0 correct, 1 contradictory, 2 partially_correct_incomplete, 3 irrelevant,
# 4 non_domain.
_COLLAPSE = {
    3: {0: 0, 1: 1, 2: 2, 3: 2, 4: 2},  # correct, contradictory, incorrect
    2: {0: 0, 1: 1, 2: 1, 3: 1, 4: 1},  # correct, incorrect
}


def five_way_label(scores: Mapping[str, int]) -> int:
    """Decide a 5-way label from the four 0/1 facet scores, checking the gravest failure first."""
    if missing := set(FACETS) - set(scores):
        raise ValueError(f"SemEval decision list needs facet scores for {sorted(missing)}")
    if not scores["domain_content"]:
        return 4
    if not scores["addresses_question"]:
        return 3
    if scores["contradicts_reference"]:
        return 1
    if scores["complete"]:
        return 0
    return 2


def semeval_5way(*, rubric, scores):
    return five_way_label(scores)


def semeval_3way(*, rubric, scores):
    return _COLLAPSE[3][five_way_label(scores)]


def semeval_2way(*, rubric, scores):
    return _COLLAPSE[2][five_way_label(scores)]


# Ordinal rubrics grade relevance, correctness, and completeness on the overall scale. A full score
# needs all three, as SemEval's "correct" (complete and correct) does, so the weakest one decides.
CONTENT_CRITERIA = ("relevance", "correctness", "completeness")


def content_minimum(*, rubric, scores):
    """The lowest of the content criteria: an answer scores only as high as its weakest one."""
    if missing := set(CONTENT_CRITERIA) - set(scores):
        raise ValueError(f"Content criteria need scores for {sorted(missing)}")
    return min(scores[name] for name in CONTENT_CRITERIA)
