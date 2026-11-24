"""Inter-annotator agreement on human annotations of score justifications.

Each annotation CSV holds one annotator's labels (or the consensus labels), one row per annotated
justification keyed by `dataset` and `essay_id`, with a `1`/`0` column per annotation criterion.
Two annotators' independent labels give overall percentage agreement (OPA) and Gwet's AC1 for
each criterion; every annotation file gives the share of positive labels.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from abaes_eval_fwk.core.models.assessment import ReviewField, parse_csv_flag
from abaes_eval_fwk.experiment.eval.metrics.procedure_outcomes import ALL_ITEMS

# The final agent's review criteria, which the human annotators judge again.
DEFAULT_CRITERIA = (ReviewField.RUBRIC_CONSISTENCY.value, ReviewField.EVIDENCE_GROUNDING.value)
KEY = ["dataset", "essay_id"]
ANNOTATOR_1, ANNOTATOR_2, CONSENSUS = "Annotator 1", "Annotator 2", "Consensus"


def read_annotations(path: Path, criteria: Sequence[str] = DEFAULT_CRITERIA) -> pd.DataFrame:
    """Read one annotation CSV into a frame indexed by (dataset, essay_id), one 0/1 column per
    criterion."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if missing := {*KEY, *criteria} - set(frame.columns):
        raise ValueError(f"{path}: missing annotation columns {sorted(missing)}")
    if frame.duplicated(KEY).any():
        first = frame[frame.duplicated(KEY)].iloc[0]
        raise ValueError(f"{path}: duplicate annotation for {tuple(first[KEY])}")
    labels = frame.set_index(KEY)
    return pd.DataFrame(
        {c: [int(parse_csv_flag(v, c)) for v in labels[c]] for c in criteria}, index=labels.index
    )


def gwet_ac1(first: pd.Series, second: pd.Series) -> float:
    """Gwet's AC1 for two annotators' binary labels: (pa − pe) / (1 − pe), where pa is the
    observed agreement and pe = 2π(1 − π) the chance agreement, π being the mean of the two
    annotators' positive shares. pe never exceeds 0.5, so the coefficient is always defined."""
    observed = (first == second).mean()
    positive = (first.mean() + second.mean()) / 2
    chance = 2 * positive * (1 - positive)
    return (observed - chance) / (1 - chance)


def _groups(labels: pd.DataFrame):
    """Each dataset's rows, then all rows."""
    for label, group in labels.groupby(level="dataset", sort=True):
        yield label, group
    yield ALL_ITEMS, labels


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> list[dict]:
    """OPA and Gwet's AC1 for each criterion, per dataset and over all items, in percent."""
    rows = []
    for criterion in first.columns:
        for label, group in _groups(first):
            a, b = group[criterion], second.loc[group.index, criterion]
            agreed = int((a == b).sum())
            rows.append(
                {
                    "Criterion": criterion,
                    "Dataset": label,
                    "Items": len(group),
                    "Agreements": agreed,
                    "OPA (%)": 100 * agreed / len(group),
                    "Gwet AC1 (%)": 100 * gwet_ac1(a, b),
                }
            )
    return rows


def positive_labels(annotations: dict[str, pd.DataFrame]) -> list[dict]:
    """Count each annotation's positive labels per criterion, per dataset and over all items."""
    rows = []
    for name, labels in annotations.items():
        for criterion in labels.columns:
            for label, group in _groups(labels):
                positive = int(group[criterion].sum())
                rows.append(
                    {
                        "Annotation": name,
                        "Criterion": criterion,
                        "Dataset": label,
                        "Items": len(group),
                        "Positive": positive,
                        "Percent": 100 * positive / len(group),
                    }
                )
    return rows


def save_annotation_agreement(
    output_dir: Path,
    first_csv: Path,
    second_csv: Path,
    *,
    consensus_csv: Path | None = None,
    criteria: Sequence[str] = DEFAULT_CRITERIA,
) -> list[Path]:
    """Write agreement between two annotators, every annotation's positive-label shares, and the
    items the annotators labelled differently, with their consensus label when one is given."""
    criteria = list(dict.fromkeys(criteria))
    if not criteria:
        raise ValueError("At least one annotation criterion is required")
    annotations = {ANNOTATOR_1: read_annotations(first_csv, criteria)}
    annotations[ANNOTATOR_2] = read_annotations(second_csv, criteria)
    if consensus_csv is not None:
        annotations[CONSENSUS] = read_annotations(consensus_csv, criteria)
    items = set(annotations[ANNOTATOR_1].index)
    for name, labels in annotations.items():
        if set(labels.index) != items:
            raise ValueError(
                f"{name} annotates different items than {ANNOTATOR_1}: "
                f"{len(set(labels.index) - items)} extra, {len(items - set(labels.index))} missing"
            )
    first, second = annotations[ANNOTATOR_1], annotations[ANNOTATOR_2]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agreement_path = output_dir / "agreement.csv"
    pd.DataFrame(agreement(first, second)).to_csv(agreement_path, index=False)
    positive_path = output_dir / "positive_labels.csv"
    pd.DataFrame(positive_labels(annotations)).to_csv(positive_path, index=False)
    disagreements_path = output_dir / "disagreements.csv"
    with disagreements_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Criterion", "Dataset", "Essay ID", *annotations])
        for criterion in criteria:
            differing = first.index[first[criterion] != second.loc[first.index, criterion]]
            for key in sorted(differing):
                writer.writerow(
                    [
                        criterion,
                        *key,
                        *(labels.at[key, criterion] for labels in annotations.values()),
                    ]
                )
    return [agreement_path, positive_path, disagreements_path]
