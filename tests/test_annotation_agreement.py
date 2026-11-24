"""Inter-annotator agreement and positive-label shares, as the agreement command reports them."""

import csv

import pandas as pd
import pytest

from abaes_eval_fwk.experiment.eval.metrics.annotation_agreement import (
    gwet_ac1,
    read_annotations,
    save_annotation_agreement,
)


def annotations(path, labels, *, dataset="Custom", columns=("rubric_consistency",)):
    """One annotation CSV; `labels[j]` is essay j's label for every column in `columns`."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "essay_id", *columns])
        writer.writeheader()
        for j, label in enumerate(labels):
            writer.writerow(
                {"dataset": dataset, "essay_id": str(j), **dict.fromkeys(columns, label)}
            )
    return path


def test_gwet_ac1_corrects_observed_agreement_for_chance():
    # pa = 3/4, pi = (3/4 + 1/2) / 2 = 5/8, pe = 2 * 5/8 * 3/8 = 15/32 -> (24 - 15) / (32 - 15)
    first, second = pd.Series([1, 1, 1, 0]), pd.Series([1, 1, 0, 0])
    assert gwet_ac1(first, second) == pytest.approx(9 / 17)


def test_gwet_ac1_is_defined_when_every_label_is_positive():
    """Unlike Cohen's kappa, AC1 stays defined (and perfect) without any negative label."""
    assert gwet_ac1(pd.Series([1, 1, 1]), pd.Series([1, 1, 1])) == 1


def test_agreement_positive_labels_and_disagreements(tmp_path):
    first = annotations(tmp_path / "a1.csv", ["1", "1", "1", "0"])
    second = annotations(tmp_path / "a2.csv", ["1", "1", "0", "0"])
    consensus = annotations(tmp_path / "final.csv", ["1", "1", "1", "0"])
    paths = save_annotation_agreement(
        tmp_path / "out", first, second, consensus_csv=consensus, criteria=["rubric_consistency"]
    )
    assert [p.name for p in paths] == ["agreement.csv", "positive_labels.csv", "disagreements.csv"]

    agreement = pd.read_csv(paths[0])
    assert list(agreement.Dataset) == ["Custom", "All items"]
    overall = agreement.iloc[-1]
    assert (overall.Items, overall.Agreements, overall["OPA (%)"]) == (4, 3, 75)
    assert overall["Gwet AC1 (%)"] == pytest.approx(100 * 9 / 17)

    positive = pd.read_csv(paths[1])
    overall = positive[positive.Dataset == "All items"].set_index("Annotation")
    assert overall.Percent.to_dict() == {"Annotator 1": 75, "Annotator 2": 50, "Consensus": 75}

    assert pd.read_csv(paths[2], dtype=str).to_dict("records") == [
        {
            "Criterion": "rubric_consistency",
            "Dataset": "Custom",
            "Essay ID": "2",
            "Annotator 1": "1",
            "Annotator 2": "0",
            "Consensus": "1",
        }
    ]


def test_agreement_without_consensus_reports_both_annotators(tmp_path):
    columns = ("rubric_consistency", "evidence_grounding")
    first = annotations(tmp_path / "a1.csv", ["1", "0"], columns=columns)
    second = annotations(tmp_path / "a2.csv", ["1", "0"], columns=columns)
    paths = save_annotation_agreement(tmp_path / "out", first, second)
    agreement = pd.read_csv(paths[0])
    assert list(agreement.Criterion.unique()) == list(columns)
    assert (agreement["OPA (%)"] == 100).all()
    assert set(pd.read_csv(paths[1]).Annotation) == {"Annotator 1", "Annotator 2"}
    assert pd.read_csv(paths[2]).empty


def test_annotators_must_label_the_same_items(tmp_path):
    first = annotations(tmp_path / "a1.csv", ["1", "1"])
    second = annotations(tmp_path / "a2.csv", ["1"])
    with pytest.raises(ValueError, match="Annotator 2 annotates different items"):
        save_annotation_agreement(tmp_path / "out", first, second, criteria=["rubric_consistency"])


@pytest.mark.parametrize(
    ("labels", "columns", "message"),
    [
        (["True"], ("rubric_consistency",), "must be 1 or 0"),
        (["1"], ("evidence_grounding",), "missing annotation columns"),
    ],
)
def test_malformed_annotations_fail(tmp_path, labels, columns, message):
    path = annotations(tmp_path / "a.csv", labels, columns=columns)
    with pytest.raises(ValueError, match=message):
        read_annotations(path, ["rubric_consistency"])


def test_duplicate_annotations_fail(tmp_path):
    path = annotations(tmp_path / "a.csv", ["1"])
    with path.open("a", newline="") as handle:
        handle.write("Custom,0,0\n")
    with pytest.raises(ValueError, match="duplicate annotation"):
        read_annotations(path, ["rubric_consistency"])
