"""Short-answer grading: questions and reference answers, nominal label rubrics, and the asag template."""

from __future__ import annotations

import csv
import importlib.util
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from abaes_eval_fwk.config.prompts_config import default_prompts_config
from abaes_eval_fwk.config.retrieval_config import ExamplesSelection, RetrievalConfig
from abaes_eval_fwk.configuration import load_config, prompts_config
from abaes_eval_fwk.core.agents.base_agent import TokenUsageCallback
from abaes_eval_fwk.core.agents.final_agent import (
    AdjudicationFinalHolisticAgent,
    AdjudicationWithReviewFinalHolisticAgent,
    Verdict,
    pool_average_score,
)
from abaes_eval_fwk.core.models.assessment import (
    GradingRecord,
    HumanAssessment,
    LLMAssessment,
    PredictedScore,
    Question,
    Statistics,
    StudentSubmission,
)
from abaes_eval_fwk.core.models.experiment import CalibrationPool
from abaes_eval_fwk.core.models.rubric import (
    LabelType,
    Rubric,
    Scale,
    label_disagreement,
    majority_label,
    pool_score,
)
from abaes_eval_fwk.core.retriever.retriever import Retriever
from abaes_eval_fwk.experiment.eval.metrics.compute_metrics import (
    MetricsInput,
    MetricsSet,
    TotalMetrics,
    reported_metrics,
    resolve_metrics,
)
from abaes_eval_fwk.experiment.eval.metrics.procedure_outcomes import disagreement_outcomes
from abaes_eval_fwk.experiment.eval.metrics.wilcoxon import comparison_rows, run_mcnemar
from abaes_eval_fwk.experiment.result.result_parsers import parse_grading_result
from abaes_eval_fwk.experiment.setup.dataset.dataset_loader import _validate_questions
from abaes_eval_fwk.experiment.setup.rubric.rubric_loader import load_rubric
from abaes_eval_fwk.experiment.setup.sample.data_sampler import (
    reference_answers_tuple,
    submission_from_row,
)
from abaes_eval_fwk.templates import initialize
from abaes_eval_fwk.utils.prompt_formatters import (
    format_examples,
    question_inputs,
    scale_description,
    truncate_examples_block,
)
from abaes_eval_fwk.utils.resources import config_resource, rubric_resource

LABELS = {0: "correct", 1: "contradictory", 2: "incorrect"}


def _nominal(rubric: Rubric) -> Rubric:
    return replace(rubric, scale=Scale(0, 2), label_type=LabelType.NOMINAL, labels=dict(LABELS))


def _answer(essay_id, text, score, question=None, criterion=None, rubric=None):
    return HumanAssessment(
        submission=StudentSubmission(essay_id, text, question),
        human_score=score,
        criterion=criterion or rubric.holistic_criterion(),
    )


def _extension(name: str):
    """Load one asag template extension under its own module name, apart from the playground's."""
    spec = importlib.util.spec_from_file_location(
        f"asag_extensions_{name}", str(config_resource(f"asag/extensions/{name}.py"))
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Q1 = Question("Q1", "Why does ice float?", ("Ice is less dense than water.",))
Q2 = Question("Q2", "What is a lever?", ("A bar turning on a fulcrum.", "A simple machine."))

# --------------------------------------------------------------------------- rubrics


def test_a_nominal_rubric_names_every_code_on_its_scale(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text(
        "assignment_type: short answer\nscore_ranges: {overall: [0, 2]}\n"
        "label_type: nominal\nlabels: {0: correct, 1: contradictory, 2: incorrect}\n"
    )
    rubric = load_rubric(str(path), "r")
    assert rubric.is_nominal and rubric.labels == LABELS


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("label_type: nominal\nlabels: {0: correct, 1: incorrect}\n", "every score code"),
        ("labels: {0: a, 1: b, 2: c}\n", "require label_type: nominal"),
        ("label_type: nominal\nlabels: {0: a, 1: a, 2: b}\n", "unique"),
    ],
)
def test_nominal_labels_are_validated_when_the_rubric_is_parsed(tmp_path, extra, message):
    path = tmp_path / "r.yaml"
    path.write_text("assignment_type: short answer\nscore_ranges: {overall: [0, 2]}\n" + extra)
    with pytest.raises(ValueError, match=message):
        load_rubric(str(path), "r")


def test_every_packaged_short_answer_rubric_parses():
    for name in ("scientsbank", "beetle"):
        for ways, top in ((5, 4), (3, 2), (2, 1)):
            rubric = load_rubric(str(rubric_resource(f"rubrics/asag/{name}_{ways}way.yaml")), "x")
            assert rubric.is_nominal and rubric.scale == Scale(0, top)
            assert rubric.criteria_aggregation == f"extensions.aggregation:semeval_{ways}way"
    mohler = load_rubric(str(rubric_resource("rubrics/asag/mohler.yaml")), "Mohler")
    assert not mohler.is_nominal and mohler.is_dimension and mohler.scale == Scale(0, 5)


# --------------------------------------------------------------------------- questions


def test_a_row_naming_a_question_builds_a_submission_that_carries_it():
    row = {
        "essay_id": "a1",
        "essay": "It is lighter.",
        "question_id": "Q1",
        "question": Q1.text,
        "reference_answers": np.array(["Ice is less dense than water."]),
    }
    assert submission_from_row(row) == StudentSubmission("a1", "It is lighter.", Q1)
    assert submission_from_row({"essay_id": "e1", "essay": "An essay."}).question is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("one", ("one",)), (["a", " ", "b"], ("a", "b")), (float("nan"), ()), (None, ())],
)
def test_reference_answers_normalize_to_a_tuple(value, expected):
    assert reference_answers_tuple(value) == expected


def test_question_columns_must_come_together_with_one_wording_per_id():
    with pytest.raises(ValueError, match="supplied together"):
        _validate_questions(pd.DataFrame({"question_id": ["Q1"]}), "Corpus")
    two_wordings = pd.DataFrame({"question_id": ["Q1", "Q1"], "question": ["A?", "B?"]})
    with pytest.raises(ValueError, match="more than one wording"):
        _validate_questions(two_wordings, "Corpus")


def test_question_inputs_fall_back_to_the_rubric_prompt_for_an_essay_set(rubric):
    assert question_inputs(rubric, None) == {
        "assignment_prompt": rubric.prompt,
        "reference_answer": "",
        "reference_comparison_step": "",
    }
    values = question_inputs(rubric, Q2)
    assert values["assignment_prompt"] == Q2.text
    assert "1. A bar turning on a fulcrum.\n2. A simple machine." in values["reference_answer"]
    assert "not a scored example" in values["reference_answer"]
    assert "The rubric, not the reference answer" in values["reference_comparison_step"]


def test_scale_description_lists_the_labels_of_a_nominal_rubric(rubric):
    assert scale_description(rubric, rubric.scale) == "Official score range: 0–4"
    nominal = _nominal(rubric)
    assert "0 = correct\n1 = contradictory\n2 = incorrect" in scale_description(
        nominal, nominal.scale
    )
    assert scale_description(nominal, Scale(0, 1), holistic=False) == "Official score range: 0–1"


# --------------------------------------------------------------------------- examples


def test_essay_examples_keep_their_score_headers(rubric):
    example = _answer("e1", "Text.", 3, rubric=rubric)
    assert format_examples([example], rubric) == '--- Score 3 ---\n"""\nText.\n"""'


def test_label_examples_name_their_class_and_show_another_questions_wording(rubric):
    nominal = _nominal(rubric)
    same = _answer("a1", "Less dense.", 0, Q1, rubric=nominal)
    other = _answer("a2", "A bar.", 2, Q2, rubric=nominal)
    block = format_examples([same, other], nominal, question_id="Q1")
    assert block.startswith('--- Label 0: correct ---\n"""\nLess dense.\n"""')
    assert "--- Label 2: incorrect ---\nQuestion: What is a lever?\nReference answers:\n" in block


def test_truncation_shortens_the_quoted_answer_and_keeps_its_question(rubric):
    nominal = _nominal(rubric)
    other = _answer("a2", "one two three four five six", 2, Q1, rubric=nominal)
    truncated = truncate_examples_block(format_examples([other], nominal), 0.5)
    assert "Question: Why does ice float?" in truncated
    assert '"""\none two three [...]\n"""' in truncated


# --------------------------------------------------------------------------- retrieval


def _pool(rubric):
    entries = [
        _answer("a1", "q1 right", 0, Q1, rubric=rubric),
        _answer("a2", "q1 wrong", 2, Q1, rubric=rubric),
        _answer("b1", "q2 right", 0, Q2, rubric=rubric),
        _answer("b2", "q2 wrong", 2, Q2, rubric=rubric),
        _answer("b3", "q2 contradiction", 1, Q2, rubric=rubric),
    ]
    return CalibrationPool(human_assessments=entries, index_path="unused.faiss")


def test_retrieval_draws_from_the_graded_question_and_falls_back_to_the_whole_pool(rubric):
    nominal = _nominal(rubric)
    retrieval = RetrievalConfig(
        n_ex_per_score=1, examples_selection=ExamplesSelection.RANDOM, max_examples=6
    )
    holistic = nominal.holistic_criterion()
    same = Retriever.select_reference_examples(
        nominal, _pool(nominal), "x", retrieval, holistic, question_id="Q1"
    )
    assert {e.essay_id for e in same} == {"a1", "a2"}
    unseen = Retriever.select_reference_examples(
        nominal, _pool(nominal), "x", retrieval, holistic, question_id="Q9"
    )
    assert {e.human_score for e in unseen} == {0, 1, 2}


# --------------------------------------------------------------------------- scoring


def test_a_nominal_score_must_be_a_whole_label_code():
    with pytest.raises(ValueError, match="label code"):
        parse_grading_result({"score": 1.5}, 0, 2, None, nominal=True)
    assert parse_grading_result({"score": 1.5}, 0, 2, None).score.raw_score == 1.5


def test_pooling_votes_on_labels_and_averages_points():
    assert pool_score([1, 2, 2], nominal=False) == 2
    assert pool_score([1, 2, 2], nominal=True) == 2
    assert pool_score([0, 1], nominal=True) == 0
    assert pool_score([0, 1], nominal=True, prefer=1) == 1
    assert majority_label([0, 1, 0]) == 0 and majority_label([0, 1, 2]) is None
    assert label_disagreement([0, 1, 0]) == pytest.approx(2 / 3)


def _holistic_item(agent, rubric, scores, own=2):
    holistic = rubric.holistic_criterion()

    def record(score):
        return GradingRecord(
            _answer("a1", "work", 0, Q1, rubric=rubric),
            LLMAssessment(PredictedScore(score), "j", 0.8, statistics=Statistics()),
        )

    agent.source_labels = tuple(f"m{i}" for i in range(len(scores)))
    inputs = agent._build_inputs_and_tools(
        [[record(s)] for s in scores], rubric, "work", [record(own)], Q1
    )
    (item,) = inputs["items"]
    assert item.nominal and item.template_inputs["reference_answer"]
    assert holistic.name == item.label
    return item


def test_disagreement_adjudication_keeps_a_strict_majority_label(rubric):
    nominal = _nominal(rubric)
    agent = AdjudicationFinalHolisticAgent()
    agreed = _holistic_item(agent, nominal, [1, 1, 2])
    assert agent._verdict([], TokenUsageCallback(), agreed) == Verdict("agreement", 1)
    turn = agent._build_turn(agreed, agreed.template_inputs, Verdict("agreement", 1))
    assert "majority label, 1 (contradictory)" in turn.system
    split = _holistic_item(agent, nominal, [0, 1, 2], own=2)
    assert agent._verdict([], TokenUsageCallback(), split) == Verdict("disagreement", 2)
    assert pool_average_score(split) == 0


class _Reviews:
    """Stands in for a Reviewer, marking the assessments at `admissible` positions admissible."""

    def __init__(self, admissible):
        self.calls = 0
        self._admissible = admissible

    def review(self, *args, **kwargs):
        verdict = self.calls in self._admissible
        self.calls += 1
        return {"rubric_consistency": verdict, "evidence_grounding": verdict}

    def is_admissible(self, review):
        return review["rubric_consistency"] and review["evidence_grounding"]


@pytest.mark.parametrize(
    ("scores", "admissible", "expected"),
    [
        ([1, 2, 1], {0, 1, 2}, Verdict("positive", 1, admissible_idx=(0, 1, 2))),
        ([1, 2, 0], {0, 1, 2}, Verdict("positive", 1, admissible_idx=(0, 1, 2))),
        ([1, 0, 0], {0}, Verdict("mixed", 2, admissible_idx=(0,))),
        ([1, 0, 0], set(), Verdict("negative", 2)),
    ],
)
def test_review_adjudication_votes_on_the_admissible_labels(rubric, scores, admissible, expected):
    agent = AdjudicationWithReviewFinalHolisticAgent()
    item = _holistic_item(agent, _nominal(rubric), scores, own=2)
    agent._reviewer = _Reviews(admissible)
    assert agent._verdict([], TokenUsageCallback(), item) == expected


def test_disagreement_outcomes_use_the_majority_rule_for_labels(tmp_path, rubric):
    nominal = replace(_nominal(rubric), rubric_id="Corpus")
    paths = []
    for i, scores in enumerate([[0, 1], [0, 2], [1, 0]]):
        path = tmp_path / f"source_{i}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "essay_id", "criterion", "human_score", "pred_score_raw"])
            for j, score in enumerate(scores):
                writer.writerow(["Corpus", str(j), "holistic", 0, score])
        paths.append(path)
    outcomes = disagreement_outcomes(paths, {"Corpus": nominal})
    assert outcomes[("Corpus", "0", "holistic")].outcome == "agreement"
    assert outcomes[("Corpus", "1", "holistic")].outcome == "disagreement"


# --------------------------------------------------------------------------- metrics


def _labels_set(preds, humans, nominal=True):
    return MetricsSet(
        "Corpus",
        [MetricsInput(str(i), p, h, None) for i, (p, h) in enumerate(zip(preds, humans))],
        scale=Scale(0, 2),
        nominal=nominal,
    )


def test_label_sets_get_classification_metrics_and_no_ordinal_ones():
    group = _labels_set([0, 1, 2, 2], [0, 1, 1, 2])
    resolve_metrics(group, Scale(0, 2))
    assert group.resolved["accuracy"] == pytest.approx(0.75)
    assert group.resolved["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
    assert math.isnan(group.resolved["qwk"]) and math.isnan(group.resolved["nmae"])
    ordinal = _labels_set([0, 1, 2, 2], [0, 1, 1, 2], nominal=False)
    resolve_metrics(ordinal, Scale(0, 2))
    assert not math.isnan(ordinal.resolved["qwk"])


def test_classification_columns_stay_out_of_essay_tables_by_default():
    assert reported_metrics() == ["nmae", "nrmse", "pearson", "spearman", "qwk"]


def test_mcnemar_tests_only_the_discordant_pairs():
    result = run_mcnemar([1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1])
    assert (result.statistic, result.n_nonzero, result.n_pairs) == (5, 6, 7)
    assert result.p_value == pytest.approx(0.21875)
    assert result.effect_size == pytest.approx(4 / 6)
    with pytest.raises(ValueError, match="0 \\(correct\\) or 1"):
        run_mcnemar([0.5], [0])


def _total(name, preds, humans, nominal):
    group = _labels_set(preds, humans, nominal)
    resolve_metrics(group, Scale(0, 2))
    return TotalMetrics(name, [group])


def test_label_comparisons_name_their_test_and_essay_comparisons_keep_their_columns():
    nominal = comparison_rows(
        _total("a", [0, 1, 2], [0, 1, 1], True), _total("b", [0, 0, 1], [0, 1, 1], True)
    )
    assert nominal[0]["Test"] == "McNemar" and "First Error" in nominal[0]
    ordinal = comparison_rows(
        _total("a", [0, 1, 2], [0, 1, 1], False), _total("b", [0, 0, 1], [0, 1, 1], False)
    )
    assert "Test" not in ordinal[0] and "First NMAE" in ordinal[0]


# --------------------------------------------------------------------------- asag template


def test_the_asag_template_validates_without_its_data(tmp_path):
    path = initialize(tmp_path / "asag", "asag")
    config = load_config(path)
    assert len(config.datasets) == 16
    assert {p.name for p in (path.parent / "extensions").glob("*.py")} >= {
        "datasets.py",
        "sampling.py",
        "aggregation.py",
    }
    assert config.sampling.evaluation_strategy == "extensions.sampling:evaluation_split_sample"


def test_asag_prompts_name_the_examples_as_scored_while_essays_keep_their_wording(tmp_path):
    config = load_config(initialize(tmp_path / "asag", "asag"))
    assert config.prompts.examples_heading.startswith("Scored examples (other students' answers")
    assert "as strictly or as leniently as the raters" in config.prompts.examples_step
    assert default_prompts_config().examples_heading == "Reference examples:"
    assert prompts_config({"examples_step": "Match them."}).examples_step == "Match them."
    with pytest.raises(ValueError, match="examples_heading must be nonempty"):
        prompts_config({"examples_heading": " "})


def _semeval_frames():
    train = pd.DataFrame(
        {
            "id": ["FF.Q1.S1.SA1", "FF.Q1.S2.SA2", "FF.Q2.S1.SA3"],
            "question": ["Why?", "Why?", "How?"],
            "reference_answer": ["Because.", "Because.", "Like so."],
            "student_answer": ["Because. ", "No idea", "Somehow"],
            "label": [0, 4, 2],
        }
    )
    test = train.assign(id=["FF.Q1.S3.SA4", "FF.Q1.S4.SA5", "FF.Q2.S2.SA6"], label=[1, 3, 0])
    references = pd.DataFrame(
        {
            "id": ["FF.Q1.RA1", "FF.Q1.RA2"],
            "question": ["Why?", "Why?"],
            "reference_answer": ["Minimal.", "Best."],
            "standard": [0, 2],
        }
    )
    return {"train": train, "test-ua": test, "all-reference-answers": references}


class _Dataset:
    label = "Beetle 3-way UA"
    slug = "beetle_3-way_ua"
    calibration_per_score = 1
    seed = 42


def test_semeval_loader_collapses_labels_and_orders_reference_answers(tmp_path, monkeypatch):
    datasets = _extension("datasets")
    frames = _semeval_frames()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "all-reference-answers-00001.parquet").touch()
    monkeypatch.setattr(datasets, "_parquet", lambda root, split: frames[split].copy())
    df = datasets.beetle_3way_ua(dataset=_Dataset(), data_path=str(tmp_path))
    assert list(df["human_score"]) == [0, 2, 2, 1, 2, 0]
    assert list(df["split"]) == ["train"] * 3 + ["test-ua"] * 3
    assert df.loc[0, "question_id"] == "FF.Q1" and df.loc[0, "essay"] == "Because."
    assert df.loc[0, "reference_answers"] == ("Best.", "Minimal.")
    assert df.loc[2, "reference_answers"] == ("Like so.",)


def test_mohler_loader_halves_exam_scores_onto_the_assignment_scale(monkeypatch):
    datasets = _extension("datasets")
    raw = pd.DataFrame(
        {
            "id": ["E01.Q01.A00", "E11.Q01.A00", "E11.Q01.A01"],
            "question": ["What?", "Why?", "Why?"],
            "instructor_answer": ["This.", "That.", "That."],
            "student_answer": ["Line one<br>line two", "x", "y"],
            "score_grader_1": [4.0, 7.5, 10.0],
        }
    )
    monkeypatch.setattr(datasets, "_parquet", lambda root, split: raw.copy())
    df = datasets.mohler(dataset=_Dataset(), data_path="unused")
    assert list(df["human_score"]) == [4, 4, 5]
    assert list(df["question_id"]) == ["E01.Q01", "E11.Q01", "E11.Q01"]
    assert df.loc[0, "essay"] == "Line one\nline two"


def test_asap_sas_loader_scores_the_test_split_from_the_released_solution(tmp_path):
    datasets = _extension("datasets")
    (tmp_path / "train.tsv").write_text(
        "Id\tEssaySet\tScore1\tScore2\tEssayText\n1\t1\t2\t2\tAn answer.\n", encoding="latin-1"
    )
    (tmp_path / "public_leaderboard_rel_2.tsv").write_text(
        "Id\tEssaySet\tEssayText\n9\t1\tAnother.\n", encoding="latin-1"
    )
    (tmp_path / "public_leaderboard_solution.csv").write_text(
        "id,essay_set,essay_weight,essay_score\n9,1,0.1,3\n"
    )
    df = datasets.asap_sas(dataset=_Dataset(), data_path=str(tmp_path))
    assert list(df["human_score"]) == [2, 3] and list(df["split"]) == ["train", "test"]
    assert list(df["set_id"]) == ["1", "1"]


def test_asap_sas_set_takes_question_and_reference_answer_from_its_rubric(tmp_path):
    datasets = _extension("datasets")
    (tmp_path / "train.tsv").write_text(
        "Id\tEssaySet\tScore1\tScore2\tEssayText\n1\t1\t2\t2\tAn answer.\n2\t2\t1\t1\tOther set.\n",
        encoding="latin-1",
    )
    (tmp_path / "public_leaderboard_rel_2.tsv").write_text(
        "Id\tEssaySet\tEssayText\n9\t1\tAnother.\n", encoding="latin-1"
    )
    (tmp_path / "public_leaderboard_solution.csv").write_text(
        "id,essay_set,essay_weight,essay_score\n9,1,0.1,3\n"
    )
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("prompt: |\n  Name three things.\nreference_answer: |\n  - one\n  - two\n")

    class _Set(_Dataset):
        subset_id = "1"
        rubric_path = str(rubric)

    df = datasets.asap_sas(dataset=_Set(), data_path=str(tmp_path))
    assert list(df["essay_id"]) == ["1", "9"]
    assert set(df["question_id"]) == {"asap_sas_set_1"}
    assert set(df["question"]) == {"Name three things."}
    assert list(df["reference_answers"]) == [("- one\n- two",)] * 2

    rubric.write_text("prompt: Name three things.\n")
    df = datasets.asap_sas(dataset=_Set(), data_path=str(tmp_path))
    assert list(df["reference_answers"]) == [(), ()]


def test_calibration_draws_train_answers_per_question_and_label(rubric):
    sampling = _extension("sampling")
    df = pd.DataFrame(
        {
            "essay_id": ["t1", "t2", "t3", "t4", "e1", "e2"],
            "human_score": [0, 0, 1, 0, 0, 1],
            "question_id": ["Q1", "Q1", "Q1", "Q2", "Q1", "Q1"],
            "split": ["train"] * 4 + ["test-ua"] * 2,
            "set_id": "s",
        }
    )
    pool = sampling.per_question_calibration(_Dataset(), df, rubric)
    assert set(pool["essay_id"]) <= {"t1", "t2", "t3", "t4"} and len(pool) == 3
    assert set(pool.columns) >= {"rubric_id", "essay_id", "human_score", "ideas"}
    sample = sampling.evaluation_split_sample(df, n_per_set=10)
    assert set(sample["essay_id"]) == {"e1", "e2"}


@pytest.mark.parametrize(
    ("facets", "five", "three", "two"),
    [
        ((0, 1, 1, 1), 4, 2, 1),
        ((1, 0, 0, 0), 3, 2, 1),
        ((1, 1, 1, 1), 1, 1, 1),
        ((1, 1, 0, 1), 0, 0, 0),
        ((1, 1, 0, 0), 2, 2, 1),
    ],
)
def test_semeval_decision_lists_check_the_gravest_failure_first(facets, five, three, two):
    aggregation = _extension("aggregation")
    scores = dict(zip(aggregation.FACETS, facets, strict=True))
    assert aggregation.semeval_5way(rubric=None, scores=scores) == five
    assert aggregation.semeval_3way(rubric=None, scores=scores) == three
    assert aggregation.semeval_2way(rubric=None, scores=scores) == two


@pytest.mark.parametrize("name", ["mohler", *(f"asap_sas_set_{n}" for n in range(1, 11))])
def test_ordinal_asag_rubrics_grade_the_shared_content_criteria_on_their_scale(name):
    rubric = load_rubric(str(rubric_resource(f"rubrics/asag/{name}.yaml")), name)
    assert [c.name for c in rubric.criteria] == ["relevance", "correctness", "completeness"]
    assert rubric.criteria_aggregation == "extensions.aggregation:content_minimum"
    assert rubric.is_dimension and rubric.get_criterion_scale() == rubric.scale
    for criterion in rubric.criteria:
        scores = [level.score for level in criterion.score_levels]
        assert scores == list(range(rubric.scale.max, rubric.scale.min - 1, -1))


def test_the_weakest_content_criterion_decides_the_score():
    aggregation = _extension("aggregation")
    scores = {"relevance": 3, "correctness": 2, "completeness": 1}
    assert aggregation.content_minimum(rubric=None, scores=scores) == 1
    assert aggregation.content_minimum(rubric=None, scores={**scores, "completeness": 3}) == 2
    with pytest.raises(ValueError, match="completeness"):
        aggregation.content_minimum(rubric=None, scores={"relevance": 3, "correctness": 2})
