"""Loaders for the short-answer corpora of the ASAG scoping review, named in `datasets.yaml` as `extensions.datasets:<function>`.

Each loader returns the base columns plus `question_id`, `question`, `reference_answers` and
`split`; `sampling.py` draws calibration from the train split and evaluates the test split.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from abaes_eval_fwk.utils.rounding import round_half_up

logger = logging.getLogger(__name__)

TRAIN = "train"

# SemEval-2013 Task 7 5-way codes, as the Hugging Face release numbers them, mapped onto each
# scheme's own codes. The 3- and 2-way schemes collapse the 5-way labels as the task defines
# (Dzikovska et al., 2013, Section 3.2).
SEMEVAL_SCHEMES: dict[int, dict[int, int]] = {
    5: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4},  # correct, contradictory, partially_correct_incomplete,
    # irrelevant, non_domain
    3: {0: 0, 1: 1, 2: 2, 3: 2, 4: 2},  # correct, contradictory, incorrect
    2: {0: 0, 1: 1, 2: 1, 3: 1, 4: 1},  # correct, incorrect
}
# Beetle's reference-answer standards, shown best first.
_BEETLE_STANDARD_ORDER = {2: 0, 1: 1, 0: 2}  # best, good, minimal

MOHLER_EXAMS = ("E11", "E12")  # graded 0-10, not 0-5


def _parquet(root: Path, split: str) -> pd.DataFrame:
    """Read one split of a Hugging Face snapshot, e.g. `data/test-ua-00001.parquet`."""
    files = sorted(root.glob(f"data/{split}-*.parquet")) or sorted(root.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No '{split}' parquet files under {root}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _require_path(dataset, data_path) -> Path:
    if not data_path:
        raise ValueError(f"{dataset.label}: set `data:` to the downloaded corpus folder")
    return Path(data_path)


def _question_id(answer_ids: pd.Series) -> pd.Series:
    """SemEval answer ids lead with their question's id, e.g. `EM.45b` in `EM.45b.110.1`."""
    return answer_ids.str.split(".").str[:2].str.join(".")


def _beetle_references(root: Path) -> dict[str, tuple[str, ...]]:
    """Every Beetle reference answer per question, best first; empty for SciEntsBank, which has one."""
    if not list(root.glob("data/all-reference-answers-*.parquet")):
        return {}
    frame = _parquet(root, "all-reference-answers")
    frame["question_id"] = _question_id(frame["id"])
    frame["rank"] = frame["standard"].map(_BEETLE_STANDARD_ORDER)
    frame = frame.sort_values(["question_id", "rank", "id"], kind="stable")
    return {
        qid: tuple(group["reference_answer"].astype(str).str.strip())
        for qid, group in frame.groupby("question_id", sort=False)
    }


def load_semeval(dataset, data_path, test_split: str, ways: int) -> pd.DataFrame:
    """SciEntsBank or Beetle: the train split plus one test split, labelled on one scheme."""
    root = _require_path(dataset, data_path)
    frames = []
    for split in (TRAIN, test_split):
        frame = _parquet(root, split)
        frame["split"] = split
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["question_id"] = _question_id(df["id"])
    references = _beetle_references(root)
    return pd.DataFrame(
        {
            "essay_id": df["id"].astype(str),
            "set_id": dataset.slug,
            "essay": df["student_answer"].astype(str).str.strip(),
            "human_score": df["label"].map(SEMEVAL_SCHEMES[ways]),
            "question_id": df["question_id"],
            "question": df["question"].astype(str).str.strip(),
            "reference_answers": [
                references.get(qid) or (str(answer).strip(),)
                for qid, answer in zip(df["question_id"], df["reference_answer"], strict=True)
            ],
            "split": df["split"],
        }
    )


def scientsbank_5way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 5)


def scientsbank_5way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 5)


def scientsbank_5way_ud(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ud", 5)


def scientsbank_3way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 3)


def scientsbank_3way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 3)


def scientsbank_3way_ud(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ud", 3)


def scientsbank_2way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 2)


def scientsbank_2way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 2)


def scientsbank_2way_ud(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ud", 2)


def beetle_5way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 5)


def beetle_5way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 5)


def beetle_3way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 3)


def beetle_3way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 3)


def beetle_2way_ua(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-ua", 2)


def beetle_2way_uq(*, dataset, data_path):
    return load_semeval(dataset, data_path, "test-uq", 2)


def mohler(*, dataset, data_path):
    """Mohler et al. (2011) open-ended answers, scored by grader 1 (the course TA) on 0-5. Exam scores were given on 0-10, so they are halved and rounded half up."""
    root = _require_path(dataset, data_path)
    df = _parquet(root, "raw-oe")
    exam = df["id"].str[:3].isin(MOHLER_EXAMS)
    on_five = df["score_grader_1"].astype(float).where(~exam, df["score_grader_1"] / 2)
    human = on_five.map(round_half_up)
    rounded = int((human != on_five).sum())
    if rounded:
        logger.info("%s: rounded %d grader-1 scores half up onto 0-5", dataset.label, rounded)
    question_id = df["id"].str.rsplit(".", n=1).str[0]
    return pd.DataFrame(
        {
            "essay_id": df["id"].astype(str),
            "set_id": dataset.slug,
            "essay": df["student_answer"].astype(str).str.replace("<br>", "\n").str.strip(),
            "human_score": human,
            "question_id": question_id,
            "question": df["question"].astype(str).str.strip(),
            "reference_answers": [(str(a).strip(),) for a in df["instructor_answer"]],
        }
    )


# Kaggle ASAP-SAS release files; checked on load so a renamed download fails with a clear message.
ASAP_SAS_TRAIN = "train.tsv"
ASAP_SAS_TEST = "public_leaderboard_rel_2.tsv"
ASAP_SAS_TEST_SCORES = "public_leaderboard_solution.csv"


def _asap_sas_file(root: Path, name: str, columns: set[str], **read) -> pd.DataFrame:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"ASAP-SAS file not found: {path}")
    frame = pd.read_csv(path, **read)
    if missing := columns - set(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def _asap_sas_question(dataset) -> tuple[str, tuple[str, ...]]:
    """One set's question and reference answer, read from its rubric's `prompt` and `reference_answer`."""
    rubric = yaml.safe_load(Path(dataset.rubric_path).read_text(encoding="utf-8")) or {}
    question = str(rubric.get("prompt") or "").strip()
    if not question:
        raise ValueError(f"{dataset.label}: rubric {dataset.rubric_path} has no prompt")
    reference = str(rubric.get("reference_answer") or "").strip()
    return question, (reference,) if reference else ()


def asap_sas(*, dataset, data_path):
    """ASAP-SAS, all ten sets; `set_id` in `datasets.yaml` keeps one. Train is scored by Score1, the public leaderboard by its released solution.

    With a `set_id`, the set's rubric supplies its question and, when the rubric has one, its
    `reference_answer`, so the model sees the official acceptable answers as the reference.
    """
    root = _require_path(dataset, data_path)
    read = {"sep": "\t", "encoding": "latin-1", "dtype": {"Id": "string"}}
    train = _asap_sas_file(root, ASAP_SAS_TRAIN, {"Id", "EssaySet", "Score1", "EssayText"}, **read)
    test = _asap_sas_file(root, ASAP_SAS_TEST, {"Id", "EssaySet", "EssayText"}, **read)
    scores = _asap_sas_file(
        root, ASAP_SAS_TEST_SCORES, {"id", "essay_score"}, dtype={"id": "string"}
    )
    test = test.merge(
        scores.rename(columns={"id": "Id", "essay_score": "Score1"})[["Id", "Score1"]],
        on="Id",
        how="left",
        validate="one_to_one",
    )
    frames = [train.assign(split=TRAIN), test.assign(split="test")]
    df = pd.concat(frames, ignore_index=True)
    frame = pd.DataFrame(
        {
            "essay_id": df["Id"].astype(str),
            "set_id": df["EssaySet"].astype(str),
            "essay": df["EssayText"].astype(str).str.strip(),
            "human_score": pd.to_numeric(df["Score1"]),
            "split": df["split"],
        }
    )
    set_id = getattr(dataset, "subset_id", None)
    if set_id is None:
        return frame
    frame = frame[frame["set_id"] == str(set_id)].reset_index(drop=True)
    question, reference = _asap_sas_question(dataset)
    return frame.assign(
        question_id=f"asap_sas_set_{set_id}",
        question=question,
        reference_answers=[reference] * len(frame),
    )
