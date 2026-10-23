"""Split-aware sampling for short-answer corpora, named in `sampling.yaml` as `extensions.sampling:<function>`.

Calibration examples come from the train split and evaluation answers from the test split, so no
official test answer is ever a few-shot example; a corpus without splits falls back to holding a
capped share of each question's answers out for calibration.
"""

from __future__ import annotations

import hashlib
import math
import random

import pandas as pd

from abaes_eval_fwk.experiment.setup.sample.data_sampler import stratified_quantile_rank_sample

TRAIN = "train"
# Without a train split, a (question, score) cell gives at most this share to calibration, the
# same 25/75 split the built-in stratified pool keeps.
_MAX_CALIBRATION_FRACTION = 0.25


def _rng(label: str, cell: tuple, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{label}|{cell}".encode()).hexdigest()[:12]
    return random.Random(int(digest, 16))  # nosec: deterministic seeding, not cryptographic


def per_question_calibration(dataset, df_full: pd.DataFrame, rubric) -> pd.DataFrame:
    """Draw up to `calibration_per_score` calibration answers per (question, score) cell. With a `split` column only train answers are drawn, all of a cell's when it has few."""
    has_split = "split" in df_full.columns
    candidates = df_full[df_full["split"] == TRAIN] if has_split else df_full
    keys = [c for c in ("question_id", "human_score") if c in candidates.columns]
    picked = []
    for cell, group in candidates.groupby(keys, sort=True):
        group = group.sort_values("essay_id", kind="stable")
        n = min(dataset.calibration_per_score, len(group))
        if not has_split:
            n = min(n, math.floor(len(group) * _MAX_CALIBRATION_FRACTION))
            if n == 0 and len(group) >= 2:
                n = 1
        cell_key = cell if isinstance(cell, tuple) else (cell,)
        rng = _rng(dataset.label, cell_key, dataset.seed)
        picked.append(group.loc[rng.sample(list(group.index), n)])
    frame = (pd.concat(picked) if picked else df_full.iloc[:0]).sort_values(
        ["human_score", "essay_id"], kind="stable"
    )
    pool = pd.DataFrame(
        {
            "rubric_id": dataset.label,
            "essay_id": frame["essay_id"].astype(str),
            "human_score": frame["human_score"],
        }
    ).reset_index(drop=True)
    for criterion in rubric.criteria:
        pool[criterion.name] = (
            frame[criterion.name].to_numpy() if criterion.name in frame.columns else pd.NA
        )
    return pool


def evaluation_split_sample(df: pd.DataFrame, n_per_set: int, **kwargs) -> pd.DataFrame:
    """Sample evaluation answers from the test split with the built-in quantile-rank rule. A `sample_size` at least the split's size grades all of it."""
    if "split" in df.columns:
        df = df[df["split"] != TRAIN]
    return stratified_quantile_rank_sample(df, n_per_set=n_per_set, **kwargs)
