# Evaluation

How results become metrics and paired comparisons.

```mermaid
flowchart LR
    csv["results CSV"]
    agg["criterion rows → overall<br/>via criteria_aggregation"]
    hum["overall human score<br/>from the dataset"]
    met["per dataset:<br/>NMAE · NRMSE · QWK ·<br/>Pearson · Spearman<br/>(+ custom metrics)"]
    avg["dataset-equal average row"]
    cmp["compare: paired Wilcoxon<br/>on normalized absolute error,<br/>per dataset"]
    csv --> agg --> met
    hum --> met
    met --> avg
    met --> cmp
```

`run` computes metrics automatically when `runtime.compute_metrics` is true. `metrics`,
`compare`, and `baseline` rerun the same code on CSVs already on disk. NMAE, the primary metric,
rescales each absolute error to a 0–10 scale (`× 10 / (score_max − score_min)`) and averages
them, so datasets with different scales share one reference.

`adjudication` reports how the final-agent procedures resolve a pool. It recomputes every DA
outcome from the pool's source results with the disagreement rule the procedure applies, counts
RA outcomes from the pool's reviews CSVs, and averages the reviews' completion tokens per essay
for each reviewed source. Boolean review columns (`rubric_consistency`, `evidence_grounding`,
`is_admissible`) are `1` or `0` in every CSV the framework writes or reads.

`agreement` analyses a human evaluation of justifications. Each annotation CSV holds one
annotator's `1`/`0` labels (by default `rubric_consistency` and `evidence_grounding`, the final
agent's review criteria), one row per `dataset` and `essay_id`. For two annotators it reports, per
criterion, overall percentage agreement (OPA) and Gwet's AC1, (pa − pe) / (1 − pe) with chance
agreement pe = 2π(1 − π) and π the annotators' mean positive share; AC1 stays defined when nearly
every label is positive, where Cohen's κ becomes unstable. It also reports each annotation's
positive-label share (including the optional consensus labels) and lists the items the annotators
labelled differently, which are the items a consensus round reviews. All three are given per
dataset and over all items.

---

[← Final-agent procedures](05-final-agent-procedures.md) · [Overview](README.md)
