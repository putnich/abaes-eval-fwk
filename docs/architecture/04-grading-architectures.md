# Grading architectures

What `architecture` changes: how many jobs and model calls an essay becomes, and how agents call the model.

`architecture` selects which node the per-essay LangGraph workflow runs. Each graph is a single
node; what differs is what that node does and how many jobs a submission fans out into.

```mermaid
flowchart LR
    subgraph H["holistic"]
        h1["1 job per essay"] --> h2["HolisticGradingAgent<br/>whole rubric, one call"] --> h3["overall score"]
    end
    subgraph C["criterion_specialized"]
        c1["1 job per essay × criterion"] --> c2["SpecialistAgent<br/>one criterion only,<br/>independent call"] --> c3["criterion scores"]
        c3 --> c4["criteria_aggregation<br/>mean · sum · weighted · callable"] --> c5["overall score"]
    end
    subgraph D["decomposed_holistic"]
        d1["1 job per essay"] --> d2["DecomposedGradingAgent<br/>holistic agent, every criterion<br/>in one call"] --> d3["per-criterion scores"]
    end
    subgraph F["final_agent"]
        f1["1 job per essay"] --> f2["final agent over prior<br/>candidate assessments"] --> f3["adjudicated score"]
    end
    subgraph N["non_grading"]
        n1["1 job per source assessment"] --> n2["ReviewFinalAgent<br/>admissible or not"] --> n3["review verdict, no score"]
    end
```

| Architecture | Procedure | Model calls per essay | Needs prior results |
|---|---|---|---|
| `holistic` | `none` | 1 (+ retries) | no |
| `criterion_specialized` | `none` | one per criterion, each in its own conversation | no |
| `decomposed_holistic` | `none` | 1 (every criterion in the one call) | no |
| `final_agent` | `pool_average` | 0 | ≥ 2 candidate files |
| `final_agent` | `disagreement` | 0 or 1 per item (justification only, on agreement) | ≥ 2 candidates + the final model's independent run |
| `final_agent` | `review_based` | one review per candidate per item (cacheable) + 0 or 1 per item | ≥ 2 candidates + independent run |
| `non_grading` | `review` | one per source assessment | exactly 1 source file |

For final agents, an item is the essay when the candidates are holistic, or one criterion when
they're per-criterion (specialist or decomposed runs); criterion candidates add one synthesis
turn per essay.

Specialists never see the other criteria, so one criterion's judgment can't anchor another's.
Every architecture is evaluated against the dataset's overall human score. A specialist run
keeps its criterion scores per row, combined with the rubric's `criteria_aggregation`.

`decomposed_holistic` is the holistic agent given a decomposed rubric: the same one job and one call per
essay, but the prompt presents every criterion and the model scores each in turn — justifying
before scoring, assigning no overall score. It returns exactly those judgments — one
`LLMAssessment` per criterion, each tagged with its criterion — so a decomposed run writes
the same per-criterion rows as a specialist run, and combining them is downstream's job:
evaluation applies the rubric's `criteria_aggregation` to them as it does to specialist
scores, and a final-agent run can adjudicate over a decomposed run as a candidate source.
Read together, `decomposed_holistic` vs.
`holistic` (RQ2_rd) isolates decomposition-plus-aggregation, the specialists vs. `holistic`
(RQ2) bundle it with isolation, and specialists vs. `decomposed_holistic` isolates isolation itself.

All agents share `BaseAgent`. It renders the template from `prompts`, binds the structured-output
schema, retries up to `runtime.max_attempts`, records tokens and timing, and optionally logs the
conversation. A response cut off at the token limit counts as a retryable failure, not a parse.
If the context window overflows, the call fails, unless `runtime.context_overflow:
truncate_examples` allows retrying with each example cut to 80%, 60%, 40%, then 20% of its
length.

---

[← Samples, calibration, and retrieval](03-setup-and-retrieval.md) · [Overview](README.md) · [Final-agent procedures →](05-final-agent-procedures.md)
