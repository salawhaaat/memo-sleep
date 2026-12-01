# Fresh MeMo, consolidation and retrieval on changing LangGraph docs

The comparison answers 50 frozen English question instances across three archived update windows. Each of five systems uses the same frozen Qwen3-4B Executive, final answer budget and two shared tool requests where applicable. The training variants use the same pinned Qwen3-4B 4-bit base and a versioned QA ledger. The controls were run on an M1 Pro. This is the bounded follow-up to the old single-turn study.

Consolidation took **308.7 seconds** across three updates against **297.5 seconds** for fresh refits. It took **11.1 seconds longer** on this workload. It answered **12/50** correctly, fresh refits answered **6/50**, and hybrid RAG answered **21/50**. The comparison had 250 answer rows and 234 distinct graded cases, with identical candidates sharing one label.

The supervised continual control answered **13/50** and updated in **115.0 seconds**, about **2.7 times faster** than consolidation. The observed accuracy difference between the two continual methods was one answer. Consolidation offered no speed benefit over fresh refits, and adding it to the continual recipe offered no accuracy gain in this run. Hybrid RAG led overall and answered **0/8** historical questions correctly. It retrieved some signed history on every call, which did not guarantee that the supplied passage documented the older value asked for.

![Correct answers and update-stage times for the five evaluated systems.](figures/accuracy-and-update-time.png)

## Answer quality

| System | Window 1 | Window 4 | Window 7 | All | Stale answers | Correct with registry-valid citation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh MeMo | 4/16 | 1/16 | 1/18 | 6/50 | 2 | 0 |
| MeMo with consolidation | 2/16 | 4/16 | 6/18 | 12/50 | 2 | 0 |
| Continual supervised MeMo | 5/16 | 4/16 | 4/18 | 13/50 | 5 | 0 |
| Hybrid RAG | 7/16 | 5/16 | 9/18 | 21/50 | 4 | 5 |
| Executive only | 0/16 | 1/16 | 1/18 | 2/50 | 2 | 0 |

A stale label requires an explicit outdated reference. Citation counts use the frozen path/date registry.

An independent blind check agreed with the primary labels on 19 of 20 cases. The disagreement was between “stale” and “wrong” and did not affect the number of correct answers. [Crosscheck](../results/comparison/grading/crosscheck-0007.json)

### Accuracy by question type

| System | Historical | New | Rename | Stable | Stale Trap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh MeMo | 0/8 | 4/18 | 0/3 | 2/14 | 0/7 |
| MeMo with consolidation | 1/8 | 2/18 | 2/3 | 5/14 | 2/7 |
| Continual supervised MeMo | 1/8 | 6/18 | 1/3 | 3/14 | 2/7 |
| Hybrid RAG | 0/8 | 13/18 | 2/3 | 4/14 | 2/7 |
| Executive only | 0/8 | 2/18 | 0/3 | 0/14 | 0/7 |

### Paired comparisons

| Left system | Right system | Both correct | Left only | Right only | Net correct | 95% clustered bootstrap interval, pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RAG | Fresh MeMo | 2 | 19 | 4 | +15 | +10.5 to +50.0 |
| Hybrid RAG | MeMo with consolidation | 4 | 17 | 8 | +9 | -5.2 to +41.7 |
| MeMo with consolidation | Continual supervised MeMo | 4 | 8 | 9 | -1 | -18.2 to +12.2 |
| MeMo with consolidation | Fresh MeMo | 3 | 9 | 3 | +6 | -2.3 to +23.6 |

Intervals resample 30 fact IDs and keep repeated questions within a fact together. They describe question-sampling uncertainty for this one training seed.

A full second blind review and a separate 21-question holdout tested judge and sample sensitivity. [Follow-up assessment](sensitivity.md)

## Update timing

| Window | Fresh stage, s | Consolidation stage, s | Continual stage, s | Warm RAG update, s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 73.70 | 85.51 | 32.34 | 0.92 |
| 4 | 105.09 | 96.49 | 37.67 | 4.29 |
| 7 | 118.73 | 126.67 | 44.94 | 6.72 |
| Total | 297.52 | 308.67 | 114.95 | 11.93 |

Memory stage time includes loading the base, optimizer work, adapter save and reload verification. Both continual schedules share an initial fit, which is excluded here. Fresh refits train on all selected eligible rows. Consolidation uses the smaller new/replay subset and pays for a wake fit plus frozen teacher forwards and a persistent fit. The supervised control uses the same new/replay rows and persistent update budget.

RAG's warm time includes incremental embedding, two lexical index rebuilds and a local snapshot write. It excludes encoder startup, durable fsync and deployment. The incrementally updated vectors exactly matched full rebuilds at every boundary. Neither measurement represents production commit-to-answer latency.

## Scope

The ledger uses bounded, version-tagged QA grounded in the archived sources. Forty-two current questions reuse held-out wording from the original run, and eight historical questions were written for this comparison and anchored to removed diff lines. The syllabus targets known fact IDs, so the scores measure recall of taught facts under new wording and version changes. The recipe uses reference-prefix distillation into fixed-capacity adapters. The original MeMo reflection pipeline, on-policy SLEEP, Dreaming, multiple training seeds, true per-commit latency and a cross-encoder reranker are beyond this run. The hybrid baseline uses BM25, MiniLM, rank fusion, lexical reranking and signed Git history.

[Protocol](protocol.md) · [Frozen dataset](../results/comparison/data.json) · [Scores and paired receipts](../results/comparison/summary.json) · [RAG timing receipts](../results/comparison/rag-publication-timings.json)
