# How sensitive is the MeMo comparison to the judge and question mix?

The original comparison scored 50 English questions over 30 facts. We repeated the grading on all 234 distinct saved question-and-answer cases, then checked how the ranking responds to changes in question mix. The repeat graders saw the same blinded rubric, questions, references and answers. They had no access to the systems or first-round grades. Original scores remain frozen. [Original comparison](results.md)

## A second blind review of the same answers

| System | Original correct / 50 | Repeat correct / 50 |
| --- | ---: | ---: |
| Hybrid RAG | 21 | 24 |
| MeMo with consolidation | 12 | 13 |
| Continual supervised MeMo with replay | 13 | 12 |
| Fresh MeMo | 6 | 4 |
| Executive only | 2 | 2 |

The reviews agreed on **225/234 (96.2%)** of unique cases when the outcome was correct versus incorrect, and on **220/234 (94.0%)** across correct, stale and wrong. Nine cases changed correctness. RAG remains first and the order of consolidation and supervised replay reverses.

To check the effect of the disputed labels, we let each unique case take either of the two observed judgments and kept its label consistent wherever the same case appeared. On this panel, RAG stays **8 to 12 correct answers ahead** of consolidation and **7 to 13 ahead** of supervised replay. The consolidation-minus-replay difference can range from **−2 to +2**. These ranges describe sensitivity to the observed disagreements. They do not estimate uncertainty from other datasets or unknown judging errors. [Cross-judge calculations](../results/comparison/grading/sensitivity-summary.json)

## What changes when the question mix changes?

RAG remains ahead when each of the 30 facts gets equal weight, when question types get equal weight, and when any one of the three update windows is dropped. Its largest advantage comes from new facts. Across 18 new-fact questions, RAG scored **13/18 and 14/18** under the two reviews, versus **2/18 and 3/18** for consolidation. On the remaining 32 questions, the corresponding totals are **8/32 vs. 10/32** and **10/32 vs. 10/32**. Historical answers remain a weakness for every system. RAG scored **0/8** in both reviews.

The original sample deliberately sets quotas by question type and prioritizes those fact IDs in the shared training ledger. Its overall score describes this mix and tests new wording of taught facts. Workloads with more historical or unchanged questions can produce a different order.

## A separate set of question facts

We selected every other archived evaluation row whose fact was active in the training ledger at that window and whose fact ID did not appear anywhere in the original panel. We excluded reused question IDs and exact normalized question wording found in the original test or the corresponding training set. The resulting panel has **21 questions across 17 distinct fact IDs**. It includes 15 new-fact, 3 stable and 3 stale-trap questions. No rename or historical question qualified under this rule.

The frozen adapters and Executive settings were reused. This comparison changes the question set while keeping the original grading workflow. It tests a different set of previously taught facts in the same corpus. [Selection and checkpoint receipts](../results/sampling-audit/selection.json)

| System | All 21 | After excluding two flagged questions |
| --- | ---: | ---: |
| Hybrid RAG | **15/21** | **14/19** |
| MeMo with consolidation | 6/21 | 6/19 |
| Continual supervised MeMo with replay | 5/21 | 5/19 |
| Fresh MeMo | 3/21 | 3/19 |
| Executive only | 5/21 | 5/19 |

Before grading, a source audit flagged two references. The checkpointer question omits the programming language, and the source supports both a Python and a JavaScript answer. A workflows question expects a recipe from a deleted page. The removal establishes an attribution problem and does not establish that the recipe itself is incorrect. We kept the scores for all 21 questions and also counted the 19 remaining questions. [Source audit](../results/sampling-audit/reference-audit.json)

Seven of the 21 questions come from the same documentation page. RAG still leads when weighting all 11 source pages equally, at **63.9%** versus **27.3%** for consolidation and **24.0%** for supervised replay. Weighting facts equally also keeps RAG first and switches the order of consolidation and replay on this second set. The second set contains mostly new-fact questions, the category on which RAG did best in the original comparison. It adds no historical coverage. [Holdout scores and weighting checks](../results/sampling-audit/assessment-summary.json)

The overall RAG lead survives the two observed judging methods and the second panel. Its advantage is strongest for new facts. On the original panel with new facts removed, it ties or trails consolidation. The data do not establish an accuracy advantage from adding consolidation to supervised replay. Their order changes under judges and weighting, while replay remains faster in the measured training run.
