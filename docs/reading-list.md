# Reading list

Found 2026-11-28. Summaries come from search snippets, not full reads. Verify before citing.

## Read first (closest to this project)

| Paper | Why it matters |
|---|---|
| [Keeping Code-Aware LLMs Fresh: Full Refresh, In-Context Deltas, and Incremental Fine-Tuning](https://arxiv.org/abs/2511.14022) | Nearly our exact setup: a changing codebase, comparing retrieval of deltas vs incremental LoRA. Check what it leaves open. |
| [Route to Remember: Adaptive Memory Selection for LLM Agents](https://arxiv.org/abs/2611.05636) | Per-user LoRA via self-distillation vs text store. Finds weights forget with age, retrieval does not. Suggests hybrid: recurring knowledge in weights, recent facts in text. |
| [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) (ICML 2026, [code](https://github.com/arunv3rma/MeMo)) | The tool we would test. Frozen LLM queries a small trained memory model. |
| [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) (Behrouz, Hashemi, Mirrokni), [blog](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) | The sleep idea: consolidation plus dreaming. |
| [Is Grep All You Need? How Agent Harnesses Reshape Agentic Search](https://arxiv.org/abs/2605.15184) (PwC) | Claude Code and Codex with grep vs vector search. Grep mostly wins. |

## Related codebases cloned for comparison

| Repository | Why it is relevant | What its published README/results say | Local copy |
|---|---|---|---|
| [sleeping-llm](https://github.com/vbario/sleeping-llm) | MEMIT wake-time weight edits, null-space maintenance and LoRA sleep consolidation; closest alternative mechanism found. | Reports 0.60 recall for 15 facts on a 3B Mac setup and higher recall on larger models/hardware. Different models/tasks and self-reported results, so not an apples-to-apples win over MeMo or this project. | `third_party/sleeping-llm` |
| [sleep-inspired-llm](https://github.com/akshita270/sleep-inspired-llm) | Same Qwen3-4B + MLX stack, with sequential LoRA, replay and a promotion gate. | Its README reports that replay improves retained facts but general knowledge still erodes; its limitations disclose single-seed, small fictional fact groups and no passing adapter gate. Strong direct comparator, not evidence that it is better. | `third_party/sleep-inspired-llm` |
| [llm-sleep](https://github.com/everrete/llm-sleep) | Most detailed unofficial implementation of the SLEEP paper, including generalized-JSD knowledge seeding and dreaming. | Its own results report no sleep advantage on CLINC150 and noisy/low-floor results on SQuAD; use it to inspect implementation decisions, not as proof that SLEEP wins. | `third_party/llm-sleep` |

These clones are shallow and for read-only research. GitHub reports no license metadata and none has a `LICENSE` file; do not copy code into this project unless licensing is clarified.

## Grep vs embeddings / RAG

- [Embeddings vs. Grep: Rethinking the Dense Advantage in Code Search](https://arxiv.org/abs/2611.20455). Generate-then-grep matches dense retrieval on code.
- [Beyond Semantic Similarity: Direct Corpus Interaction](https://arxiv.org/abs/2605.05242). Read+grep agent 61% vs embedding retriever 45% on BrowseComp-Plus.
- [Rethinking Agentic RAG: LLM-Driven Logical Retrieval Beyond Embeddings](https://arxiv.org/abs/2605.27123)
- [Let Agents Design How They Search](https://arxiv.org/abs/2610.29250)
- [Beyond Top-K: Interpretable Agentic Operations](https://arxiv.org/abs/2608.06305)
- [RepoCoder](https://arxiv.org/abs/2303.12570). Classic repo-level iterative retrieval baseline.

## Fine-tuning vs RAG (knowledge injection)

- [Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/abs/2312.05934) (Ovadia et al.). RAG beats unsupervised FT on new facts. Paraphrased variations of a fact help FT.
- [Fine-Tuning vs. RAG for Multi-Hop QA with Novel Knowledge](https://arxiv.org/abs/2601.07054)
- [RAG vs fine-tuning, industrial code study](https://arxiv.org/abs/2505.15179). RAG more accurate, the two combine well.
- [FT vs RAG on enterprise repos](https://arxiv.org/abs/2602.05780). FT on semantic scopes beats RAG for completion.
- [KANT: Key-Augmented Neural Triggers](https://arxiv.org/abs/2508.03340). Internalized knowledge cuts tokens and latency (author claims).

## Weights as memory (context distillation, parametric agents)

- [Scaling Self-Evolving Agents via Parametric Memory (TMEM)](https://arxiv.org/abs/2606.04536). Online LoRA updates when context fills.
- [Context Distillation as Latent Memory Management](https://arxiv.org/abs/2605.28889). One adapter per context. Still trails in-context under oracle.
- [ThinkSwitch](https://arxiv.org/abs/2606.01080). Context distillation with LoRA plus weight interpolation.

## Forgetting and knowledge updates

- [WikiBigEdit](https://arxiv.org/abs/2503.05683). Real Wikidata edits over time. Continual LoRA plus adapter merging holds up. Good model for our eval design.
- [ForgetBench](https://arxiv.org/abs/2607.26455). Forgetting curves over sequential edits.
- [KnowledgeSmith](https://arxiv.org/abs/2510.02392). LoRA unstable on new facts, drifts on unrelated ones.
- [CoRSA](https://arxiv.org/abs/2602.03696). Standard LoRA forgets 55% in one temporal update setting.

## Surveys

- [Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers](https://arxiv.org/abs/2603.07670)
- [A Survey of Agent Memory in the Second Half](https://arxiv.org/abs/2602.06052)
- [From Storage to Experience](https://arxiv.org/abs/2605.06716)
- [Memory for Large Language Models](https://arxiv.org/abs/2607.25380)

## claude-mem

No paper or official benchmark. Third-party reports of overhead range from about 5k tokens per session to 5.2k per request ([HackerNoon](https://hackernoon.com/claude-mem-tested-perfect-recall-but-at-a-cost-of-5200-tokens-per-request), [comparison](https://glama.ai/mcp/servers/@Vvkmnn/claude-historian/blob/5523c7a4febebd9cb3e54990eb6bc693ee206aa5/COMPARISON.md)). A with/without measurement of our own would be a small contribution.

## Harness engineering (DAIR collection)

Source: [academy.dair.ai harness-engineering](https://academy.dair.ai/papers/collections/harness-engineering). 21 papers. Most relevant here:

- [Continual Harness](https://arxiv.org/abs/2605.09998). Keeps memory, skills and prompts across runs and updates weights from recent experience. Closest prior art to a sleep loop. Read first.
- [Meta-Harness](https://arxiv.org/abs/2603.28052). An agent rewrites retrieval and memory code around a fixed model.
- [Voyager](https://arxiv.org/abs/2305.16291). Skill library as procedural long-term memory.
- [Reflexion](https://arxiv.org/abs/2303.11366). Written reflections from failures. Text version of "learn from errors".
- [MemGPT](https://arxiv.org/abs/2310.08560). Short-term vs long-term memory paging in context.
- [Recursive Language Models](https://arxiv.org/abs/2512.24601). LLM calls over slices of a too-big corpus.
- [Prime Agent](https://arxiv.org/abs/2608.23552). Continual refinement of prompts and skills, same weights.
- [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499). Task-length metric.

## RAG strategies (Cole Medin video, Nov 2025)

Reranking, agentic/hybrid search, knowledge graphs, contextual retrieval, query expansion, multi-query, context-aware chunking, late chunking, hierarchical metadata, self-reflective RAG, fine-tuned embeddings.
