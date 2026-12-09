# Architecture decisions and failure analysis

## 1. Invariants and pipeline

```text
trusted principal + scope → current visible corpus → index / typed graph
                                          ↑
question → explicit session referent → retrieve / expand → pack ≤ budget
                          ┌── bounded follow-up lookup based on evidence ┘
                          └───────────────→ read → answer + source IDs, or abstain
```

Filter authorization and document validity **before** indexing, candidate retrieval, graph construction, or prompt assembly. Sentence IDs are stable across chunking choices. A document revision affects the corpus hash; in a real index the provenance ID should also carry a source revision, exact byte/token range, effective date and ACL epoch. The deterministic reader parses only a declared question grammar and controlled fact sentences. The optional generator can take free-text questions on the one-shot paths, but the schema-driven graph and adaptive planner aren't unrestricted.

Use complete evidence coverage, grounded exact match, bad answers on negative/conflict examples, selected-context size, search rounds and latency separately. Coverage cannot tell whether a model used the right evidence, and a valid citation may not entail a claim. This lab scores coverage and exact citations separately from answer text. “No gold” cases are excluded from coverage's denominator.

## 2. Strategy selection

| Evidence shape / constraint | Starting design | Escalation or reason not to |
|---|---|---|
| Small, bounded, mostly relevant dossier; reconciliation or exhaustive reading | Use the whole authorized dossier, reserving room for instructions and answer | Don't silently truncate. Check evidence-position sensitivity and competing versions. If coverage is the goal, dropping most documents can be worse than extra prompt cost. |
| Large corpus, evidence concentrated in a few passages | One-shot hybrid search, then rerank a small candidate pool | BM25 handles exact identifiers; embeddings can recover paraphrases; reciprocal rank fusion avoids assuming comparable score scales. Measure each one. A reranker can't recover a missed candidate. |
| Short question, evidence scattered across predictable relationships | Typed graph traversal with source-backed edges and a bounded frontier | Tax for extraction, entity resolution, refresh and ACL propagation. Ambiguous links, missing edges and high-degree entities can erase gains. Keep lexical fallback; test missing edges and stale merges. |
| Next retrieval target depends on an intermediate answer | Capped adaptive lookup with trace and abstention | Expect sequential latency, error propagation, recursive cost and possible query drift. Stop at sufficient evidence or round/time cap. Don't pay this cost for routine single-hop questions. |
| Broad “what themes recur everywhere?” query | Consider graph community summaries or hierarchical map/reduce | This lab's typed local graph does **not** implement community detection or global summaries. Measure coverage/diversity and citation faithfulness of summaries, not just point-answer accuracy. |

The default comparison fixes chunking, k=3 and a 65-unit evidence cap, except the explicitly uncapped reference. Graph and direct retrieval can fit fewer units than the cap. The wider arm changes two parameters together (k=8, cap=150), so it doesn't identify which change caused the direct-question gains. The graph path uses local source-derived relationships; adaptive is a deterministic **agentic retrieval loop**, not an LLM agent: it follows a question plan, observes intermediate values, conditions later lookups on those values and has a hard round limit. It exposes no general-purpose tools.

Implementation note: the current small graph is rebuilt from the eligible sentences per call; zero measured **search** calls is not zero graph work. An indexed production graph shifts that work into ingestion/refresh and incurs storage and maintenance costs. BM25 and exact dense scan run on small in-memory per-scope indexes; no ANN performance claim. The single-shot reranker uses joint query/passage lexical features; the production upgrade could be a trained cross-encoder or late interaction, evaluated with a fixed candidate pool and its added latency.

## 3. Context engineering

- **Chunking.** Sentence windows give precise citations but lose headings, tables, co-reference and cross-sentence qualifications. Overlapping windows duplicate evidence. Whole documents retain context but can crowd out other sources. Test parent-child retrieval for questions that need both a precise hit and nearby exceptions.
- **Compaction.** Extractive, provenance-preserving packing selects whole sentences, orders within each group by query overlap and deduplicates overlapping source spans. It doesn't merge distinct sources with identical wording. Whole-chunk packing can omit a useful oversized chunk; extractive packing can drop a less lexical qualifier. In production, preserve supersession, exceptions, dates and competing evidence as required fields; reserve the tokenizer's answer and instruction budget before evidence packing. For conversational history, compact old turns into a typed record of decisions, open questions and references; preserve recent verbatim turns and test recall after multiple truncation cycles.
- **Caching.** Bounded TTL/LRU caches ranked chunk IDs, keyed by corpus revision, authorized tenant/scope, chunker, normalized query, method and k. It isn't a semantic cache and caches neither answers nor private cross-session state. In a deployed service add model/config and authorization epochs, policy rechecks on reads, and invalidation on deletion. Prefer exact reuse for policy-sensitive queries; semantic reuse can cross versions or misread exceptions. Model-side prefix/KV caching is different: stable system and trusted fixed prefixes may be useful, but caching does not increase the actual context window, and cross-tenant reuse must not bypass isolation.
- **Memory.** Explicit tenant/session-scoped referent with TTL and deletion; used only to rewrite “it,” never as citation, policy or durable fact. Don't auto-promote a retrieved claim into memory. For durable memory use consent, retention, provenance, revision and expiry, with a way to inspect/delete entries; reretrieve source facts after an update.
- **Long context position.** A wider window does not guarantee effective attention. Compare prefix and full-context baselines; then run start/middle/end with identical evidence and distractors on the same model. Keep the experiment's oracle knowledge out of routing. Benchmark dense versus scattered evidence separately, at several corpus sizes and context budgets; log actual token counts and check backend truncation.

## 4. Failure cases to take to production review

| Probe | Observed here / next action |
|---|---|
| Paraphrase at k=3 | Neither lexical BM25 nor corpus-only LSA recovers either backoff query. Add encoder and larger held-out paraphrase slice before tuning. |
| One-shot top-k misses bridge | Wider arm scores 8/8 direct but 0/6 distributed. Test a targeted second retrieval rather than only adding tokens. |
| Conflicting current policies | Top-k=1 adaptive misses a conflicting bulletin; no reader can reject an unseen conflict. Retrieve policy records or evidence by entity and effective date, and test that all current revisions are visible. |
| Graph traversal cap | Two-node cap misses the endpoint on a three-hop path. Track edge coverage and cost; avoid expanding hubs without a budget or filters. |
| Scope or version changes | Filtering precedes retrieval; cache keys split scopes and revisions. The CLI flags aren't an authentication mechanism. |
| Injection in evidence / unsupported claim | Included an instruction-like document; deterministic reader treats it as data. The optional LLM only has citation-membership checks, not entailment or injection resistance. For production, isolate untrusted content, keep tools off by default, attack-test the generator, and validate claims or abstain. |
| Unseen aliases and evolving documents | The corpus and rules were authored together; frozen held-out natural questions, corrupted links, OCR/tables, ACL changes and real model runs are next. |

References: [Cormack et al., Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114); [Edge et al., From Local to Global](https://arxiv.org/abs/2404.16130); [Liu et al., Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/).
