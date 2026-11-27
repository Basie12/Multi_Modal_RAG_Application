# Evaluation

How quality is measured and gated: the golden set, the metrics, the full results, and how the abstention threshold was calibrated.

## Results

Golden set: 53 questions (45 answerable, 8 unanswerable). Relevance is judged
by label + page. Measured on `main` `cdafa16`, in memory, generation on Bedrock
`claude-sonnet-4-6`.

### Retrieval

| Config | Recall@5 | Recall@20 | nDCG@5 | MRR | Hit@1 | p50 latency |
|---|---|---|---|---|---|---|
| Hybrid (dense + sparse, RRF) | 0.789 | 0.967 | 0.660 | 0.648 | 0.489 | ~30 ms |
| Hybrid + rerank, 20 candidates (default) | **0.933** | **0.967** | **0.826** | **0.801** | **0.667** | ~1.3 s GPU · ~9 s CPU |
| Hybrid + rerank, 50 candidates | 0.944 | 0.967 | 0.832 | 0.808 | 0.667 | ~5 s GPU · ~21 s CPU |

| Slice (hybrid + rerank) | Recall@5 | Hit@1 |
|---|---|---|
| Keytruda (14) | 0.929 | 0.571 |
| Eliquis (16) | 0.969 | 0.688 |
| Xarelto (15) | 0.933 | 0.733 |
| Text questions (31) | 0.919 | 0.710 |
| Table questions (12) | 1.000 | 0.667 |
| Figure questions (2) | 1.000 | 0.000 |

### Answers

| Metric | Value | Meaning |
|---|---|---|
| Numeric exactness | **1.000** | Share of expected doses, rates and ratios the answer states exactly (35 answers) |
| Citation coverage | 0.896 | Share of factual claims carrying a valid citation |
| Correct abstention | 0.875 (7/8) | Unanswerable questions refused (threshold or model) |
| False-answer rate | 0.125 (1/8) | Unanswerable questions answered anyway |
| Missed-answer rate | 0.022 (1/45) | Answerable questions refused |
| Latency p50 / p95 | ~7.5 s / ~16 s | Retrieval + generation with 50 candidates, reranker on the Mac's GPU |

- **Reranking is worth +0.14 Recall@5 and +0.18 Hit@1.** The cross-encoder
  costs ~0.45 s per candidate on a CPU-only server (~0.1 s on an Apple GPU), so
  `RERANK_TOP_N` is the latency knob: 20 candidates keep Hit@1, the abstention
  threshold and the refusals of 50 (Recall@5 0.933 vs 0.944) at 2.5x the speed.
  The answer metrics below were measured with 50.
- **Bedrock's managed rerankers** were measured too: Cohere Rerank 3.5 scored
  better (Hit@1 0.778, 6/8 unanswerable refused by the threshold) in 0.55 s, but
  on-demand use is capped at 3 requests per minute per account, which rules it
  out even for a demo's eval runs.
- **Every expected number was stated exactly** in the 35 answers that had one:
  doses, rates, hazard ratios and their confidence intervals.
- **The missed answer is not a refusal**: the Bedrock call for `keytruda_04`
  failed during the run, and a failed generation is reported as an abstention.
- **One false answer**: `none_08`, a patient-specific question, is declined as
  medical advice but answered with cited label facts (see
  [Known issues](architecture.md#known-issues)). The model refused the other unanswerable
  questions that got past the threshold. (Answers from that run re-scored with
  the current citation check, which recognises an uncited "The sources cannot
  answer this question" as a refusal.)
- **Hit@1 misses** are mostly answers printed in several places where the
  reranker prefers a neighbouring passage first (Recall@5 is still 0.944). The
  two figure questions rank their figure 2nd and 3rd, behind text that mentions
  it, but the figure is in the context and both answers are right: 145
  ipilimumab patients at risk at 12 months, read from Keytruda Figure 1, and
  rifampin from Eliquis Figure 2.
- **Coverage below 0.8** on ten answers that leave a statement uncited (a
  quoted label sentence, or a list cited only on its closing line).

### Abstention

`RetrievalService` refuses without calling the model when the best rerank score
(the cross-encoder's probability that a passage answers the question) is below
`ABSTAIN_THRESHOLD`. It is calibrated, not guessed (`python -m
evaluation.runner calibrate`, notebook §11): **the highest threshold that never
refuses an answerable question whose evidence reached the model's context**,
because a refusal at this stage discards evidence the model already had.

| Group | Top rerank score |
|---|---|
| Unanswerable (8) | 0.13 · 0.41 · 0.53 · 0.55 · 0.75 · 0.78 · ≥ 0.9 (2) |
| Answerable, evidence retrieved (45) | lowest 0.69 (`eliquis_10`, tablet identification) and 0.81 (`keytruda_12`, contraindications); most above 0.9 |

The score separates the groups well (AUC 0.96). Thresholds compared:

| Threshold | Unanswerable caught | Answerable refused (evidence in context) |
|---|---|---|
| 0.50 | 2 / 8 | 0 |
| 0.55 – 0.65 | 4 / 8 | 0 |
| **0.62 (current)** | **4 / 8** | **0** |
| 0.70 | 4 / 8 | 1 |
| 0.80 | 6 / 8 | 1 |

At 0.62 the threshold refuses grapefruit, the price, the dabigatran comparison
and the reversal agents before the model is called. The other four (a made-up
trial, an indication no label has, heparin-induced thrombocytopenia, a
patient-specific question) score like real answers because the labels discuss
those topics; refusing them is the model's job, and the citation check reports
such a refusal as an abstention.

Recalibrate whenever the corpus, the reranker or `CONTEXT_TOP_K` changes.

## Evaluation

### The golden set

`evaluation/golden_set.jsonl`, one JSON object per line:

```json
{"id": "eliquis_12", "question": "In ARISTOTLE, what were the major bleeding rates and hazard ratio for ELIQUIS versus warfarin?",
 "expected_source": {"document_id": "eliquis", "pages": [12]},
 "expected_answer": "Major bleeding: 327 (2.13 per 100 patient-years) with ELIQUIS vs 462 (3.09) with warfarin; HR 0.69 (95% CI 0.60, 0.80), p<0.0001.",
 "content_type": "table", "difficulty": "medium", "unanswerable": false,
 "evidence": ["Table 2: Bleeding Events in Patients with Nonvalvular Atrial Fibrillation", "327 (2.13)"],
 "expected_numbers": ["327", "2.13", "462", "3.09", "0.69"]}
```

- **53 questions**: 16 Eliquis, 15 Xarelto, 14 Keytruda answerable (text,
  12 tables, 2 figures) and 8 unanswerable — a price, off-label use, grapefruit,
  a head-to-head trial no label reports, a made-up trial, reversal agents, a
  disease no label covers, and a patient-specific question.
- **Verified**: each answerable item lists exact evidence quotes, and its pages
  are where those quotes are printed. `python -m evaluation.golden_check
  evaluation/golden_set.jsonl data/fda/pdf` checks every quote is on an expected
  page; a test runs it in CI. Where a label prints the answer in several places
  (Highlights and body, How Supplied), every such page is listed.
- **Numbers**: `expected_numbers` lists what an answer must state; a test checks
  each `expected_answer` states its own.

### Metrics

| Metric | Meaning |
|---|---|
| Recall@k | Share of relevant pages found in the top k |
| nDCG@5 | Ranking quality of the top 5, each relevant page credited once |
| MRR / Hit@1 | 1 / rank of the first relevant hit; top result relevant |
| Correct abstention / false-answer rate | Unanswerable questions refused / answered (threshold refusals only in retrieval-only runs) |
| Missed-answer rate | Answerable questions refused |
| Citation coverage | Share of factual claims carrying a valid citation (needs generation) |
| Numeric exactness | Share of `expected_numbers` stated exactly: compared by value ("0.90" = "0.9"), never inside another number, with the unit after it, ranges whole (needs generation) |

### The CI gate

`python -m evaluation.gate` parses the three labels, indexes them in an
in-memory Qdrant, runs the golden set through **hybrid retrieval** (no reranker,
no LLM) and compares Recall@5, Recall@20, nDCG@5, MRR and Hit@1 with
`evaluation/baseline.json`. A drop of more than 0.02 fails. CI runs it on every
pull request (about 3 minutes; free). It covers what changes most — parsing,
tables, chunking, embedding, fusion. After an intended change, refresh the
baseline with `python -m evaluation.gate --update-baseline` and commit it with
the change.

### Running it

`run` evaluates against an existing index, so ingest first (`python
run_demo.py` writes `./data/qdrant`):

```bash
# retrieval only, free
python -m evaluation.runner run --config-id hybrid --qdrant-path ./data/qdrant --retrieval-only --no-rerank
python -m evaluation.runner run --config-id hybrid_rerank --qdrant-path ./data/qdrant --retrieval-only

# full run with generation: ~50 LLM calls, about $0.30 on Bedrock Sonnet
python -m evaluation.runner run --config-id bedrock_full --qdrant-path ./data/qdrant

# compare saved runs
python -m evaluation.runner compare evaluation/results/hybrid_*.json evaluation/results/hybrid_rerank_*.json

# recompute ABSTAIN_THRESHOLD (needs sentence-transformers, ~5 min)
python -m evaluation.runner calibrate --qdrant-path ./data/qdrant
```

Omit `--qdrant-path` to use the Qdrant server at `QDRANT_URL` (the Docker
stack). Results go to `evaluation/results/` (git-ignored) with the config and
the golden set's content hash, so runs on different golden-set versions are
never compared silently.
