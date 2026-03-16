# Known Limitations

This library is a reference implementation of the OS-Paged Context Engine pattern. It is designed to be clear and composable, not production-hardened out of the box. These are the known gaps.

## Confidence Evaluator

The commit gate (`engine.commit(trace_id, confidence)`) accepts a confidence score but **does not compute one**. The caller must supply it. LLM self-evaluation is poorly calibrated — a confidently hallucinating model will report high confidence. You need an external evaluator: a separate model, rule-based checks, or human review. See [ARCHITECTURE.md](ARCHITECTURE.md#confidence-calibration) for recommended approaches.

## Tier 2 Summarization

The graceful degradation stack's Tier 2 ("Summarised") currently truncates artefact content to the first 500 characters. This is **not actual summarization**. For production, pre-compute summaries at write time and store them on the `Artefact.summary` field. The fallback stack will swap full content for the summary with zero latency cost. See [ARCHITECTURE.md](ARCHITECTURE.md#pre-computed-summaries).

## Token Counting

Uses `len(text) // 4` as a heuristic (~4 characters per token for English). This drifts for:
- Code: ~3 chars/token
- Multilingual text: ~2-3 chars/token
- Structured data (JSON, YAML): variable

For production, replace with `tiktoken` (OpenAI models) or the appropriate tokeniser for your model. Pass a custom `token_fn` to `ContextEngine`.

## Long-Term Store

`PagedStore._long_term` is an in-memory Python dict. No persistence, no concurrency safety, no encryption. For production, replace with SQLite (single-process), PostgreSQL (multi-tenant), or a vector database.

## No Distributed Support

Single-process only. No distributed locking, no shared state across workers. If you run multiple agent instances that share a context store, you need external coordination (Redis locks, database transactions, etc.).

## No Encryption at Rest

Artefacts are stored in plaintext. For PII, healthcare data, or any compliance-sensitive context, add encryption at the storage layer before deploying.

## Semantic Scoring Fallback

If no `semantic_fn` is provided to `ContextEngine`, the semantic score defaults to 0.5 (neutral) for all artefacts. This means triage falls back to R+P scoring only. Plug in an embedding function (OpenAI, Sentence Transformers, etc.) for full three-signal triage.
