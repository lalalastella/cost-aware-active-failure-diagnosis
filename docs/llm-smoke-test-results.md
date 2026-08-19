# Local LLM and RAG Smoke-Test Report

## Technical summary

The repaired local path now runs one frozen Ollama model in two conditions:
instruction-only and the same model plus training-only TF-IDF retrieval. No model
is trained or fine-tuned. Both `qwen3.5:9b` and the lower-memory `qwen3.5:2b`
completed the final strict smoke test with zero provider, JSON, schema, or evidence
validation errors.

On eight clean held-out scenarios (one per root-cause label), 9B + RAG classified
6/8 correctly versus 5/8 without RAG. The 2B model classified 3/8 in both
conditions. This establishes local executability and suggests that model capacity
matters; it does not establish a statistically reliable RAG gain.

## Final like-for-like results

All four rows use fold 0, seed 175, temperature 0, thinking disabled, RAG k=3,
4096 context tokens, a 512-token generation ceiling, and the same eight clean test
scenarios.

| Frozen model | Condition | Accuracy | Macro F1 | Top-3 recall | Brier | Mean latency/call | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3.5:9b | Instruction only | 0.625 | 0.625 | 0.750 | 0.604 | 1.97 s | 0 / 8 |
| qwen3.5:9b | + RAG | 0.750 | 0.708 | 0.875 | 0.371 | 2.01 s | 0 / 8 |
| qwen3.5:2b | Instruction only | 0.375 | 0.286 | 0.625 | 0.876 | 1.04 s | 0 / 8 |
| qwen3.5:2b | + RAG | 0.375 | 0.292 | 0.875 | 0.851 | 1.05 s | 0 / 8 |

Latency is hardware-specific and was measured on the current Windows/NVIDIA
development machine. It should not be presented as a Mac benchmark.

## What was fixed

- The original probability schema required eight labels but declared none while
  forbidding additional fields. The schema now declares all eight numeric fields.
- Qwen reasoning is disabled by default so the final JSON is returned in
  `message.content`.
- Evidence IDs are constrained per incident and normalized whether a model copies
  surrounding brackets or not.
- Supporting evidence is limited to three unique IDs, and generation is capped at
  512 tokens. This stopped the 2B model from repeating evidence until context
  exhaustion.
- Failed provider/cache calls are now audited. Each condition saves its prediction
  error rate, provider error rate, cache hits, and latency.
- `--limit 8` now creates a balanced smoke sample with one clean case per label.
- `--strict` makes any fallback visible through a non-zero exit code. Even without
  strict mode, a condition in which every prediction fails exits non-zero.

## Model choice for an 8 GB Mac

Use `qwen3.5:2b` first. Its downloaded Ollama model is 2.7 GB, and Ollama reported
about 2.4 GB loaded at a 4096-token context on the development machine. That leaves
substantially more unified-memory headroom than the 6.6 GB 9B model file. Actual
total macOS memory use also includes Ollama, the KV cache, Python, and the operating
system, so close memory-heavy applications and do not increase `--num-ctx` unless
needed.

The 2B result is suitable for demonstrating that the pipeline runs locally. The 9B
result is the better accuracy candidate on hardware with enough memory. A 4B model
may be a useful middle ground, but it was not tested in this run and should not be
shown as measured evidence.

## Reproduction

```bash
ollama pull qwen3.5:2b
python3 scripts/run_llm_experiments.py \\
  --model qwen3.5:2b \\
  --fold 0 \\
  --limit 8 \\
  --rag-k 3 \\
  --num-ctx 4096 \\
  --num-predict 512 \\
  --strict
```

Use `qwen3.5:9b` in the same command for the larger-model comparison.

## Evidence and limitations

- 2B run: `output/llm-experiments/20260819T062223Z_df472c5aea/`
- 9B run: `output/llm-experiments/20260819T062255Z_3ee069681c/`
- Each run contains the exact manifest, row-level predictions, metrics, execution
  summary, and per-call audits used above.
- The denominator is only eight independent scenarios from one fold. One extra
  correct prediction changes accuracy by 0.125.
- Only the clean variant was sampled. Robustness to missing, paraphrased, noisy,
  and combined-stress evidence remains unmeasured for these LLMs.
- The next defensible comparison is all 32 clean scenarios across four folds,
  followed by the full variant set if runtime permits.
