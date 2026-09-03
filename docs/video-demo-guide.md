# CS 175 Video Presentation Guide

## Submission target

- Recommended length: 3–5 minutes.
- Minimum quality: 1200 × 720; record at 1920 × 1080 when possible.
- Submission: a website URL that opens the uploaded video.
- Use saved artifacts for the 9B result. Do not depend on a live 9B Ollama run during recording.
- State clearly that the terminal demonstration is a deterministic replay of committed held-out artifacts.

## One-command demo

From the repository root:

```bash
python3 scripts/run_saved_demo.py
```

Press Enter between scenes. For a noninteractive verification run:

```bash
python3 scripts/run_saved_demo.py --no-pause
```

The command validates the selected incident, baseline prediction, 9B + RAG prediction,
retrieval record, and active-policy trace before displaying them. It does not call Ollama.

## Recommended 4-minute recording sequence

### 0:00–0:35 — Problem

Show the architecture figure or the opening of the Final Report.

Suggested narration:

> System incidents often have ambiguous symptoms. The same timeout or HTTP 503 error can
> come from configuration, networking, resource exhaustion, or an external dependency.
> Our goal is to infer the hidden root cause and, when evidence is insufficient, select the
> next diagnostic action while accounting for its cost.

### 0:35–1:05 — System and evaluation

Show the pipeline and explain the grouped evaluation boundary.

> We built an end-to-end offline prototype with eight root-cause categories, ten diagnostic
> actions, 32 independent causal scenarios, and 384 correlated variants. We use four
> scenario-group folds, so variants of the same causal scenario never cross the training and
> test boundary. We compare rules, TF-IDF, local Qwen models, RAG, Selective RAG, and six
> active-diagnosis policies.

### 1:05–2:15 — Baseline and best-run demonstration

Run `python3 scripts/run_saved_demo.py`. Show scenes 1–3.

> This is a committed held-out incident in fold three. The report worker exits with code 137,
> memory reaches 99 percent, and the worker limit is 512 megabytes. The TF-IDF logistic
> baseline predicts configuration error, which is incorrect. For this same incident, our
> best deployable learned Selective RAG gate chooses to invoke Qwen 9B plus training-only
> retrieval. It predicts resource exhaustion correctly with probability 0.85. The top
> retrieved case is actually a distracting configuration example, so this case also
> illustrates that the model must use evidence rather than copy the nearest label.

### 2:15–2:50 — Active-diagnosis demonstration

Continue to scene 4.

> The active policy starts from the same incorrect TF-IDF diagnosis. It first validates the
> configuration and learns that 512 megabytes is below the deployment standard for this batch.
> It then inspects resource usage and observes memory reaching the container limit before
> termination. After two actions with total cost three, the calibrated updater reaches the
> correct resource-exhaustion diagnosis.

### 2:50–3:30 — Main quantitative result

Show `output/presentation/figures/figure-6-selective-rag-tradeoff.svg`.

> RAG is not uniformly beneficial. Controlled retrieval shows that relevant examples improve
> both models, while hard distractors sharply harm the smaller 2B model. For Qwen 9B, our
> grouped learned gate preserves measured accuracy—0.794 versus 0.792 for Always RAG—while
> reducing the RAG invocation rate from 1.0 to 0.344, harmful switches from 14 to 6, and
> sequential latency from 4.050 to 2.703 seconds.

### 3:30–4:00 — Limitations and conclusion

Show the limitations slide or Final Report conclusion.

> The benchmark contains only 32 independent synthetic scenarios, and the generated variants
> are correlated. An automated audit found Natural Top-3 retrieval only 43.8 percent useful
> and 22.9 percent potentially misleading; these are not human-expert relevance labels.
> Therefore, we claim validated performance on this benchmark, not production generalization.
> Our main result is that RAG value depends on model capacity and context quality, and
> Selective RAG can reduce unnecessary retrieval without sacrificing measured accuracy.

## Recording assets

- `output/presentation/figures/figure-1-active-diagnosis-pipeline.svg`
- `output/presentation/figures/figure-2-offline-classifier-macro-f1.svg`
- `output/presentation/figures/figure-3-average-diagnostic-cost.svg`
- `output/presentation/figures/figure-4-demo-incident-021-flow.svg`
- `output/presentation/figures/figure-5-controlled-retrieval-help-harm.svg`
- `output/presentation/figures/figure-6-selective-rag-tradeoff.svg`
- `output/pdf/Project_Final_Report_Group8.pdf`

## Recording checklist

- Enlarge the terminal font before recording; hide unrelated tabs and notifications.
- Keep the repository path and incident ID visible so the demonstration is traceable.
- Do not call the saved replay a live 9B inference run.
- Read all metric values exactly as displayed; do not say Selective RAG significantly improves
  9B accuracy because its paired confidence interval versus Always RAG includes zero.
- Confirm the uploaded link opens in a private/incognito browser before submitting it.
