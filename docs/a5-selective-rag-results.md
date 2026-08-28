# A5 Selective RAG Decision

## Status

A5 is complete on the frozen 384-incident paired evaluation for each model. All
deployable gates use four-fold grouped cross-fitting: thresholds and learned weights
are fit on three folds and applied to the held-out fold. Every base scenario belongs
to exactly one fold. The Oracle gate is reported only as an unattainable upper bound.

## Main results

| Model | Gate | Accuracy | Macro F1 | RAG invocation | Harmed | Mean calls | Sequential latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | Never | 0.401 | 0.353 | 0.000 | 0 | 1.000 | 1.027s |
| 2B | Always | 0.411 | 0.405 | 1.000 | 45 | 2.000 | 2.066s |
| 2B | Confidence | 0.456 | 0.426 | 0.284 | 3 | 1.284 | 1.328s |
| 2B | Learned | 0.458 | 0.439 | 0.510 | 17 | 1.510 | 1.563s |
| 2B | Oracle | 0.529 | 0.509 | 0.128 | 0 | 1.128 | 1.159s |
| 9B | Never | 0.677 | 0.667 | 0.000 | 0 | 1.000 | 2.001s |
| 9B | Always | 0.792 | 0.792 | 1.000 | 14 | 2.000 | 4.050s |
| 9B | Retrieval quality | 0.786 | 0.790 | 0.549 | 6 | 1.549 | 3.122s |
| 9B | Learned | 0.794 | 0.796 | 0.344 | 6 | 1.344 | 2.703s |
| 9B | Oracle | 0.828 | 0.832 | 0.151 | 0 | 1.151 | 2.311s |

## Interpretation

- Selective RAG is most valuable for 2B: the confidence gate improves accuracy over
  Always RAG while invoking retrieval for only 28.4% of incidents and reducing harms
  from 45 to 3.
- For 9B, the learned gate matches/slightly exceeds Always RAG accuracy while invoking
  RAG for 34.4% of incidents, reducing harms from 14 to 6 and estimated sequential
  latency from 4.050s to 2.703s.
- A similarity-only retrieval-quality gate is insufficient for 2B and performs worse
  than Never RAG. Retrieval score alone does not measure evidence usability.
- The Oracle gap shows remaining headroom, but Oracle uses outcome truth and is not a
  deployable method.

## Limitations and next decision

These are grouped cross-fitted results on a synthetic 32-scenario benchmark. The
small difference between 9B Learned and Always requires scenario-aware uncertainty
analysis before it is described as an accuracy improvement. Latency is reconstructed
from saved calls and assumes the instruction call precedes an invoked RAG call.

Proceed to A6 for scenario bootstrap intervals, paired tests, fold summaries, and
automatically generated final tables/figures. C1 human relevance audit remains needed
before treating same-label retrieval as semantic relevance.
