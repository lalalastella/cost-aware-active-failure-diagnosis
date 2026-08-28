# A5 Selective RAG Results

## qwen3.5:2b

| Gate | Accuracy | Macro F1 | RAG rate | Harmed | Mean calls | Sequential latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| never | 0.401 | 0.353 | 0.000 | 0 | 1.000 | 1.027s |
| always | 0.411 | 0.405 | 1.000 | 45 | 2.000 | 2.066s |
| random | 0.375 | 0.354 | 0.508 | 30 | 1.508 | 1.550s |
| confidence | 0.456 | 0.426 | 0.284 | 3 | 1.284 | 1.328s |
| retrieval_quality | 0.370 | 0.341 | 0.250 | 21 | 1.250 | 1.284s |
| learned | 0.458 | 0.439 | 0.510 | 17 | 1.510 | 1.563s |
| oracle | 0.529 | 0.509 | 0.128 | 0 | 1.128 | 1.159s |

## qwen3.5:9b

| Gate | Accuracy | Macro F1 | RAG rate | Harmed | Mean calls | Sequential latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| never | 0.677 | 0.667 | 0.000 | 0 | 1.000 | 2.001s |
| always | 0.792 | 0.792 | 1.000 | 14 | 2.000 | 4.050s |
| random | 0.729 | 0.735 | 0.513 | 10 | 1.513 | 3.052s |
| confidence | 0.792 | 0.792 | 1.000 | 14 | 2.000 | 4.050s |
| retrieval_quality | 0.786 | 0.790 | 0.549 | 6 | 1.549 | 3.122s |
| learned | 0.794 | 0.796 | 0.344 | 6 | 1.344 | 2.703s |
| oracle | 0.828 | 0.832 | 0.151 | 0 | 1.151 | 2.311s |

## Boundary

All non-oracle gates are selected without held-out-fold labels. Oracle is an unattainable upper bound. Sequential latency assumes an instruction call precedes an invoked RAG call.
