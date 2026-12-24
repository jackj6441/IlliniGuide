# Simulator against 300 s replays it had not seen

One replica, Qwen3-14B-AWQ on vLLM 0.19.1, 300 s, first and last 90 s left out. The simulator's constants were fitted earlier to one 120 s replay and not touched. The predictions for all nine runs were written on 2026-12-24 at 10:07 UTC, when the GPU had finished the first four; none of its output was used to change anything.

| repeat | sessions/s | real p50 / p95 / <= 15 s | simulated p50 / p95 / <= 15 s |
|---:|---:|---|---|
| 0 | 0.2 | 9.6 / 18.1 s / 85% | 9.3 / 20.4 s / 87% |
| 0 | 0.25 | 15.1 / 30.3 s / 49% | 17.1 / 33.1 s / 40% |
| 0 | 0.3 | 32.9 / 76.1 s / 11% | 36.1 / 97.7 s / 9% |
| 1 | 0.2 | 10.0 / 20.2 s / 80% | 9.7 / 18.7 s / 85% |
| 1 | 0.25 | 15.8 / 33.3 s / 44% | 15.6 / 38.0 s / 49% |
| 1 | 0.3 | 34.8 / 76.7 s / 7% | 38.2 / 104.9 s / 3% |
| 2 | 0.2 | 10.2 / 17.8 s / 90% | 9.9 / 17.5 s / 90% |
| 2 | 0.25 | 14.2 / 30.3 s / 54% | 13.7 / 27.6 s / 54% |
| 2 | 0.3 | 39.7 / 79.8 s / 3% | 45.3 / 89.4 s / 2% |

Error of the simulator (mean of three repeats, and the largest):

| sessions/s | p50 | p95 | turns <= 15 s, points |
|---:|---:|---:|---:|
| 0.2 | -3% (-3%) | +1% (+13%) | +2 (+5) |
| 0.25 | +3% (+13%) | +5% (+14%) | -1 (-9) |
| 0.3 | +11% (+14%) | +26% (+37%) | -2 (-4) |

The median is right within 14% and has no clear bias up to 0.25 sessions/s. Under overload the simulator is too pessimistic, about 11% for the median and 26% for p95.
