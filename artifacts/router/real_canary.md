# New versions of a real vLLM behind the router's canary

`scripts/real_canary.sh`, 2026-12-26: an old and a new vLLM server (Qwen3-4B-AWQ) on one 16 GB slice of an H200, the real router, agent turns at 0.3 sessions/s for 11 minutes, 35% of the turns to the new version. The old version is vLLM 0.19.1 with n-gram speculation, as deployed. Two engines on one GPU show the router's decision, not capacity.

The share is far above the 5% of a real rollout, because a version needs 300 attempts to pass and a run should end within minutes.

## First rule: "passed" = 300 attempts and not stopped

| new version | should | seed | verdict | calls to it | failed there | failed on the old version |
|---|---|---:|---|---:|---:|---:|
| vLLM 0.35.0 | pass | 0 | passed after 500 s | 415 | 0 | 0 of 769 |
| vLLM 0.35.0 | pass | 1 | passed after 560 s | 358 | 0 | 0 of 651 |
| 0.19.1, at most 64 tokens per step | be stopped | 0 | stopped after 45 s: first byte 0.45 s, old 0.12 s | 21 | 0 | 0 of 1,167 |
| 0.19.1, at most 64 tokens per step | be stopped | 1 | stopped after 54 s: first byte 0.38 s, old 0.16 s | 28 | 0 | 0 of 981 |
| 0.19.1, `ngram_gpu` | not pass | 0 | **passed** after 511 s | 408 | 5 | 0 of 771 |
| 0.19.1, `ngram_gpu` | not pass | 1 | **passed** after 576 s | 353 | 5 | 0 of 651 |

`ngram_gpu` has a known vLLM bug: some calls end with an error event ("list index out of range") inside a stream whose status is 200. The router counted all ten of them, but 1.3% never gave enough failures among the last 100 attempts to stop it, and not stopped meant passed. The times count from the first reading of the router's metrics.

## Second rule: also no clear excess of failures over the whole rollout

"Doubtful" when an equally good version would show this many failures less than 5% of the time (Fisher's exact test over the whole rollout, at least 2 failures).

Run again on the GPU with seeds that the rule was not made from:

| new version | should | seed | verdict | calls to it | failed there | failed on the old version |
|---|---|---:|---|---:|---:|---:|
| vLLM 0.35.0 | pass | 2 | passed after 463 s | 425 | 0 | 0 of 743 |
| vLLM 0.35.0 | pass | 3 | passed after 552 s | 372 | 0 | 0 of 722 |
| 0.19.1, `ngram_gpu` | not pass | 2 | **passed** after 463 s | 422 | 2 | 0 of 741 |
| 0.19.1, `ngram_gpu` | not pass | 3 | doubtful after 564 s | 368 | 4 | 0 of 722 |

One of two. Two failures are too few to tell: an equally good version would get both of them in 13% of the rollouts. Over all four runs `ngram_gpu` failed 16 of 1,551 calls (1.0%). A version that fails so rarely needs about 1,000 attempts, as the table below shows.

One longer run, seed 4, 35 minutes: **doubtful** after 1,274 calls, 19 of them failed (1.5%), against 0 of 2,297 on the old version. The verdict on the way:

| seconds | verdict |
|---:|---|
| 517 | passed (300 attempts reached) |
| 531 | doubtful |
| 567 | passed |
| 585 to the end, 2,100 | doubtful |

So whoever had stopped at the first "passed" would have rolled the bug out. It is one run of one bug.

The rule on random numbers, `python -m scripts.canary_drill verdicts`, 300 rollouts per row, verdict after that many attempts of the new version. The first rule would have said "passed" for "doubtful" too.

| share | old fails | new fails | attempts | stopped | doubtful | passed |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0% | 0% | 300 | 0% | 0% | 100% |
| 5% | 0% | 0% | 1000 | 0% | 0% | 100% |
| 5% | 1% | 1% | 300 | 0% | 4% | 96% |
| 5% | 1% | 1% | 1000 | 0% | 5% | 95% |
| 5% | 3% | 3% | 300 | 1% | 2% | 97% |
| 5% | 3% | 3% | 1000 | 1% | 4% | 95% |
| 5% | 0% | 1.3% | 300 | 0% | 89% | 10% |
| 5% | 0% | 1.3% | 1000 | 1% | 99% | 0% |
| 5% | 1% | 3% | 300 | 19% | 57% | 25% |
| 5% | 1% | 3% | 1000 | 55% | 45% | 0% |
| 5% | 1% | 5% | 300 | 72% | 27% | 2% |
| 5% | 1% | 5% | 1000 | 99% | 1% | 0% |
| 5% | 3% | 10% | 300 | 89% | 11% | 0% |
| 5% | 3% | 10% | 1000 | 100% | 0% | 0% |
| 35% | 0% | 0% | 300 | 0% | 0% | 100% |
| 35% | 0% | 0% | 1000 | 0% | 0% | 100% |
| 35% | 1% | 1% | 300 | 0% | 2% | 98% |
| 35% | 1% | 1% | 1000 | 0% | 3% | 97% |
| 35% | 3% | 3% | 300 | 0% | 3% | 97% |
| 35% | 3% | 3% | 1000 | 0% | 6% | 94% |
| 35% | 0% | 1.3% | 300 | 0% | 66% | 34% |
| 35% | 0% | 1.3% | 1000 | 0% | 100% | 0% |
| 35% | 1% | 3% | 300 | 2% | 49% | 49% |
| 35% | 1% | 3% | 1000 | 12% | 85% | 3% |
| 35% | 1% | 5% | 300 | 21% | 75% | 4% |
| 35% | 1% | 5% | 1000 | 66% | 34% | 0% |
| 35% | 3% | 10% | 300 | 52% | 46% | 2% |
| 35% | 3% | 10% | 1000 | 97% | 3% | 0% |
