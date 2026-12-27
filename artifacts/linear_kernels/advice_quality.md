# Does FP8 make the course advice worse?

**No relevant loss found: -0.05 points of 5 (95% interval -0.16 to +0.06), two rounds of 189 turns.** Each round was planned and committed before it ran (2026-12-26).

GSM8K and 60 labelled tool calls found no loss ([linear_kernels.md](../../docs/linear_kernels.md)), but neither is course advice, and FP8 picks another tool in 7–8% of the recorded calls.

- **Compared:** Qwen3-14B-AWQ on vLLM 0.35.0 with n-gram speculation, twice the same except for the linear layers: vLLM's default kernel with 16-bit inputs (`machete`), and Humming with FP8 inputs (`humming_fp8`). `machete` runs a second time, to show how much answers change without any change.
- **Questions:** all 70 conversations of `backend/evaluation` (development and held-out, 189 turns). Every turn goes to the LLM with its tools, none to the rules engine. Nothing was tuned on FP8 answers, so using both sets is fair for this comparison; the absolute scores are not comparable with new questions.
- **Judges:** two independent LLM judges for each conversation, blind: the two systems are A and B in random order. 1 to 5 points per turn, 5 = as good as ChatGPT with the same data. Turns with the same answer from both get a difference of 0.
- **The number that counts:** the mean difference per turn, FP8 minus 16-bit, with a 95% interval from resampling conversations.
- **"No relevant loss"** if the interval lies above -0.25. That is about what the LLM gains over the rules engine (+0.27), so a larger loss would cancel the reason to run a model at all. If the interval reaches below -0.25, the result is "not shown"; if it lies below 0, FP8 is worse.
- Turns that fell back to the rules engine are counted and kept.

    ADVICE=/tmp/ig ROUNDS=1 VENV=... bash scripts/linear_kernels.sh TRACE CASES OUT machete humming_fp8

## Round 1

Second minus first system, points per turn. Judge 2 saw every pair in the opposite order to judge 1. The two agree on the differences (r = 0.90).

| turns | 16-bit | FP8 | FP8 minus 16-bit, 95% interval |
|---|---:|---:|---:|
| **all 189 (the test)** | 3.23 | 3.16 | **-0.07 (-0.22 to +0.07)** |
| freshman, 63 | 2.89 | 2.89 | 0.00 (-0.25 to +0.26) |
| upperclass, 64 | 3.03 | 3.09 | +0.06 (-0.13 to +0.25) |
| graduate, 62 | 3.78 | 3.50 | -0.28 (-0.59 to -0.03) |

- **By the rule above: no relevant loss.** The interval lies above -0.25, though not by much.
- **But the graduate questions look worse.** Nobody planned to look at the three groups, and with three of them one can fall outside by chance. It is also the group with the best answers, so the one with the most to lose. That needs new data, not an opinion.
- Answers differ a lot anyway: the same 16-bit setup, run twice, gave the same answer in 40 of 189 turns; FP8 and 16-bit in 8. Fallbacks to the rules engine: 2 turns each.

## Round 2, planned before it runs

FP8 answers all questions once more. Its answers are judged against the second 16-bit run, which nobody has scored yet, in the same way by new judges.

- **Graduate questions, round 2 alone:** "confirmed worse" if the interval lies below 0; otherwise "not confirmed".
- **All questions, both rounds together** (each turn's mean over the rounds): the rule of -0.25 again. This replaces the verdict of round 1, whichever way it goes.
- The questions stay the same, so round 2 tells chance in the answers from an effect of FP8. It says nothing about other questions.

## Round 2 and the verdict

| turns | round 1 | round 2 | both rounds |
|---|---:|---:|---:|
| **all 189** | -0.07 (-0.22 to +0.07) | -0.03 (-0.19 to +0.13) | **-0.05 (-0.16 to +0.06)** |
| freshman, 63 | 0.00 (-0.25 to +0.26) | -0.21 (-0.52 to +0.08) | -0.10 (-0.32 to +0.09) |
| upperclass, 64 | +0.06 (-0.13 to +0.25) | +0.06 (-0.22 to +0.34) | +0.06 (-0.13 to +0.26) |
| graduate, 62 | -0.28 (-0.59 to -0.03) | **+0.07 (-0.13 to +0.27)** | -0.10 (-0.30 to +0.07) |

- **All questions: no relevant loss.** The interval of both rounds lies above -0.25. A small loss, up to about 0.16 points, is still possible.
- **Graduate questions: "worse" is not confirmed.** The drop of round 1 did not come back.
- One group alone is too small for a verdict: the freshman and graduate intervals reach below -0.25.
- The judges agree in round 2 as well (r = 0.90), so the spread comes from the answers, not from the judges.

Limits: the judges are LLMs, two per turn, not students or advisors. One model, one GPU slice, 70 conversations that were written for this project. Both setups score about 3.2 of 5, far from good.

The judges found one plain bug on the way: in round 2 an FP8 answer (h14, turn 2) was the raw text of a tool call. It is counted as it was judged.

Answers, scores and the judges' brief: [advice/](advice/). To compute the table again, from `backend`:

    A=../artifacts/linear_kernels/advice
    python -m scripts.blind_pairs --gain $A/f16_1.json $A/fp8_1.json $A/round1 $A/f16_2.json $A/fp8_2.json $A/round2
