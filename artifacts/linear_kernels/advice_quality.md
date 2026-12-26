# Does FP8 make the course advice worse?

Written on 2026-12-26, **before** the runs. Status: not measured yet.

GSM8K and 60 labelled tool calls found no loss ([linear_kernels.md](../../docs/linear_kernels.md)), but neither is course advice, and FP8 picks another tool in 7–8% of the recorded calls.

- **Compared:** Qwen3-14B-AWQ on vLLM 0.35.0 with n-gram speculation, twice the same except for the linear layers: vLLM's default kernel with 16-bit inputs (`machete`), and Humming with FP8 inputs (`humming_fp8`). `machete` runs a second time, to show how much answers change without any change.
- **Questions:** all 70 conversations of `backend/evaluation` (development and held-out, 189 turns). Every turn goes to the LLM with its tools, none to the rules engine. Nothing was tuned on FP8 answers, so using both sets is fair for this comparison; the absolute scores are not comparable with new questions.
- **Judges:** two independent LLM judges for each conversation, blind: the two systems are A and B in random order. 1 to 5 points per turn, 5 = as good as ChatGPT with the same data. Turns with the same answer from both get a difference of 0.
- **The number that counts:** the mean difference per turn, FP8 minus 16-bit, with a 95% interval from resampling conversations.
- **"No relevant loss"** if the interval lies above -0.25. That is about what the LLM gains over the rules engine (+0.27), so a larger loss would cancel the reason to run a model at all. If the interval reaches below -0.25, the result is "not shown"; if it lies below 0, FP8 is worse.
- Turns that fell back to the rules engine are counted and kept.

    ADVICE=/tmp/ig ROUNDS=1 VENV=... bash scripts/linear_kernels.sh TRACE CASES OUT machete humming_fp8
