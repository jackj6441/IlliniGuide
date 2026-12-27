# Clearer facts and three more checks: blind comparison

- `answers.json`: 189 turns answered by Qwen3-14B-AWQ on vLLM 0.35.0 (16-bit activations) at commit `6de2445`.
- Compared with `artifacts/linear_kernels/advice/f16_2.json`, the same setup before the change.
- `scores_*1.json` and `scores_*2.json`: two LLM judges per persona. The second saw the sides swapped; its file is swapped back here.
- Rule set before scoring: "not worse" if the whole 95% interval is above -0.25, "better" only if it is above 0.
- Result: +0.00 points of 5 (-0.18 to +0.19). Not worse, not shown to be better.

These questions were used during development, so this says nothing about new ones.

```bash
cd backend && python -m scripts.blind_pairs --gain ../artifacts/linear_kernels/advice/f16_2.json ../artifacts/advisor_eval/20261226-clearer-facts/answers.json ../artifacts/advisor_eval/20261226-clearer-facts
```
