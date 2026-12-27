# Tools that say what they leave out: blind comparison

- `answers.json`: 189 turns answered by Qwen3-14B-AWQ on vLLM 0.35.0 (16-bit activations) at commit `d32d863`.
- Compared with `artifacts/linear_kernels/advice/f16_2.json`, the same setup before the last two rounds of fixes.
- `scores_*1.json` and `scores_*2.json`: two LLM judges per persona. The second saw the sides swapped; its file is swapped back here.
- Rule set before scoring: "not worse" if the whole 95% interval is above -0.25, "better" only if it is above 0.
- Result: **+0.42 points of 5 (+0.23 to +0.62)**; 78 turns better, 36 worse.
  First and second year +0.70 (+0.37 to +1.05), third and fourth year +0.23 (-0.06 to +0.53), graduate +0.33 (+0.01 to +0.69).

The fixes were found by reading the mistakes on **these same questions**. So this shows that
the mistakes are gone, not that new questions get better answers. The two last commits of the
pull request (a third course in a question about two, a GPA limit in a heading) came after this run.

```bash
cd backend && python -m scripts.blind_pairs --gain ../artifacts/linear_kernels/advice/f16_2.json ../artifacts/advisor_eval/20261227-tools-say-what-they-hide/answers.json ../artifacts/advisor_eval/20261227-tools-say-what-they-hide
```
