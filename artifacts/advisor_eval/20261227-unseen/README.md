# 180 questions nobody had seen: no better on average, worse for first-years

- Questions: `backend/evaluation/conversations_fresh.v1.json`, 60 conversations of 3 turns, written after the code was final.
- `old.json`: commit `ffe9814`, before the last three rounds of work. `new.json`: commit `1da44d3`, with the
  tools that say what they leave out and the LLM reading the course history.
  Both: Qwen3-14B-AWQ on vLLM 0.35.0; 177 of 180 turns written by the LLM; latency p50 7.4 s (old) and 8.2 s (new), four at a time.
- Two LLM judges per persona, the second with the sides swapped (swapped back in `scores_*2.json`). They never saw the key.
- Rule set before scoring: "not worse" if the whole 95% interval is above -0.25, "better" only if it is above 0.

| | gain (of 5) | 95% interval | better / worse |
|---|---:|---|---:|
| all 180 | **+0.02** | -0.19 to +0.23 | 60 / 55 |
| first and second year | **-0.39** | -0.73 to -0.08 | 11 / 25 |
| third and fourth year | +0.30 | -0.06 to +0.66 | 24 / 15 |
| graduate | +0.14 | -0.18 to +0.44 | 25 / 15 |

The same change scored +0.42 on the 189 development questions, where its mistakes had been found.
None of that gain carried over. The overall result passes "not worse", but the first-year result fails it.

A third version (new, without the LLM reading the course history) was also answered. It was not judged,
so this comparison does not say which part of the change helped or hurt.

These questions have now been read to find mistakes, so they can't be used as unseen again.

```bash
cd backend && D=../artifacts/advisor_eval/20261227-unseen && python -m scripts.blind_pairs --gain $D/old.json $D/new.json $D
```
