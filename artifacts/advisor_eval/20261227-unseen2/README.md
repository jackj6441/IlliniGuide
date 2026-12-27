# Another 180 unseen questions: still no better on average

- Questions: `backend/evaluation/conversations_unseen2.v1.json`, 60 conversations of 3 turns, written before the last
  round of changes and not read until the scores were in.
- `old.json`: commit `ffe9814`, the same baseline as in `20261227-unseen`. `new.json`: commit `0194694`, with everything since:
  tools that say what they leave out, the LLM reading the course history, background facts, more checks.
  Both: Qwen3-14B-AWQ on vLLM 0.35.0; 178 (old) and 176 (new) of 180 turns written by the LLM; latency p50 7.1 and 8.0 s, four at a time.
- Two LLM judges per persona, the second with the sides swapped (swapped back in `scores_*2.json`). They never saw the key.
- Rule set before scoring: "not worse" if the whole 95% interval is above -0.25, "better" only if it is above 0.

| | gain (of 5) | 95% interval | better / worse |
|---|---:|---|---:|
| all 180 | **+0.06** | -0.13 to +0.25 | 55 / 53 |
| first and second year | +0.01 | -0.36 to +0.42 | 19 / 21 |
| third and fourth year | +0.03 | -0.25 to +0.33 | 15 / 17 |
| graduate | +0.13 | -0.16 to +0.42 | 21 / 15 |

Mean scores are 2.90 and 2.96. The result passes "not worse" and is not "better". In the set before this one the
first-year questions had become worse (-0.39); here they are level.

Two sets of unseen questions now say the same: fixing the mistakes found in one set removes those mistakes and
does not raise the average on the next set. The judges still find a serious problem in more than a third of the
answers of both versions (145 and 133 of 360 grades are 1 or 2), mostly new ones each time: a prerequisite two steps away,
a follow-up that loses its subject, an invented degree rule. More rules of this kind are not worth writing for this model.

One old check did harm and was removed after the scores: it made the answer to "what about ECE 401?" start with one of the
courses discussed before. In 6 firings on 360 turns it was right once. The fix is not part of the numbers above.

These questions have now been read, so they can't be used as unseen again.

```bash
cd backend && D=../artifacts/advisor_eval/20261227-unseen2 && python -m scripts.blind_pairs --gain $D/old.json $D/new.json $D
```
