# First tool call: 60 cases, Qwen3-14B-AWQ on vLLM 0.19.1, greedy, 2026-12-24

`backend/evaluation/tool_call_cases.v1.json`, written by a separate LLM agent that did not see the prompt or the change. 39 of the cases led to a scored search.

| Schema text for `avoid` | Draft in prompt | Invented | Asked and kept | Right tool | All filters right | Output tokens |
|---|---|---:|---:|---:|---:|---:|
| original, "e.g. 'signal processing'" | no | 1/21 | 9/10 | 59/60 | 36/39 | 3,147 |
| first fix: "Only when the student said ..." (reverted) | no | 1/21 | 6/10 | 59/60 | 32/39 | 2,896 |
| A original | yes | 5/21 | 10/10 | 55/60 | 33/39 | 3,413 |
| C no example | yes | 4/21 | 9/10 | 54/60 | 32/39 | 3,620 |
| D "said they do NOT want. Leave empty if they named none." | yes | 5/21 | 10/10 | 55/60 | 33/39 | 3,581 |
| E original + "Leave empty if they named none." | yes | 5/21 | 9/10 | 54/60 | 32/39 | 3,427 |
| **A + check in the toolbox** | yes | **0/21** | **10/10** | 55/60 | **37/39** | 3,413 |

Running the first two rows twice gave identical counts. The check was adjusted once after looking at the two filters it had wrongly dropped, so the last row is a development result.

On the 113 first calls of the recorded trace (53 searches): 12 copies of "signal processing" with A, 0 with C and D (other invented topics instead), 9 with E. The check drops 8 of the 12.

**Blind check of the rule** (80 messages written without access to the code, half of them real refusals; `asked_to_avoid` only, no LLM):

| Rule | Real refusals recognised | Other messages left alone | Right |
|---|---:|---:|---:|
| any negative word, or the topic is named | 39/40 | 11/40 | 50/80 |
| a refusal in the clause that names the topic, or the next | 29/40 | 27/40 | 56/80 |

Neither is good enough to hide courses silently, so the tool reports what it left out and only marks courses when unsure. Whether the model then uses the marks well has not been measured.
