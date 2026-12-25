# Written before any policy was compared on these traces

Only least-loaded had been run, on part 0, to see how long a run takes.

Our own traffic has prompts of 3.1k tokens (median) to 4.5k (95th percentile), so a request is a fair
unit of work. In Mooncake's `conversation` trace the median prompt is 6.9k tokens, the 99th percentile 85k.

1. **Conversation:** counting requests fails. The policy that counts uncached tokens (`tokens`) carries at
   least 10% more load, at 90% of requests in time, than the router's policy (`prefix:1.05`).
2. **Tool agent:** more of each prompt is shared and prompts are shorter, so that lead is smaller, but not negative.
3. **`prefix:1.05` still beats least-loaded on both.**
4. **`loadaware` and `prefix` are within 5% of each other,** as on our traffic: both count requests.

Settings are chosen on part 0 of each trace, four values per policy, and reported on parts 1 to 5.

**Changed after part 0, before parts 1 to 5 were read:** "in time" first also meant 100 ms per later token.
A step that is full of prefill takes 102 ms under the assumed speed, so that limit only picked out requests
with a few output tokens that met such a step. It was dropped; the time per token is still reported.
