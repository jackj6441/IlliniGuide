# What a router costs

`scripts/router_cost.py`, GitHub Actions run 51740238708, 2026-12-25: one four-core virtual machine for the
router, four stub servers and the client. The stubs answer at once and then send 96 tokens, one event every
20 ms; the prompts have the recorded sizes. Middle of three repeats of 15 s. `direct` is the same load without a router.
`vllm_router_tuned` is the official `vllm-router` 0.1.18.1.

| requests/s | tokens/s | router | first token p50 / p99, ms | end of the stream p50 / p99, ms late | CPU cores | failed |
|---:|---:|---|---:|---:|---:|---:|
| 20 | 1,920 | direct | 0.8 / 1.0 | 1 / 2 | – | 0 of 900 |
| 20 | 1,920 | prefix | 3.0 / 6.0 | 5 / 7 | 0.21 | 0 of 900 |
| 20 | 1,920 | vllm_router_tuned | 1.8 / 2.3 | 3 / 4 | 0.09 | 0 of 900 |
| 40 | 3,840 | direct | 0.8 / 1.1 | 2 / 2 | – | 0 of 1800 |
| 40 | 3,840 | prefix | 3.5 / 6.9 | 4 / 10 | 0.42 | 0 of 1800 |
| 40 | 3,840 | vllm_router_tuned | 1.7 / 2.2 | 2 / 3 | 0.17 | 0 of 1800 |
| 60 | 5,760 | direct | 0.7 / 1.0 | 1 / 2 | – | 0 of 2700 |
| 60 | 5,760 | prefix | 4.9 / 23.4 | 6 / 37 | 0.64 | 0 of 2700 |
| 60 | 5,760 | vllm_router_tuned | 1.6 / 2.2 | 2 / 3 | 0.26 | 0 of 2700 |
| 80 | 7,680 | direct | 0.7 / 1.0 | 2 / 3 | – | 0 of 3600 |
| 80 | 7,680 | prefix | 8.9 / 104.1 | 11 / 81 | 0.83 | 0 of 3600 |
| 80 | 7,680 | vllm_router_tuned | 1.6 / 2.2 | 2 / 3 | 0.32 | 0 of 3600 |
| 120 | 11,520 | direct | 0.7 / 1.0 | 1 / 2 | – | 0 of 5400 |
| 120 | 11,520 | prefix | 2456.5 / 4903.3 | 2460 / 4854 | 0.93 | 0 of 5400 |
| 120 | 11,520 | vllm_router_tuned | 1.7 / 2.4 | 2 / 3 | 0.47 | 0 of 5400 |
| 240 | 23,040 | direct | 0.7 / 1.1 | 1 / 2 | – | 0 of 10800 |
| 240 | 23,040 | prefix | 12187.8 / 25826.1 | 12188 / 25794 | 0.97 | 0 of 10800 |
| 240 | 23,040 | vllm_router_tuned | 1.9 / 2.9 | 3 / 4 | 0.82 | 0 of 10800 |

- Below about 6,000 tokens/s `prefix` adds 2 to 4 ms to the first token (median). It then falls behind, and at 11,520 its one core is full.
- The official router, written in Rust, uses 40 to 50 µs of CPU per token against about 120 µs (`cpu_s / (requests x 96)`), runs on several cores, and never fell behind here.
- An earlier run on another machine (51737645012) saturated sooner: at 7,680 tokens/s `prefix` was already 1.3 s late. Take 5,000 tokens/s as the limit of one process.
- The official router also asks the server for the prompt's token ids; the stub returns them at once, which vLLM would not.

Idle connections, before and after (laptop, 120 requests/s, 11,520 tokens/s, two runs each): p99 of the first
token 5.0 and 3.1 s with up to 256 idle connections, 0.10 and 0.08 s with 32.

## With several tokens per event

Run 51760211584, the same method. In `prefix_every_4` the stubs send events as vLLM does with
`--stream-interval 4`: the first token at once, then every fourth, and the rest at the end.

| requests/s | tokens/s | router | first token p50 / p99, ms | end of the stream p50 / p99, ms late | CPU cores | failed |
|---:|---:|---|---:|---:|---:|---:|
| 40 | 3,840 | direct | 0.8 / 1.3 | 2 / 3 | – | 0 of 1800 |
| 40 | 3,840 | prefix | 3.3 / 9.4 | 4 / 11 | 0.42 | 0 of 1800 |
| 40 | 3,840 | prefix_every_4 | 2.4 / 5.2 | 3 / 6 | 0.20 | 0 of 1800 |
| 40 | 3,840 | vllm_router_tuned | 1.4 / 2.1 | 2 / 3 | 0.18 | 0 of 1800 |
| 60 | 5,760 | direct | 0.7 / 1.5 | 1 / 2 | – | 0 of 2700 |
| 60 | 5,760 | prefix | 4.4 / 16.2 | 5 / 21 | 0.62 | 0 of 2700 |
| 60 | 5,760 | prefix_every_4 | 2.5 / 7.9 | 3 / 8 | 0.31 | 0 of 2700 |
| 60 | 5,760 | vllm_router_tuned | 1.4 / 2.2 | 2 / 3 | 0.28 | 0 of 2700 |
| 80 | 7,680 | direct | 0.7 / 1.4 | 2 / 3 | – | 0 of 3600 |
| 80 | 7,680 | prefix | 8.3 / 66.0 | 11 / 56 | 0.83 | 0 of 3600 |
| 80 | 7,680 | prefix_every_4 | 2.8 / 9.8 | 4 / 12 | 0.41 | 0 of 3600 |
| 80 | 7,680 | vllm_router_tuned | 1.4 / 3.1 | 2 / 4 | 0.36 | 0 of 3600 |
| 120 | 11,520 | direct | 0.7 / 1.1 | 1 / 2 | – | 0 of 5400 |
| 120 | 11,520 | prefix | 1925.3 / 3993.4 | 1928 / 3935 | 0.93 | 0 of 5400 |
| 120 | 11,520 | prefix_every_4 | 3.0 / 79.4 | 4 / 108 | 0.60 | 0 of 5400 |
| 120 | 11,520 | vllm_router_tuned | 1.5 / 2.6 | 2 / 3 | 0.51 | 0 of 5400 |
| 240 | 23,040 | direct | 0.7 / 1.4 | 2 / 2 | – | 0 of 10800 |
| 240 | 23,040 | prefix | 10707.0 / 21926.9 | 10686 / 21862 | 0.97 | 0 of 10800 |
| 240 | 23,040 | prefix_every_4 | 1811.6 / 4012.6 | 1837 / 3991 | 0.93 | 0 of 10800 |
| 240 | 23,040 | vllm_router_tuned | 1.8 / 3.0 | 3 / 4 | 0.90 | 0 of 10800 |

The same tokens cost about half of the CPU, not a quarter: a request has its own cost, whatever it streams. The limit
of one process roughly doubles. At 11,520 tokens/s it keeps up, where the plain stream is 2 s late; at 23,040 both fall behind.
A single short run on a laptop had suggested that it keeps up there too.
The price: text arrives in steps of four tokens, 80 ms apart at 20 ms per token. vLLM itself was not part of this test.
