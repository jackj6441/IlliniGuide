# The same replays as compare.md, only turns that both runs answered

A faster server lets a session ask more questions within the run, so the two sides of compare.md do not hold exactly the same turns. Here only turns present in both count, by arrival time in the run; a failed turn never ends. That is why n-gram shows −3.9 s here and −3.8 s there. Leaving out the first 50 s removes the time in which sessions are still building up.
Made with `python -m scripts.agent_compare --same-turns START END base/ other/ ...`. Bold: the 95% interval over 3 repeats excludes 0.

**Turns that arrive between 20 and 100 s**

| sessions/s | config vs fcfs | turns in both (of base / of config) | turn p50 s | change | SLO % | change |
|---:|---|---:|---:|---:|---:|---:|
| 0.2 | fcfs_again | 104 (104 / 104) | 8.8 → 8.8 | +0.0 ± 0.1 | 88 → 88 | +1 ± 3 |
| 0.2 | noasync | 104 (104 / 104) | 8.8 → 8.9 | +0.1 ± 0.2 | 88 → 88 | +0 ± 0 |
| 0.2 | ngram | 102 (104 / 106) | 8.8 → 6.1 | **-2.7 ± 1.2** | 88 → 99 | +12 ± 26 |
| 0.2 | ngram_gpu | 102 (104 / 106) | 8.8 → 6.4 | **-2.4 ± 0.6** | 88 → 94 | +6 ± 34 |
| 0.2 | eagle3 | 102 (104 / 107) | 8.8 → 5.4 | **-3.4 ± 2.2** | 88 → 100 | +12 ± 29 |
| 0.2 | offload | 104 (104 / 104) | 8.8 → 8.8 | +0.0 ± 0.0 | 88 → 88 | +0 ± 0 |
| 0.2 | turn | 104 (104 / 105) | 8.8 → 8.8 | -0.0 ± 0.1 | 88 → 88 | +1 ± 3 |
| 0.3 | fcfs_again | 157 (157 / 157) | 13.7 → 13.6 | -0.1 ± 0.4 | 56 → 57 | +2 ± 8 |
| 0.3 | noasync | 156 (157 / 156) | 13.6 → 14.1 | +0.5 ± 1.8 | 56 → 55 | -1 ± 3 |
| 0.3 | ngram | 157 (157 / 163) | 13.7 → 9.7 | **-3.9 ± 1.8** | 56 → 78 | **+22 ± 1** |
| 0.3 | ngram_gpu | 157 (157 / 169) | 13.7 → 10.1 | **-3.6 ± 2.2** | 56 → 75 | **+19 ± 9** |
| 0.3 | eagle3 | 156 (157 / 165) | 13.6 → 10.2 | -3.4 ± 3.6 | 56 → 75 | **+19 ± 15** |
| 0.3 | offload | 157 (157 / 157) | 13.7 → 13.2 | -0.5 ± 1.8 | 56 → 61 | +5 ± 19 |
| 0.3 | turn | 157 (157 / 157) | 13.7 → 13.6 | -0.1 ± 0.4 | 56 → 57 | +2 ± 8 |

**Turns that arrive between 50 and 100 s**

| sessions/s | config vs fcfs | turns in both (of base / of config) | turn p50 s | change | SLO % | change |
|---:|---|---:|---:|---:|---:|---:|
| 0.2 | fcfs_again | 66 (66 / 66) | 9.2 → 9.2 | -0.0 ± 0.1 | 88 → 88 | +0 ± 0 |
| 0.2 | noasync | 66 (66 / 66) | 9.2 → 9.3 | +0.0 ± 0.1 | 88 → 88 | +0 ± 0 |
| 0.2 | ngram | 65 (66 / 69) | 9.3 → 6.0 | **-3.3 ± 1.0** | 88 → 99 | +11 ± 30 |
| 0.2 | ngram_gpu | 65 (66 / 69) | 9.3 → 6.1 | **-3.2 ± 1.1** | 88 → 98 | +10 ± 26 |
| 0.2 | eagle3 | 63 (66 / 68) | 9.4 → 5.2 | **-4.2 ± 0.6** | 87 → 100 | +13 ± 35 |
| 0.2 | offload | 66 (66 / 66) | 9.2 → 9.2 | -0.0 ± 0.1 | 88 → 88 | +0 ± 0 |
| 0.2 | turn | 66 (66 / 67) | 9.2 → 9.2 | -0.0 ± 0.1 | 88 → 88 | +0 ± 0 |
| 0.3 | fcfs_again | 123 (123 / 123) | 15.7 → 15.4 | -0.3 ± 1.3 | 47 → 49 | +2 ± 9 |
| 0.3 | noasync | 122 (123 / 122) | 15.7 → 16.7 | +1.0 ± 3.6 | 47 → 46 | -1 ± 4 |
| 0.3 | ngram | 118 (123 / 124) | 15.7 → 11.1 | **-4.6 ± 1.4** | 49 → 71 | **+23 ± 9** |
| 0.3 | ngram_gpu | 117 (123 / 129) | 15.7 → 11.4 | **-4.4 ± 3.3** | 49 → 68 | **+19 ± 16** |
| 0.3 | eagle3 | 116 (123 / 125) | 15.7 → 12.5 | -3.2 ± 5.2 | 50 → 66 | +17 ± 26 |
| 0.3 | offload | 123 (123 / 123) | 15.7 → 14.3 | -1.4 ± 5.2 | 47 → 54 | +7 ± 23 |
| 0.3 | turn | 123 (123 / 123) | 15.7 → 15.0 | -0.7 ± 2.4 | 47 → 49 | +2 ± 9 |
