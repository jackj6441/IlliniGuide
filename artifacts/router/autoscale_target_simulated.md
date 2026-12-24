# How many requests per replica should the autoscaler aim for? (SIMULATED)

`python -m scripts.autoscale_sim ../artifacts/agent_serving/trace_shape.json --targets 3,4,5,6,8,10 --start-s 180,60 --fixed 4,5 --repeats 10`: one hour, from 0.2 to 0.8 sessions/s and back. Prefix routing, new turns refused above 10 requests per replica, at most 6 replicas. How long a real replica takes to start was not measured: 180 s and 60 s are assumptions.

SIMULATED. 10 arrival sequences from 300, mean ± 95% interval.

| load | starting a replica takes | target per replica | turns <= 15 s % | in the worst 10 minutes % | refused % | GPU hours | most replicas |
|---|---:|---:|---:|---:|---:|---:|---:|
| slow rise | 180 s | 3 | 98.3 ± 0.2 | 97 ± 1 | 0.0 ± 0.0 | 5.08 ± 0.09 | 6.0 ± 0.0 |
| slow rise | 180 s | 4 | 97.8 ± 0.1 | 96 ± 1 | 0.1 ± 0.1 | 4.64 ± 0.07 | 6.0 ± 0.0 |
| slow rise | 180 s | 5 | 96.9 ± 0.4 | 93 ± 2 | 0.2 ± 0.3 | 4.16 ± 0.09 | 5.9 ± 0.2 |
| slow rise | 180 s | 6 | 95.7 ± 0.5 | 91 ± 2 | 0.5 ± 0.3 | 3.73 ± 0.09 | 5.4 ± 0.4 |
| slow rise | 180 s | 8 | 92.1 ± 0.8 | 85 ± 2 | 1.6 ± 0.6 | 3.05 ± 0.06 | 4.1 ± 0.2 |
| slow rise | 180 s | 10 | 84.6 ± 1.2 | 68 ± 4 | 5.8 ± 0.8 | 2.42 ± 0.10 | 3.2 ± 0.3 |
| slow rise | 60 s | 3 | 98.4 ± 0.1 | 98 ± 0 | 0.0 ± 0.0 | 5.00 ± 0.08 | 6.0 ± 0.0 |
| slow rise | 60 s | 4 | 98.2 ± 0.1 | 97 ± 1 | 0.0 ± 0.0 | 4.60 ± 0.10 | 6.0 ± 0.0 |
| slow rise | 60 s | 5 | 97.4 ± 0.2 | 96 ± 1 | 0.1 ± 0.1 | 4.10 ± 0.11 | 5.9 ± 0.2 |
| slow rise | 60 s | 6 | 96.6 ± 0.3 | 94 ± 1 | 0.1 ± 0.1 | 3.72 ± 0.09 | 5.3 ± 0.3 |
| slow rise | 60 s | 8 | 94.3 ± 0.6 | 91 ± 1 | 0.5 ± 0.2 | 3.11 ± 0.08 | 4.3 ± 0.3 |
| slow rise | 60 s | 10 | 85.4 ± 0.6 | 76 ± 2 | 4.7 ± 0.4 | 2.33 ± 0.03 | 3.0 ± 0.0 |
| sudden peak | 180 s | 3 | 97.3 ± 0.2 | 92 ± 1 | 0.3 ± 0.1 | 5.08 ± 0.10 | 6.0 ± 0.0 |
| sudden peak | 180 s | 4 | 95.3 ± 0.6 | 81 ± 3 | 2.0 ± 0.5 | 4.74 ± 0.13 | 6.0 ± 0.0 |
| sudden peak | 180 s | 5 | 94.7 ± 0.6 | 81 ± 4 | 1.9 ± 0.6 | 4.21 ± 0.19 | 5.8 ± 0.3 |
| sudden peak | 180 s | 6 | 92.9 ± 0.8 | 74 ± 5 | 2.9 ± 0.9 | 3.84 ± 0.19 | 5.6 ± 0.4 |
| sudden peak | 180 s | 8 | 89.3 ± 1.3 | 67 ± 7 | 4.4 ± 1.3 | 3.14 ± 0.17 | 4.3 ± 0.3 |
| sudden peak | 180 s | 10 | 82.1 ± 1.6 | 54 ± 4 | 8.7 ± 1.2 | 2.46 ± 0.12 | 3.6 ± 0.4 |
| sudden peak | 60 s | 3 | 98.2 ± 0.1 | 97 ± 0 | 0.0 ± 0.0 | 4.98 ± 0.09 | 6.0 ± 0.0 |
| sudden peak | 60 s | 4 | 97.7 ± 0.2 | 95 ± 1 | 0.3 ± 0.2 | 4.65 ± 0.14 | 6.0 ± 0.0 |
| sudden peak | 60 s | 5 | 96.9 ± 0.2 | 93 ± 1 | 0.4 ± 0.2 | 4.15 ± 0.19 | 5.8 ± 0.3 |
| sudden peak | 60 s | 6 | 95.8 ± 0.3 | 90 ± 1 | 0.8 ± 0.2 | 3.78 ± 0.13 | 5.2 ± 0.3 |
| sudden peak | 60 s | 8 | 92.9 ± 0.7 | 82 ± 3 | 1.7 ± 0.5 | 3.17 ± 0.13 | 4.3 ± 0.3 |
| sudden peak | 60 s | 10 | 85.6 ± 1.4 | 71 ± 3 | 5.0 ± 0.7 | 2.45 ± 0.12 | 3.4 ± 0.4 |
| slow rise | – | always 4 replicas | 96.5 ± 0.2 | 95 ± 1 | 0.0 ± 0.0 | 4.00 ± 0.00 | 4.0 ± 0.0 |
| slow rise | – | always 5 replicas | 98.1 ± 0.1 | 97 ± 0 | 0.0 ± 0.0 | 5.00 ± 0.00 | 5.0 ± 0.0 |
| sudden peak | – | always 4 replicas | 95.8 ± 0.4 | 94 ± 1 | 0.0 ± 0.0 | 4.00 ± 0.00 | 4.0 ± 0.0 |
| sudden peak | – | always 5 replicas | 97.7 ± 0.1 | 97 ± 0 | 0.0 ± 0.0 | 5.00 ± 0.00 | 5.0 ± 0.0 |
