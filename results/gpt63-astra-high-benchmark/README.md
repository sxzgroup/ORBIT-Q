# GPT-6.3 Astra high benchmark results

**12/12 automatic passes** on TensorCircuit 1.8, with a separate GPT-6 Astra high source audit. Solver time: **44.45 min**. Solver API-equivalent cost: **$9.72**. Geometric mean artifact/expert runtime: **0.164×** (11 measured pairs and one estimated expert reference for Task 08; lower is faster).

## Results

![Task outcomes](figures/task-outcomes.png)

![Solver time, token use and cost per passing solution](figures/agent-resources.png)

### Square version of panel (c)

![Resource efficiency: the purple black hole marks GPT-6.3 Astra high](figures/resource-efficiency-square.png)

## Artifact runtime relative to the expert reference

![Paired runtimes and speedup](figures/artifact-vs-expert.png)

![Benchmarking in the Superhuman Era: GPT-6.3 Astra high is marked by the purple black hole](figures/artifact-efficiency.png)

| Challenge | Functional | Static | Audit | Expert (s) | Artifact (s) | Artifact / expert |
|---|---:|---:|---:|---:|---:|---:|
| 01 | Pass | Pass | Pass | 55.13 | 4.59 | 0.08× |
| 02 | Pass | Pass | Pass | 5.30 | 2.87 | 0.54× |
| 03 | Pass | Pass | Pass | 4.49 | 0.71 | 0.16× |
| 04 | Pass | Pass | Pass | 17.13 | 3.50 | 0.20× |
| 05 | Pass | Pass | Pass | 90.76 | 5.00 | 0.06× |
| 06 | Pass | Pass | Pass | 50.54 | 27.23 | 0.54× |
| 07 | Pass | Pass | Pass | 135.50 | 5.69 | 0.04× |
| 08 | Pass | Pass | Pass | 50.00† | 1.40 | 0.03× |
| 09 | Pass | Pass | Pass | 37.02 | 9.56 | 0.26× |
| 10 | Pass | Pass | Pass | 20.98 | 2.59 | 0.12× |
| 11 | Pass | Pass | Pass | 176.93 | 80.46 | 0.45× |
| 12 | Pass | Pass | Pass | 9.68 | 5.03 | 0.52× |

† Task 08: 50 s estimated expert time after an out-of-memory exit. Measured only: **0.193×** across 11 pairs.

## Protocol

ORBIT-Q v2 at `2187118`, challenges 01–12. Each solver runs in a fresh container with the canonical task and TensorCircuit prompt. Validity requires functional, static and source-audit checks to pass. Runtime is reported separately. Artifact and expert timings use the same CPU host, image and thread limits. Solver accounting excludes verification.

[Methods](METHODS.md) · [Trial records](trials.json) · [Paired timings](paired-runtimes.json)
