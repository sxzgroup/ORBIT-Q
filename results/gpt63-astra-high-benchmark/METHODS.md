# Methods and provenance

ORBIT-Q v2 at `2187118fecc0e275efc0763c676baa8e2df57108`. One attempt per challenge, serial, without retries or human adjudication. The repository runner injects the TensorCircuit prompt. The solver and separate verifier use the same image with 6 virtual CPUs and 10 GiB each. The TensorCircuit nightly build is 1.8.0.dev20260726. Codex CLI was updated to 0.177.3 to support GPT-6.3 Astra. Each solver starts in a fresh container with model service network access. Other campaigns, expert implementations and verifier files are not provided to the solver. [Run configuration](execution-protocol.json).

Validity is the product of the functional, static policy and GPT-6 Astra high source audit scores. Runtime does not reduce reward. The [trial table](trials.json) retains the original verifier runtimes.

All 12 solver intervals, including unsuccessful attempts, contribute to the resource totals. Agent wall time excludes setup and verification. The cost is a standard API equivalent, not a subscription bill. Harbor recorded it at trial time using the [pinned rate table](https://github.com/BerriAI/litellm/blob/a96acb4e99c641cef07fbf4fe8b7834fad589912/model_prices_and_context_window.json) and [model prices](https://developers.openai.com/api/docs/models/gpt-6.3-astra): $8 per million non-cached input, $0.40 per million cached input and $40 per million total output tokens. Cache hits are subtracted from ordinary input; reasoning is already in the output count. Resource panel (c) divides total cost and time by passes. Marker area represents total solver cost.

After the trials, each valid artifact and the canonical expert implementation were replayed in separate cold, networkless containers on the same Colima backend, with 6 CPUs, 10 GiB, OMP=6 and BLAS=1. Replay order alternates by task. Challenges 01 and 12 share a frozen input fixture across the pair. The unchanged evaluator reports the end-to-end solution time. Measured pairs require both executions to pass with matching effective configuration hashes. Times are combined using the geometric mean of artifact/expert ratios. The speedup chart uses the reciprocal. † Task 08: 50 s estimated expert time after an out-of-memory exit. Measured only: **0.193×** across 11 pairs.

[Raw timing evidence](timing-evidence.json) · [Displayed times](published-runtimes.json) · [Outcome and resource comparison](resources-comparison.json) · [Runtime comparison](runtime-comparison.json)

Historical points use the frozen comparison inputs from commit `9e1b596035e234579fda836716a0d3f7c25d6bb8`, directory `results/gemini-4-neon-high-benchmark`. Previously retired models are hidden by the renderer. These are descriptive comparisons, not a controlled effort ablation.

Run `python verify_package.py` to check the package. Rebuild the five charts with `python render_figures.py` (NumPy 2.2.6, Matplotlib 3.10.7). To replay a valid pair with the recorded image loaded, run `python replay_task.py 01 --repo /path/to/ORBIT-Q --context colima`.

[Session checks](session-checks.json) confirm the solver model, effort and agreement with the original token totals. Peak single-request input: 55,435 tokens.
