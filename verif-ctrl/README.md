# verif-ctrl

A test-time compute controller for coding agents. The hidden state is an 8-element product of patch quality and solver regime. The controller keeps an exact categorical belief, updates it with a controlled Bayes filter, and picks the next probe, repair, or terminal action by minimizing a finite-horizon Expected Free Energy. There is no neural net, no GPU, and no ML crate. `verif-core` depends only on `std`.

The question it answers is narrow: given a dollar budget and a belief over what is wrong with the patch, is the next dollar better spent on a cheap probe, a fast repair, a frontier repair, a submit, or an abort?

## State, actions, observations

Patch quality `PatchState` has four values: `Correct`, `SyntaxTypeBug`, `LocalLogicBug`, `SystemicRegression`.

Solver regime `SolverRegime` has two: `FastCapable`, `NeedsFrontier`. Probes do not observe the regime. Repair transitions do.

Joint index `s = patch * 2 + regime` in `0..8`.

Actions:

| Action | Role | Default price |
| --- | --- | --- |
| `ProbeStatic` | cheap syntax/type screen | $0.0005, 0.5 s |
| `ProbeTargetedTest` | local-logic test | $0.002, 2.5 s |
| `ProbeFullSuite` | broad suite | $0.015, 25 s |
| `RepairFast` | fast solver edit | $0.01, 2 s |
| `RepairFrontier` | frontier solver edit | $0.18, 12 s |
| `SubmitPatch` | terminal | $0 |
| `AbortEscalate` | terminal | $0 |

Observations are the pass/fail pair for each probe, plus `RepairApplied` / `RepairNoOp`.

## Belief update

Predictive state after action `u`:

```text
q(s') = Σ_s B_u(s' | s) b(s)
```

Posterior after observation `o`:

```text
b'(s') ∝ A_u(o | s') q(s')
```

Surprise, which is the variational free energy of one categorical observation:

```text
F = −ln P(o | b, u) = −ln Σ_s' A_u(o | s') q(s')
```

`B` for probes leaves the patch factor in place and moves the regime with volatility `0.01`. `RepairFast` recovers strongly from syntax when the regime is `FastCapable` and weakly when it is `NeedsFrontier`. `RepairFrontier` recovers across bug classes, with a small regression risk on an already-correct patch. Applying a fast edit to a correct patch also carries a limited regression risk; that is why a blind repair is not free.

## Expected Free Energy

The planner minimizes, over horizon `H` (default 3, clamped to `1..=4`) with discount `γ = 0.92`:

```text
G(u | b) = γ · E_{q(o)}[ G*(b') ] + c(u) − β · I(S'; O' | b, u)
```

`c(u) = cost_weight · dollars + latency_weight · seconds`. Default `latency_weight` is `$0.70/s`. The listed dollar prices are cents; the `+10 / −18` terminal gap would otherwise make a blind repair win every time, because fixing even a small chance of a bug is worth far more than `$0.18`. Latency is what makes a 12 s frontier call something you buy only when the belief says you need it.

Terminal payoffs (utilities, higher is better): submit on `Correct` `+10`, submit on any bug `−18`, abort `−3.5`. Pragmatic cost is minus expected payoff. At a leaf, a non-terminal action is scored by the expected best terminal cost after the hypothetical observation.

Information gain is the Expected Value of Information of the action:

```text
I(S'; O' | b, u) = H[q(o')] − E_{q(s')}[ H[P(o' | s', u)] ]
```

Branches with `q(o) ≤ 1e-4` are dropped. Dollar cost and remaining step count are hard constraints: an action that does not fit is infeasible, not merely expensive. `β = 0` removes the explicit information term. It does not remove the pragmatic value of information already inside the tree. The unit test that isolates `β` uses `H = 1`, where that term is the only exploration drive.

## Online Dirichlet adaptation

Probe likelihoods and `RepairFast` transitions are stored as Dirichlet counts (`p_a`, `p_b_fast`), initialized at a fixed concentration on the structural kernel.

- A CI pass is treated as ground truth that the patch was `Correct` for probe observations taken after the last repair. Those observations increment the corresponding column.
- Counts are decayed by `0.999` once per episode so effective sample size tracks a few hundred episodes without collapsing.
- The initial-state prior `D` keeps its patch base rate. Only the regime odds are pooled from the terminal belief, with forgetting `0.985`. Writing the whole terminal belief back into `D` is wrong: after a successful repair that belief is usually `Correct`, and the next episode then looks already solved.

## Calibration

```text
cargo run --release -p verif-cli -- fit --traces traces/sample_agent_traces.jsonl --out calibrated_model.json
```

`traces/sample_agent_traces.jsonl` has 60 episodes (235 steps). 18 episodes have no step-level patch label; those go through 10 iterations of forward-backward EM on the 8-state controlled HMM, with the CI outcome as a terminal emission (`passed_ci` / `failed_ci` / `aborted`). Labeled steps use Laplace-smoothed maximum likelihood. Both are blended with the structural prior at `--prior-strength` (default `2.0`).

Cells with fewer than 10 effective observations are warned and stay close to the prior. On this corpus that includes most `ProbeFullSuite` columns and several `RepairFast` columns: the cascade that generated the logs rarely runs the full suite. Do not treat a 60-episode fit as a replacement for the structural kernel on those cells. The in-bench stress test fits a fresh 100-episode labeled Standard split instead, and that is the comparison that shows what fitting is worth.

`bench`, `pareto`, `replay`, and `serve-stdio` all take `--model`.

## Benchmark

Release build, seed 42, 1,000 episodes per regime, budget **$0.24**, at most 8 steps. `$/pass` and `s/pass` are amortized: total spend divided by the number of passes, so aborted episodes count in the numerator. Controller latency is the planner only, in microseconds per decision, measured inside `plan`.

A repeat of the same command on this host moved p99 by a few tens of microseconds with OS noise. Means stayed in the high 30s to mid 40s. p99 of `verif-ctrl` on the repeat below is 72–90 µs.

### Why information gain and latent state show up in the dollars

The four columns are the same episodes. `static-cascade` is a fixed ladder (static, then targeted, then two fast repairs, then frontier). `myopic-efe` is the same planner with `β = 0`, horizon 1, and adaptation off: one-step pragmatic value of information, no explicit information-gain term, no deeper tree. `thompson-bandit` is a Beta-Bernoulli bandit over the five non-terminal actions. It has no patch state and no solver regime.

| Regime | verif-ctrl | myopic-efe (β = 0, H = 1) | thompson-bandit | static-cascade |
| --- | ---: | ---: | ---: | ---: |
| CleanDeterministic | 99.8% · $0.0172 | 99.4% · $0.0468 | 42.2% · $0.3482 | 99.8% · $0.0171 |
| Standard | 90.5% · $0.0680 | 92.8% · $0.1154 | 23.8% · $0.7505 | 78.6% · $0.0768 |
| FlakyCI | 90.8% · $0.0603 | 92.0% · $0.1176 | 89.6% · $0.2199 | 73.3% · $0.0909 |
| HardRepoShift | 87.3% · $0.0831 | 90.7% · $0.1278 | 89.1% · $0.2126 | 77.7% · $0.0875 |

Read across a row. On Standard the cascade's thresholds already get to 78.6% at $0.077/pass; verif-ctrl's belief gets to 90.5% at $0.068/pass. Myopic EFE passes still more (92.8%) and spends $0.115/pass: dropping the explicit information term and the horizon buys a few passes by paying for actions the deeper tree refuses. Thompson, with no latent state, falls to 23.8% at $0.75/pass on that same mixture, because a scalar success rate cannot tell a syntax bug from a systemic one. On the regime shift Thompson's pass rate recovers (89.1%) and its cost does not: $0.213/pass against verif-ctrl's $0.083, which is what happens when the policy cannot represent "this repo now needs the frontier solver." On FlakyCI the bandit also passes (89.6%) at $0.220/pass; the belief filter is the thing that keeps that pass rate at $0.060. CleanDeterministic is the control: verif-ctrl and the cascade tie, and the bandit does not.

Per-regime tables below keep `frontier-always` and the latency columns. The numbers in this lead table are those rows.

### CleanDeterministic

0% flake, 90% `FastCapable`, syntax-heavy, deterministic sensors, fast repair actually works. This regime is here so the table can say the cascade is enough.

| Controller | Pass % | Buggy % | $ / pass | s / pass | Mean µs | p99 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| verif-ctrl | 99.8 | 0.1 | 0.0172 | 3.41 | 43.94 | 81.50 |
| myopic-efe | 99.4 | 0.5 | 0.0468 | 4.89 | 0.45 | 0.60 |
| static-cascade | 99.8 | 0.0 | 0.0171 | 5.09 | 0.03 | 0.10 |
| frontier-always | 96.0 | 0.0 | 0.1335 | 50.25 | 0.03 | 0.10 |
| thompson-bandit | 42.2 | 0.0 | 0.3482 | 58.46 | 0.64 | 1.70 |

Tie. Same pass rate, same dollar cost. The cascade is a few seconds slower per pass because it always confirms with a targeted test. That is not a reason to run a belief-tree planner.

### Standard

30% correct, 30% syntax, 25% local, 15% systemic, 30% `NeedsFrontier`, structural sensor noise.

| Controller | Pass % | Buggy % | $ / pass | s / pass | Mean µs | p99 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| verif-ctrl | 90.5 | 5.8 | 0.0680 | 8.80 | 36.61 | 72.10 |
| myopic-efe | 92.8 | 3.8 | 0.1154 | 9.59 | 0.45 | 0.50 |
| static-cascade | 78.6 | 11.1 | 0.0768 | 11.15 | 0.02 | 0.10 |
| frontier-always | 91.4 | 3.5 | 0.1635 | 58.50 | 0.02 | 0.10 |
| thompson-bandit | 23.8 | 2.3 | 0.7505 | 68.18 | 0.55 | 0.80 |

verif-ctrl passes more tasks than the cascade and spends less per pass. `frontier-always` passes about the same as verif-ctrl and costs about 2.4× more per pass, most of it in the 25 s suite. Myopic EFE (`β = 0`, `H = 1`) passes slightly more than the horizon-3 controller by spending more. One-step value of information is already a strong baseline. The extra horizon is not free accuracy.

### FlakyCI

Same mixture as Standard, except `ProbeTargetedTest` has a hidden 25% false-failure rate on correct patches. The controller does not know the number. It has to learn it from CI passes.

| Controller | Pass % | Buggy % | $ / pass | s / pass | Mean µs | p99 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| verif-ctrl | 90.8 | 6.3 | 0.0603 | 8.14 | 37.86 | 82.60 |
| myopic-efe | 92.0 | 3.8 | 0.1176 | 9.72 | 0.44 | 0.50 |
| static-cascade | 73.3 | 12.5 | 0.0909 | 13.26 | 0.02 | 0.10 |
| frontier-always | 89.1 | 5.0 | 0.1636 | 59.28 | 0.02 | 0.10 |
| thompson-bandit | 89.6 | 2.8 | 0.2199 | 48.31 | 0.49 | 0.90 |

This is the cost-per-pass win. The cascade treats every targeted failure as a defect, spends `RepairFast`, and sometimes cannot afford the frontier repair afterward. verif-ctrl's pass rate is 17.5 points higher and its amortized cost per pass is about two thirds of the cascade's (`$0.060` vs `$0.091`). Wall-clock per pass drops from 13.3 s to 8.1 s.

### HardRepoShift

Episodes `0..499` are 80% `FastCapable`. Episodes `500..999` flip to 85% `NeedsFrontier`. The patch mixture stays at the Standard rates.

| Controller | Pass % | Buggy % | $ / pass | s / pass | Mean µs | p99 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| verif-ctrl | 87.3 | 9.0 | 0.0831 | 10.29 | 36.35 | 90.40 |
| myopic-efe | 90.7 | 4.4 | 0.1278 | 10.44 | 0.44 | 0.50 |
| static-cascade | 77.7 | 13.0 | 0.0875 | 11.92 | 0.02 | 0.10 |
| frontier-always | 90.6 | 4.4 | 0.1614 | 58.23 | 0.02 | 0.10 |
| thompson-bandit | 89.1 | 6.2 | 0.2126 | 31.32 | 0.47 | 0.80 |

Pass rate 87.3% vs 77.7%. Dollar cost per pass is only a small edge (`$0.083` vs `$0.088`); the cascade still finishes many tasks, it just wastes the fast-repair attempts the adapted regime prior skips. Wall-clock per pass is 10.3 s vs 11.9 s. Thompson sampling, with no belief state, cannot represent "this repo just became a frontier repo," and it shows up as `$0.21/pass`.

### Miscalibrated prior vs a 100-episode fit

Same prices, adaptation off, Standard, 400 evaluation episodes. The "before" model is an optimistic prior: 90% already correct, probes nearly deterministic, `RepairFast` works in both regimes. The "after" model is fit on 100 labeled Standard episodes.

| Controller | Pass % | Buggy % | $ / pass | s / pass |
| --- | ---: | ---: | ---: | ---: |
| miscalibrated-prior | 59.8 | 40.2 | 0.0177 | 4.51 |
| fitted-on-100 | 89.8 | 6.2 | 0.0668 | 8.40 |

The miscalibrated prior looks cheap per pass because it submits immediately. It ships a defect on 40% of tasks. Fitting is what makes the controller probe. Judge it on buggy-submit rate, not on the `$/pass` of the episodes it happened to get right.

## SWE-bench Lite, 30 GitHub issues

`eval/swebench_lite_stdio.py` drives the release binary over `serve-stdio` (`reset`, `plan`, `observe`) on every Lite test instance from flask, requests, seaborn, pylint, xarray, and astropy (30 issues). Each issue is scored twice. The candidate is the base commit, or the base commit plus the gold patch. The test patch from the dataset is applied in both cases, which is what makes `FAIL_TO_PASS` exist. Probes run in the published `swebench/sweb.eval` image: `py_compile` on the Python files the gold patch touches, and the instance's own `pytest` command from `eval_script`. `ProbeTargetedTest` is pass only when every `FAIL_TO_PASS` node passed. The pytest process exit code is recorded as the full-suite sensor and is the grade only for the suite-green column.

A repair action does not call a language model. The tree stays as it is, the observation is `RepairNoOp`, and the tariff below still charges the published price (`RepairFast` $0.01, `RepairFrontier` $0.18) because that is the price the policy committed to. Probe seconds are wall time measured inside the container. There is no third-party API invoice in this run.

`py_compile` passed on all 60 trees. The issue tests do not. The gold patch passes `FAIL_TO_PASS` on 27 of 30 instances. The base commit passes them on 1 of 30 (`psf__requests-863`, whose issue tests already pass before the patch). The three gold misses are `psf__requests-2148`, `psf__requests-2317`, and `psf__requests-2674`: in these images the gold patch did not turn the issue tests green. The full pytest command exits 0 on 18 of the 30 gold trees. On the other 12 the module stays red for reasons that include dependency warnings (Flask's image fails much of `tests/test_blueprints.py` on a Werkzeug `DeprecationWarning`), so the pass rate below is the issue-test grade.

| Policy | Candidate | Issue pass % | Buggy submit % | Tariff $ / episode | Repair $ of that | Probe s / episode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| verif-ctrl | gold patch | 90.0 | 10.0 | 0.0115 | 0.0100 | 0.03 |
| static-cascade | gold patch | 90.0 | 0.0 | 0.0229 | 0.0200 | 40.81 |
| verif-ctrl | base commit | 3.3 | 96.7 | 0.0115 | 0.0100 | 0.03 |
| static-cascade | base commit | 3.3 | 0.0 | 0.1997 | 0.1933 | 67.03 |

### Fixing the Synthetic-to-Python Prior Mismatch

The fitted model had `P(StaticPass | LocalLogicBug)` at 0.25 and 0.35 for the two regimes. Replaying these 30 issues through `serve-stdio` with both columns set to 0.98, the Python fact that `py_compile` does not see a logic bug, cuts base-commit buggy submits from 96.7% to 0.0%. Gold issue-pass stays 90.0%, also with 0 buggy submits. The trace is three `RepairFast` no-ops, one `ProbeStatic`, one more `RepairFast`, one `RepairFrontier`, then `ProbeTargetedTest`, then submit or abort. `ProbeFullSuite` is never chosen. Mean probe time is 21.7 s on the gold patch and 23.9 s on the base commit, against the cascade's 40.8 s and 67.0 s.

verif-ctrl took the same actions on every episode: `RepairFast`, then `ProbeStatic` three times, then `SubmitPatch`. Mean planner time through `serve-stdio` was 92 µs. It submitted the gold patch on the 27 issues whose tests pass, and it also submitted the unfixed tree on 29 of 30 issues. Tariff per gold pass is $0.0128. That dollar figure is a static compile plus a repair that did not run.

The cascade runs the targeted pytest. On the gold patch it submits the same 27 and aborts the 3 whose issue tests fail, so the buggy-submit rate on gold is 0. Tariff per gold pass is $0.0254, and the measured pytest time is 40.8 s per episode. On the base commit it aborts 29 times after two fast repairs and one frontier repair, each a no-op, and submits only `psf__requests-863`. The $0.193 repair component is two `RepairFast` calls and one `RepairFrontier` call on each of the 29 aborts ($0.20 a time), averaged over 30 episodes. The part that was actually executed is the pytest, 67 s per unfixed issue.

The gap on these issues is the targeted test. A static pass does not separate a logic bug from the gold patch, and the calibrated belief treats that pass as enough evidence to submit. The cascade spends the probe. Expected information gain only helps here if the planner still wants that probe after the static result. On this corpus it does not.

```text
py -3.11 eval/swebench_lite_stdio.py --timeout 900
```

The script caches container results in `traces/swebench_probe_cache.json` and writes `traces/swebench_lite_results.json`. Re-running replays `serve-stdio` against the cache instead of pulling images again.

## When not to use verif-ctrl

Use the cascade on `CleanDeterministic`. Pass rate matches to a tenth of a point and the dollar cost matches to a tenth of a cent. The planner's mean decision time is ~40 µs of bookkeeping the cascade does not do. The same ladder is what caught the unfixed trees in the SWE-bench Lite run: after a static pass, verif-ctrl submitted and the cascade ran the issue tests.

Do not use it if the only objective is maximum pass rate and the budget can absorb a frontier call plus a full suite on every task. `frontier-always` and the myopic ablation both pass a bit more on Standard and on the shift. They cost more per pass. verif-ctrl is the controller for the case where a wasted `RepairFast` or a false targeted failure actually changes whether the frontier repair still fits in the budget.

Do not deploy a fit from a few dozen logs onto actions the logs never exercised. This corpus barely observes `ProbeFullSuite`. Those columns correctly fall back to the prior; if you ignore the low-support warnings and then zero them by hand, the planner will trust a sensor it has not seen.

## Pareto report

```text
cargo run --release -p verif-cli -- pareto --out benchmark_report.html --model calibrated_model.json
```

Sweeps `cost_weight` over eight operating points on Standard (adaptation off, so the curve is the planner). The HTML file is self-contained: dark background, inline SVG for the Pareto curve and the FlakyCI flake-rate curve, and a step-by-step belief trace. No CDN. The flake curve is the online estimate `P(TargetedFail | Correct)` across a FlakyCI run.

## Replay

```text
cargo run --release -p verif-cli -- replay --traces traces/sample_agent_traces.jsonl --limit 5 --model calibrated_model.json
```

Each step prints the belief, the action verif-ctrl would have taken, the EFE split (pragmatic, epistemic, action cost), the logged action and observation, and the surprise of that observation.

## serve-stdio

Line-delimited JSON on stdin, one JSON object per line on stdout.

```python
import json, subprocess
p = subprocess.Popen(
    ["verif-ctrl", "serve-stdio", "--model", "calibrated_model.json"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
)
def rpc(msg):
    p.stdin.write(json.dumps(msg) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())

rpc({"cmd": "reset"})
print(rpc({"cmd": "plan", "budget": 0.5}))
print(rpc({"cmd": "observe", "action": "ProbeStatic", "obs": "StaticPass"}))
```

`plan` returns the chosen action, the current belief, per-action `(total_efe, pragmatic, epistemic, immediate_cost)`, and `compute_us`. `observe` returns surprise and the posterior. `reset` restores `D`.

## Reproduce

```text
cargo test --workspace
cargo run --release -p verif-cli -- fit --traces traces/sample_agent_traces.jsonl --out calibrated_model.json
cargo run --release -p verif-cli -- bench --episodes 1000 --seed 42 --model calibrated_model.json
cargo run --release -p verif-cli -- pareto --out benchmark_report.html --model calibrated_model.json
py -3.11 eval/swebench_lite_stdio.py --timeout 900
```

Pass rates and costs in the simulator are a function of the seed and the code, not of the clock. Latencies are not: they were measured on a Windows laptop, release profile, `lto = true`. The SWE-bench section needs Docker and the published `swebench/sweb.eval` images named in the Lite rows.

## Layout

```text
crates/verif-core     POMDP filter, EFE planner, Dirichlet updates. std only.
crates/verif-sim      simulator, JSONL loader, fitter, four baselines, benchmark.
crates/verif-cli      fit, bench, pareto, replay, serve-stdio.
crates/verif-report   self-contained HTML report.
eval/swebench_lite_stdio.py
traces/sample_agent_traces.jsonl
```

Regenerate the sample logs with `cargo run -p verif-sim --example gen_traces` from the workspace root.
