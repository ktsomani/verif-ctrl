//! Seeded evaluation harness: four regimes, five controllers, one stress test.

use verif_core::{
    patch_marginal, regime_marginal, Action, Controller, ModelParams, PatchState,     UtilityConfig, N_STATE,
};

use crate::fit::fit_episodes;
use crate::log::{EpisodeRec, Outcome, StepRec};
use crate::policy::{
    miscalibrated_pair, seed_for, FrontierAlways, MyopicPolicy, Policy, StaticCascade,
    ThompsonBandit, VerifPolicy,
};
use crate::world::{RegimeKind, World};

/// Dollar budget for the published benchmark. One frontier repair is $0.18,
/// so a controller that spends two fast repairs before escalating cannot
/// finish a hard defect inside the budget. A controller that escalates on
/// the first informative probe can.
pub const BENCH_BUDGET_USD: f64 = 0.24;
pub const BENCH_MAX_STEPS: u32 = 8;

#[derive(Clone, Debug)]
pub struct Metrics {
    pub name: String,
    pub regime: String,
    pub episodes: usize,
    pub passes: usize,
    pub buggy_submits: usize,
    pub aborts: usize,
    pub total_cost: f64,
    pub total_latency_s: f64,
    pub mean_us: f64,
    pub p99_us: f64,
}

impl Metrics {
    pub fn pass_pct(&self) -> f64 {
        100.0 * self.passes as f64 / self.episodes.max(1) as f64
    }
    pub fn buggy_pct(&self) -> f64 {
        100.0 * self.buggy_submits as f64 / self.episodes.max(1) as f64
    }
    pub fn cost_per_pass(&self) -> f64 {
        if self.passes == 0 {
            f64::INFINITY
        } else {
            self.total_cost / self.passes as f64
        }
    }
    pub fn seconds_per_pass(&self) -> f64 {
        if self.passes == 0 {
            f64::INFINITY
        } else {
            self.total_latency_s / self.passes as f64
        }
    }
}

#[derive(Clone, Debug)]
pub struct ParetoPoint {
    pub cost_weight: f64,
    pub pass_pct: f64,
    pub cost_per_pass: f64,
    pub seconds_per_pass: f64,
}

#[derive(Clone, Debug)]
pub struct FlakePoint {
    pub episode: u32,
    pub flake: f64,
}

#[derive(Clone, Debug)]
pub struct BeliefStep {
    pub step: usize,
    pub belief: [f64; N_STATE],
    pub chosen: String,
    pub logged_action: String,
    pub obs: String,
    pub surprise: f64,
    pub pragmatic: f64,
    pub epistemic: f64,
    pub total_efe: f64,
}

pub struct BenchOutput {
    pub markdown: String,
    pub rows: Vec<Metrics>,
}

pub fn run_benchmark(
    episodes: usize,
    seed: u64,
    model: ModelParams,
    util: UtilityConfig,
) -> Result<BenchOutput, String> {
    let mut rows = Vec::new();
    for kind in RegimeKind::all() {
        rows.extend(eval_regime(kind, episodes, seed, model.clone(), util.clone(), BENCH_BUDGET_USD));
    }
    let stress = stress_test(episodes.min(400), seed, &util)?;
    rows.extend(stress.rows.clone());
    let markdown = render_markdown(&rows, &stress.note);
    Ok(BenchOutput { markdown, rows })
}

struct Stress {
    rows: Vec<Metrics>,
    note: String,
}

fn stress_test(episodes: usize, seed: u64, util: &UtilityConfig) -> Result<Stress, String> {
    let logs = collect_logs(RegimeKind::Standard, 100, seed ^ 0xA11CE, util, 1.0);
    let fitted = fit_episodes(&logs, 2.0, util.clone())?;
    let (mis_m, mis_u) = miscalibrated_pair();
    // Keep the evaluation prices identical so the gap is the generative model.
    let mut mis_u = mis_u;
    mis_u.cost_weight = util.cost_weight;
    mis_u.latency_weight = util.latency_weight;
    let mut fit_u = fitted.util;
    fit_u.cost_weight = util.cost_weight;
    fit_u.latency_weight = util.latency_weight;
    fit_u.gamma = util.gamma;
    fit_u.beta = util.beta;
    fit_u.horizon = util.horizon;

    let mis = eval_one(
        "miscalibrated-prior",
        RegimeKind::Standard,
        episodes,
        seed ^ 0x51CE,
        mis_m,
        mis_u,
        false,
        BENCH_BUDGET_USD,
        false,
    );
    let fit = eval_one(
        "fitted-on-100",
        RegimeKind::Standard,
        episodes,
        seed ^ 0x51CE,
        fitted.model,
        fit_u,
        false,
        BENCH_BUDGET_USD,
        false,
    );
    let note = format!(
        "Miscalibrated-prior stress test (Standard, {episodes} episodes, adaptation off, same prices). Fit on 100 labeled Standard episodes. Pass rate {:.1}% → {:.1}%. Buggy-submit rate {:.1}% → {:.1}%. Amortized $/pass {} → {} (the miscalibrated prior submits early, so its dollars-per-pass look small while it ships defects).",
        mis.pass_pct(),
        fit.pass_pct(),
        mis.buggy_pct(),
        fit.buggy_pct(),
        fmt_money(mis.cost_per_pass()),
        fmt_money(fit.cost_per_pass()),
    );
    Ok(Stress {
        rows: vec![mis, fit],
        note,
    })
}

fn eval_regime(
    kind: RegimeKind,
    episodes: usize,
    seed: u64,
    model: ModelParams,
    util: UtilityConfig,
    budget: f64,
) -> Vec<Metrics> {
    let mut rows = Vec::new();
    rows.push(eval_one(
        "verif-ctrl",
        kind,
        episodes,
        seed,
        model.clone(),
        util.clone(),
        true,
        budget,
        false,
    ));
    rows.push(eval_one(
        "myopic-efe",
        kind,
        episodes,
        seed,
        model.clone(),
        util.clone(),
        false,
        budget,
        true,
    ));
    rows.push(eval_cascade(kind, episodes, seed, &util, budget));
    rows.push(eval_frontier(kind, episodes, seed, &util, budget));
    rows.push(eval_thompson(kind, episodes, seed, &util, budget));
    rows
}

fn eval_one(
    name: &str,
    kind: RegimeKind,
    episodes: usize,
    seed: u64,
    model: ModelParams,
    util: UtilityConfig,
    adapt: bool,
    budget: f64,
    myopic: bool,
) -> Metrics {
    let mut policy: Box<dyn Policy> = if myopic {
        Box::new(MyopicPolicy::new(model, util.clone()))
    } else {
        Box::new(VerifPolicy::new(model, util.clone(), adapt))
    };
    run_policy(name, kind, episodes, seed, policy.as_mut(), &util, budget)
}

fn eval_cascade(kind: RegimeKind, episodes: usize, seed: u64, util: &UtilityConfig, budget: f64) -> Metrics {
    let mut policy = StaticCascade::new();
    run_policy("static-cascade", kind, episodes, seed, &mut policy, util, budget)
}

fn eval_frontier(kind: RegimeKind, episodes: usize, seed: u64, util: &UtilityConfig, budget: f64) -> Metrics {
    let mut policy = FrontierAlways::new();
    run_policy("frontier-always", kind, episodes, seed, &mut policy, util, budget)
}

fn eval_thompson(kind: RegimeKind, episodes: usize, seed: u64, util: &UtilityConfig, budget: f64) -> Metrics {
    let mut policy = ThompsonBandit::new(seed_for(seed, kind.id(), 0, 7));
    run_policy("thompson-bandit", kind, episodes, seed, &mut policy, util, budget)
}

fn run_policy(
    name: &str,
    kind: RegimeKind,
    episodes: usize,
    seed: u64,
    policy: &mut dyn Policy,
    util: &UtilityConfig,
    budget: f64,
) -> Metrics {
    let mut world = World::new(kind, util);
    let mut passes = 0;
    let mut buggy = 0;
    let mut aborts = 0;
    let mut total_cost = 0.0;
    let mut total_lat = 0.0;
    let mut us = Vec::new();
    for ep in 0..episodes {
        let ep_seed = seed_for(seed, kind.id(), ep as u64, 1);
        world.begin_indexed(ep_seed, ep, episodes);
        policy.reset_episode();
        let outcome = run_episode(policy, &mut world, budget, BENCH_MAX_STEPS);
        total_cost += outcome.cost;
        total_lat += outcome.latency;
        us.extend(outcome.decision_us);
        match outcome.label {
            Outcome::PassedCi => passes += 1,
            Outcome::FailedCi => buggy += 1,
            Outcome::Aborted => aborts += 1,
        }
    }
    let (mean_us, p99_us) = summarize_latency(&mut us);
    Metrics {
        name: name.to_string(),
        regime: kind.as_str().to_string(),
        episodes,
        passes,
        buggy_submits: buggy,
        aborts,
        total_cost,
        total_latency_s: total_lat,
        mean_us,
        p99_us,
    }
}

struct Roll {
    label: Outcome,
    cost: f64,
    latency: f64,
    decision_us: Vec<f64>,
}

fn run_episode(policy: &mut dyn Policy, world: &mut World, budget: f64, max_steps: u32) -> Roll {
    let mut cost = 0.0;
    let mut latency = 0.0;
    let mut decision_us = Vec::new();
    let mut label = Outcome::Aborted;
    for step in 0..max_steps {
        let steps_left = max_steps - step;
        let remaining = (budget - cost).max(0.0);
        let action = policy.act(remaining, steps_left);
        decision_us.push(policy.last_decision_us());
        if action == Action::SubmitPatch {
            label = if world.patch() == PatchState::Correct {
                Outcome::PassedCi
            } else {
                Outcome::FailedCi
            };
            break;
        }
        if action == Action::AbortEscalate {
            label = Outcome::Aborted;
            break;
        }
        let price = world.cost_usd[action as usize];
        if price > remaining + 1e-12 {
            label = Outcome::Aborted;
            break;
        }
        let (obs, c, l) = world.step(action);
        cost += c;
        latency += l;
        policy.observe(action, obs);
    }
    policy.end_episode(label);
    Roll {
        label,
        cost,
        latency,
        decision_us,
    }
}

fn summarize_latency(us: &mut [f64]) -> (f64, f64) {
    if us.is_empty() {
        return (0.0, 0.0);
    }
    let sum: f64 = us.iter().sum();
    let mean = sum / us.len() as f64;
    us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((us.len() as f64) * 0.99).ceil() as usize;
    let idx = rank.saturating_sub(1).min(us.len() - 1);
    (mean, us[idx])
}

pub fn render_markdown(rows: &[Metrics], stress_note: &str) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Budget ${BENCH_BUDGET_USD:.2} per episode, max {BENCH_MAX_STEPS} steps. $/pass and s/pass are amortized (total spend / passes).\n\n"
    ));
    for kind in RegimeKind::all() {
        out.push_str(&format!("### {}\n\n", kind.as_str()));
        out.push_str(&table_header());
        for row in rows.iter().filter(|r| r.regime == kind.as_str() && is_main(r)) {
            out.push_str(&table_row(row));
        }
        out.push('\n');
    }
    out.push_str("### Miscalibrated prior vs fit\n\n");
    out.push_str(&table_header());
    for row in rows.iter().filter(|r| !is_main(r)) {
        out.push_str(&table_row(row));
    }
    out.push('\n');
    out.push_str(stress_note);
    out.push_str("\n\n");
    out.push_str(&honest_summary(rows));
    out
}

fn is_main(row: &Metrics) -> bool {
    matches!(
        row.name.as_str(),
        "verif-ctrl" | "myopic-efe" | "static-cascade" | "frontier-always" | "thompson-bandit"
    )
}

fn table_header() -> String {
    "\
| Controller         |   Pass % |    Buggy % |     $ / pass |   s / pass |    Mean µs |     p99 µs |
|--------------------|----------|------------|--------------|------------|------------|------------|
"
    .to_string()
}

fn table_row(m: &Metrics) -> String {
    format!(
        "| {:<18} | {:>8.1} | {:>10.1} | {:>12} | {:>10.2} | {:>10.2} | {:>10.2} |\n",
        m.name,
        m.pass_pct(),
        m.buggy_pct(),
        fmt_money(m.cost_per_pass()),
        finite_or(m.seconds_per_pass()),
        m.mean_us,
        m.p99_us
    )
}

fn finite_or(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        f64::NAN
    }
}

fn fmt_money(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.4}")
    } else {
        "inf".into()
    }
}

fn honest_summary(rows: &[Metrics]) -> String {
    let mut s = String::from("### Honest failure-mode & trade-off summary\n\n");
    for kind in RegimeKind::all() {
        let Some(v) = find(rows, "verif-ctrl", kind.as_str()) else {
            continue;
        };
        let Some(c) = find(rows, "static-cascade", kind.as_str()) else {
            continue;
        };
        let pass_delta = v.pass_pct() - c.pass_pct();
        let cost_ratio = if c.cost_per_pass().is_finite() && c.cost_per_pass() > 0.0 && v.cost_per_pass().is_finite()
        {
            v.cost_per_pass() / c.cost_per_pass()
        } else {
            f64::NAN
        };
        let verdict = verdict_line(kind, pass_delta, cost_ratio);
        s.push_str(&format!(
            "- **{}**: verif-ctrl pass {:.1}% vs cascade {:.1}% (Δ {pass_delta:+.1} pp), $/pass {} vs {} (ratio {}). {}\n",
            kind.as_str(),
            v.pass_pct(),
            c.pass_pct(),
            fmt_money(v.cost_per_pass()),
            fmt_money(c.cost_per_pass()),
            if cost_ratio.is_finite() {
                format!("{cost_ratio:.2}")
            } else {
                "n/a".into()
            },
            verdict
        ));
    }
    s.push_str(
        "\nStatic-cascade is the right comparison, not frontier-always. \
         Frontier-always buys pass rate with a full suite and a frontier repair on almost every task; \
         that is a cost ceiling, not a competitive policy on clean repos. \
         Thompson sampling has no belief state, so it cannot represent \"this repo needs the frontier solver\". \
         The myopic ablation (β = 0, H = 1) keeps the same generative model and drops the look-ahead that makes information instrumentally valuable.\n",
    );
    s
}

fn verdict_line(kind: RegimeKind, pass_delta: f64, cost_ratio: f64) -> &'static str {
    let cheaper = cost_ratio < 0.90;
    let similar_cost = cost_ratio > 0.90 && cost_ratio < 1.12;
    let similar_pass = pass_delta.abs() < 3.0;
    match kind {
        RegimeKind::CleanDeterministic => {
            if pass_delta < -5.0 {
                "Cascade wins on pass rate. Sharp deterministic tests do not need a belief-state controller."
            } else if similar_pass && (similar_cost || cost_ratio < 1.15) {
                "Tie / marginal. A static cascade is already near-optimal; the POMDP is not worth the complexity on this regime."
            } else if cheaper && pass_delta > -3.0 {
                "Marginal cost edge only. Not a reason to deploy the planner."
            } else {
                "Cascade matches or beats verif-ctrl here. Do not use the planner on this regime."
            }
        }
        RegimeKind::FlakyCI => {
            if pass_delta > 3.0 || cheaper {
                "Clear win. Targeted tests lie, the cascade treats every fail as a defect and spends the repair budget, and the Dirichlet update stops doing that."
            } else if similar_pass && similar_cost {
                "No material gain once the cascade is already conservative about targeted failures."
            } else {
                "Mixed. Read the pass rate and the amortized cost together before preferring the planner."
            }
        }
        RegimeKind::HardRepoShift => {
            if cheaper && similar_pass {
                "Cost-per-pass win at a matched pass rate. At the midpoint the base rate flips to NeedsFrontier; the pooled prior stops paying for RepairFast attempts the cascade still makes, and wall-clock per pass falls with them."
            } else if pass_delta > 3.0 && (cheaper || cost_ratio < 1.1) {
                "Clear win under the shift. After the midpoint the task base rate flips to NeedsFrontier; verif-ctrl stops buying RepairFast attempts the budget punishes."
            } else if similar_pass && similar_cost {
                "The shift was too cheap to matter: both policies can afford a wasted fast repair and still call the frontier solver."
            } else {
                "Partial. Regime tracking moved one of the two metrics and not the other."
            }
        }
        RegimeKind::Standard => {
            if pass_delta > 3.0 && (cheaper || cost_ratio < 1.05) {
                "Ahead on the mixed workload: higher pass rate and lower amortized $/pass than the fixed cascade."
            } else if pass_delta > 3.0 || cheaper {
                "Higher pass rate than the cascade. Compare amortized $/pass before calling it cheaper: a policy that only finishes easy tasks can post a low $/pass."
            } else if similar_pass && similar_cost {
                "Tie on the stationary mixture. The cascade's fixed ladder is enough when the base rate does not move."
            } else {
                "Close. The mixture does not by itself justify the controller."
            }
        }
    }
}

fn find<'a>(rows: &'a [Metrics], name: &str, regime: &str) -> Option<&'a Metrics> {
    rows.iter().find(|r| r.name == name && r.regime == regime)
}

pub fn sweep_cost_weight(
    model: &ModelParams,
    util: &UtilityConfig,
    episodes: usize,
    seed: u64,
) -> Vec<ParetoPoint> {
    // Eight operating points. Dollar weights have to get large before they
    // compete with latency × the +10/−18 terminal gap; the upper end is
    // where the planner starts refusing RepairFrontier.
    const WEIGHTS: [f64; 8] = [0.5, 1.0, 4.0, 15.0, 40.0, 100.0, 250.0, 600.0];
    let mut points = Vec::with_capacity(WEIGHTS.len());
    for w in WEIGHTS {
        let mut u = util.clone();
        u.cost_weight = w;
        let m = eval_one(
            "verif-ctrl",
            RegimeKind::Standard,
            episodes,
            seed ^ 0x0C057,
            model.clone(),
            u,
            false,
            BENCH_BUDGET_USD,
            false,
        );
        points.push(ParetoPoint {
            cost_weight: w,
            pass_pct: m.pass_pct(),
            cost_per_pass: m.cost_per_pass(),
            seconds_per_pass: m.seconds_per_pass(),
        });
    }
    points
}

pub fn flaky_adaptation_curve(
    model: &ModelParams,
    util: &UtilityConfig,
    episodes: usize,
    seed: u64,
) -> Vec<FlakePoint> {
    let mut policy = VerifPolicy::new(model.clone(), util.clone(), true);
    let mut world = World::new(RegimeKind::FlakyCI, util);
    let mut curve = Vec::with_capacity(episodes);
    for ep in 0..episodes {
        let ep_seed = seed_for(seed, RegimeKind::FlakyCI.id(), ep as u64, 3);
        world.begin_indexed(ep_seed, ep, episodes);
        policy.reset_episode();
        let _ = run_episode(&mut policy, &mut world, BENCH_BUDGET_USD, BENCH_MAX_STEPS);
        curve.push(FlakePoint {
            episode: ep as u32,
            flake: policy.flake_rate,
        });
    }
    curve
}

pub fn sample_belief_trace(
    model: &ModelParams,
    util: &UtilityConfig,
    seed: u64,
) -> Vec<BeliefStep> {
    // One scripted Standard episode, replaying the cascade's actions through
    // the filter so the report shows belief, surprise, and the EFE split.
    let logs = collect_logs(RegimeKind::Standard, 1, seed ^ 0xBEEF, util, 1.0);
    let mut ctrl = Controller::new(model.clone(), util.clone());
    let mut steps = Vec::new();
    let Some(ep) = logs.first() else {
        return steps;
    };
    let Ok(parsed) = ep.parsed_steps() else {
        return steps;
    };
    for (i, step) in parsed.iter().enumerate() {
        let trace = ctrl.plan(BENCH_BUDGET_USD, BENCH_MAX_STEPS.saturating_sub(i as u32));
        let ev = trace.evals[trace.chosen as usize];
        let surprise = ctrl.observe(step.action, step.obs);
        steps.push(BeliefStep {
            step: i,
            belief: trace.belief,
            chosen: trace.chosen.as_str().to_string(),
            logged_action: step.action.as_str().to_string(),
            obs: step.obs.as_str().to_string(),
            surprise,
            pragmatic: ev.pragmatic,
            epistemic: ev.epistemic,
            total_efe: ev.total_efe,
        });
    }
    steps
}

pub fn replay_text(
    model: &ModelParams,
    util: &UtilityConfig,
    episodes: &[EpisodeRec],
    limit: usize,
) -> Result<String, String> {
    let mut out = String::new();
    for ep in episodes.iter().take(limit) {
        let steps = ep.parsed_steps()?;
        let mut ctrl = Controller::new(model.clone(), util.clone());
        out.push_str(&format!(
            "episode {}  repo {}  outcome {}\n",
            ep.episode_id, ep.repo_tag, ep.final_outcome
        ));
        for (i, step) in steps.iter().enumerate() {
            let trace = ctrl.plan(1.0, 8u32.saturating_sub(i as u32).max(1));
            let ev = trace.evals[trace.chosen as usize];
            let pm = patch_marginal(&trace.belief);
            let rm = regime_marginal(&trace.belief);
            out.push_str(&format!(
                "  step {i}  belief P(C)={:.3} P(syntax)={:.3} P(local)={:.3} P(sys)={:.3} P(NeedsFrontier)={:.3}\n",
                pm[0], pm[1], pm[2], pm[3], rm[1]
            ));
            out.push_str(&format!(
                "    plan {}  EFE={:.3}  pragmatic={:.3}  epistemic={:.3}  cost={:.3}\n",
                trace.chosen.as_str(),
                ev.total_efe,
                ev.pragmatic,
                ev.epistemic,
                ev.immediate_cost
            ));
            let surprise = ctrl.observe(step.action, step.obs);
            out.push_str(&format!(
                "    logged {} → {}  surprise F={:.3}  posterior P(C)={:.3} P(NeedsFrontier)={:.3}\n",
                step.action.as_str(),
                step.obs.as_str(),
                surprise,
                ctrl.prob_correct(),
                ctrl.prob_needs_frontier()
            ));
        }
        out.push('\n');
    }
    Ok(out)
}

const REPOS: [&str; 6] = [
    "payments-api",
    "compiler-rs",
    "web-frontend",
    "data-pipeline",
    "auth-service",
    "batch-worker",
];

pub fn generate_sample_episodes(n: usize, seed: u64, util: &UtilityConfig) -> Vec<EpisodeRec> {
    let mut episodes = Vec::with_capacity(n);
    for i in 0..n {
        let kind = match i % 5 {
            0 => RegimeKind::CleanDeterministic,
            1 | 2 => RegimeKind::Standard,
            3 => RegimeKind::FlakyCI,
            _ => RegimeKind::HardRepoShift,
        };
        let label = i % 10 < 7;
        let mut batch = collect_logs(kind, 1, seed_for(seed, kind.id(), i as u64, 11), util, if label { 1.0 } else { 0.0 });
        if let Some(ep) = batch.pop() {
            let mut ep = ep;
            ep.episode_id = format!("ep{i:03}");
            ep.repo_tag = REPOS[i % REPOS.len()].to_string();
            // HardRepoShift's flip is at episode index 500 inside one regime
            // run. For the corpus, cycle the index so both base rates appear.
            episodes.push(ep);
        }
    }
    // Single-episode collects above all use index 0, so they miss the
    // post-shift base rate. Overwrite the tail with episodes that start at 500.
    if n >= 8 {
        let hard = collect_logs_from(RegimeKind::HardRepoShift, 8, seed ^ 0x555, util, 0.5, 500);
        for (k, ep) in hard.into_iter().enumerate() {
            let idx = n - 8 + k;
            let id = episodes[idx].episode_id.clone();
            let repo = episodes[idx].repo_tag.clone();
            let mut ep = ep;
            ep.episode_id = id;
            ep.repo_tag = repo;
            episodes[idx] = ep;
        }
    }
    episodes
}

fn collect_logs(
    kind: RegimeKind,
    n: usize,
    seed: u64,
    util: &UtilityConfig,
    label_prob: f64,
) -> Vec<EpisodeRec> {
    collect_logs_from(kind, n, seed, util, label_prob, 0)
}

fn collect_logs_from(
    kind: RegimeKind,
    n: usize,
    seed: u64,
    util: &UtilityConfig,
    label_prob: f64,
    episode_origin: usize,
) -> Vec<EpisodeRec> {
    let mut policy = StaticCascade::new();
    let mut world = World::new(kind, util);
    let mut rng = crate::rng::Rng::new(seed ^ 0x1234);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let episode = episode_origin + i;
        let ep_seed = seed_for(seed, kind.id(), episode as u64, 21);
        let run_len = (episode_origin + n).max(2);
        world.begin_indexed(ep_seed, episode, run_len);
        policy.reset_episode();
        let label = rng.f64() < label_prob;
        let mut steps = Vec::new();
        let mut cost_acc = 0.0;
        let mut label_out = Outcome::Aborted;
        for step in 0..BENCH_MAX_STEPS {
            let steps_left = BENCH_MAX_STEPS - step;
            let remaining = (BENCH_BUDGET_USD - cost_acc).max(0.0);
            let action = policy.act(remaining, steps_left);
            if action.is_terminal() {
                label_out = if action == Action::SubmitPatch {
                    if world.patch() == PatchState::Correct {
                        Outcome::PassedCi
                    } else {
                        Outcome::FailedCi
                    }
                } else {
                    Outcome::Aborted
                };
                break;
            }
            let price = world.cost_usd[action as usize];
            if price > remaining + 1e-12 {
                label_out = Outcome::Aborted;
                break;
            }
            let (obs, c, l) = world.step(action);
            cost_acc += c;
            let true_patch = if label {
                Some(world.patch().as_str().to_string())
            } else {
                None
            };
            steps.push(StepRec {
                action: action.as_str().to_string(),
                obs: obs.as_str().to_string(),
                cost_usd: c,
                latency_s: l,
                true_patch_state: true_patch,
            });
            policy.observe(action, obs);
        }
        policy.end_episode(label_out);
        out.push(EpisodeRec {
            episode_id: format!("ep{episode:03}"),
            repo_tag: REPOS[episode % REPOS.len()].to_string(),
            steps,
            final_outcome: label_out.as_str().to_string(),
        });
    }
    out
}

