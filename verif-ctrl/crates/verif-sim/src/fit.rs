//! Offline calibration of `A`, `B_fast`, `D`, and per-action costs.
//!
//! Labeled steps use Laplace-smoothed maximum likelihood. Episodes that carry
//! only `final_outcome` get a 10-iteration forward-backward / EM pass on the
//! 8-state controlled HMM. Both are blended with the structural prior at
//! `prior_strength` pseudo-observations (default 2).

use verif_core::{
    predict, Action, Belief, Likelihood, ModelParams, PatchState, SolverRegime,
    StateMatrix, UtilityConfig, N_ACTION, N_OBS, N_REGIME, N_STATE,
};

use crate::log::{EpisodeRec, Outcome, ParsedStep};

const EM_ITERS: usize = 10;

#[derive(Clone, Debug)]
pub struct FitReport {
    pub episodes: usize,
    pub steps: usize,
    pub labeled_steps: usize,
    pub unlabeled_episodes: usize,
    pub prior_strength: f64,
    pub probe_flake: Vec<(String, f64, f64)>,
    pub probe_sensitivity: Vec<(String, String, f64)>,
    pub fast_fix_rate: f64,
    pub frontier_fix_rate: f64,
    pub fast_fix_prior: f64,
    pub warnings: Vec<String>,
    pub model: ModelParams,
    pub util: UtilityConfig,
}

impl FitReport {
    pub fn format_text(&self) -> String {
        let mut s = String::new();
        s.push_str("verif-ctrl calibration\n");
        s.push_str(&format!(
            "episodes: {}   steps: {}   labeled steps: {}   unlabeled episodes (EM): {}\n",
            self.episodes, self.steps, self.labeled_steps, self.unlabeled_episodes
        ));
        s.push_str(&format!(
            "prior strength: {:.1}    EM iterations: {EM_ITERS}\n\n",
            self.prior_strength
        ));
        s.push_str("probe flake  P(Fail | Correct)   [estimate, structural prior]\n");
        for (name, est, prior) in &self.probe_flake {
            s.push_str(&format!("  {name:<20} {est:8.4}   prior {prior:.4}\n"));
        }
        s.push('\n');
        s.push_str("probe sensitivity  P(Fail | bug class)\n");
        for (action, bug, p) in &self.probe_sensitivity {
            s.push_str(&format!("  {action:<20} {bug:<20} {p:.4}\n"));
        }
        s.push('\n');
        s.push_str(&format!(
            "RepairFast fix rate  P(Correct' | bug, FastCapable): {:.4}   (prior {:.4})\n",
            self.fast_fix_rate, self.fast_fix_prior
        ));
        s.push_str(&format!(
            "RepairFrontier fix rate (mean over regimes): {:.4}\n\n",
            self.frontier_fix_rate
        ));
        if self.warnings.is_empty() {
            s.push_str("low-support warnings: none\n");
        } else {
            s.push_str(&format!(
                "low-support warnings: {} (action, state) cells below 10 effective observations; blended back toward the structural prior\n",
                self.warnings.len()
            ));
            for w in self.warnings.iter().take(24) {
                s.push_str("  ");
                s.push_str(w);
                s.push('\n');
            }
            if self.warnings.len() > 24 {
                s.push_str(&format!(
                    "  ... {} more\n",
                    self.warnings.len() - 24
                ));
            }
        }
        s
    }
}

#[derive(Clone)]
struct Counts {
    n_a: Likelihood,
    support: [[f64; N_STATE]; N_ACTION],
    n_b: StateMatrix,
    support_b: [f64; N_STATE],
    n_d: Belief,
    cost: [f64; N_ACTION],
    latency: [f64; N_ACTION],
    n_cost: [f64; N_ACTION],
}

impl Counts {
    fn new() -> Self {
        Self {
            n_a: [[[0.0; N_STATE]; N_OBS]; N_ACTION],
            support: [[0.0; N_STATE]; N_ACTION],
            n_b: [[0.0; N_STATE]; N_STATE],
            support_b: [0.0; N_STATE],
            n_d: [0.0; N_STATE],
            cost: [0.0; N_ACTION],
            latency: [0.0; N_ACTION],
            n_cost: [0.0; N_ACTION],
        }
    }

    fn add_cost(&mut self, action: Action, cost: f64, latency: f64) {
        let u = action as usize;
        self.cost[u] += cost;
        self.latency[u] += latency;
        self.n_cost[u] += 1.0;
    }

    fn accumulate(&mut self, other: &Counts) {
        for u in 0..N_ACTION {
            for o in 0..N_OBS {
                for s in 0..N_STATE {
                    self.n_a[u][o][s] += other.n_a[u][o][s];
                }
            }
            for s in 0..N_STATE {
                self.support[u][s] += other.support[u][s];
            }
            self.cost[u] += other.cost[u];
            self.latency[u] += other.latency[u];
            self.n_cost[u] += other.n_cost[u];
        }
        for sp in 0..N_STATE {
            for s in 0..N_STATE {
                self.n_b[sp][s] += other.n_b[sp][s];
            }
        }
        for s in 0..N_STATE {
            self.support_b[s] += other.support_b[s];
            self.n_d[s] += other.n_d[s];
        }
    }
}

struct ParsedEpisode {
    steps: Vec<ParsedStep>,
    outcome: Outcome,
    fully_labeled: bool,
}

pub fn fit_episodes(
    episodes: &[EpisodeRec],
    prior_strength: f64,
    base_util: UtilityConfig,
) -> Result<FitReport, String> {
    let prior = ModelParams::structural_default();
    let mut parsed = Vec::with_capacity(episodes.len());
    let mut n_steps = 0;
    let mut n_labeled_steps = 0;
    for ep in episodes {
        let steps = ep.parsed_steps()?;
        let outcome = ep.outcome()?;
        n_steps += steps.len();
        let labeled = steps.iter().filter(|s| s.true_patch.is_some()).count();
        n_labeled_steps += labeled;
        let fully = !steps.is_empty() && labeled == steps.len();
        parsed.push(ParsedEpisode {
            steps,
            outcome,
            fully_labeled: fully,
        });
    }

    let mut supervised = Counts::new();
    let mut n_unlabeled = 0;
    for ep in &parsed {
        for step in &ep.steps {
            supervised.add_cost(step.action, step.cost_usd, step.latency_s);
        }
        if ep.fully_labeled {
            add_supervised(&prior, ep, &mut supervised);
        } else {
            n_unlabeled += 1;
        }
    }

    let mut params = prior.clone();
    let mut em_counts = Counts::new();
    if n_unlabeled > 0 {
        for iter in 0..EM_ITERS {
            em_counts = Counts::new();
            for ep in &parsed {
                if ep.fully_labeled || ep.steps.is_empty() {
                    continue;
                }
                e_step(&params, ep, &mut em_counts);
            }
            if iter + 1 < EM_ITERS {
                params = blend(&prior, &em_counts, prior_strength);
            }
        }
    }

    let mut total = supervised;
    total.accumulate(&em_counts);
    let model = blend(&prior, &total, prior_strength);
    model.validate().map_err(|e| format!("fitted model invalid: {e}"))?;

    let mut util = base_util;
    for u in 0..N_ACTION {
        if total.n_cost[u] > 0.0 {
            util.cost_usd[u] = total.cost[u] / total.n_cost[u];
            util.latency_s[u] = total.latency[u] / total.n_cost[u];
        }
    }

    let mut warnings = Vec::new();
    for u in 0..N_ACTION {
        let action = verif_core::ACTIONS[u];
        if action.is_terminal() {
            continue;
        }
        for s in 0..N_STATE {
            if total.support[u][s] < 10.0 {
                warnings.push(format!(
                    "{} | {} / {} : {:.1} effective obs",
                    action.as_str(),
                    verif_core::patch_of(s).as_str(),
                    verif_core::regime_of(s).as_str(),
                    total.support[u][s]
                ));
            }
        }
    }

    let probes = [
        Action::ProbeStatic,
        Action::ProbeTargetedTest,
        Action::ProbeFullSuite,
    ];
    let bugs = [
        PatchState::SyntaxTypeBug,
        PatchState::LocalLogicBug,
        PatchState::SystemicRegression,
    ];
    let mut probe_flake = Vec::new();
    let mut probe_sensitivity = Vec::new();
    for action in probes {
        probe_flake.push((
            action.as_str().to_string(),
            model.probe_flake_rate(action),
            prior.probe_flake_rate(action),
        ));
        let (_, fail) = action.probe_channels().unwrap();
        for bug in bugs {
            let s0 = verif_core::state_index(bug, SolverRegime::FastCapable);
            let s1 = verif_core::state_index(bug, SolverRegime::NeedsFrontier);
            let p = 0.5
                * (model.a[action as usize][fail as usize][s0]
                    + model.a[action as usize][fail as usize][s1]);
            probe_sensitivity.push((action.as_str().to_string(), bug.as_str().to_string(), p));
        }
    }

    Ok(FitReport {
        episodes: episodes.len(),
        steps: n_steps,
        labeled_steps: n_labeled_steps,
        unlabeled_episodes: n_unlabeled,
        prior_strength,
        probe_flake,
        probe_sensitivity,
        fast_fix_rate: model.fast_fix_rate_when_capable(),
        frontier_fix_rate: model.frontier_fix_rate(),
        fast_fix_prior: prior.fast_fix_rate_when_capable(),
        warnings,
        model,
        util,
    })
}

fn add_supervised(prior: &ModelParams, ep: &ParsedEpisode, counts: &mut Counts) {
    // Regime is unlabeled. Split each patch label by the structural regime prior.
    let reg = regime_prior(prior);
    let mut prev: Option<usize> = None;
    let mut gamma0 = [0.0; N_STATE];
    for (t, step) in ep.steps.iter().enumerate() {
        let Some(patch) = step.true_patch else {
            prev = None;
            continue;
        };
        let u = step.action as usize;
        let o = step.obs as usize;
        for r in 0..N_REGIME {
            let s = (patch as usize) * N_REGIME + r;
            let w = reg[r];
            counts.n_a[u][o][s] += w;
            counts.support[u][s] += w;
            if t == 0 {
                gamma0[s] += w;
            }
        }
        if step.action == Action::RepairFast {
            if let Some(prev_patch) = prev {
                for r0 in 0..N_REGIME {
                    for r1 in 0..N_REGIME {
                        let drift = if r0 == r1 { 0.99 } else { 0.01 };
                        let s_prev = prev_patch * N_REGIME + r0;
                        let s_next = (patch as usize) * N_REGIME + r1;
                        let w = reg[r0] * drift;
                        counts.n_b[s_next][s_prev] += w;
                        counts.support_b[s_prev] += w;
                    }
                }
            }
        }
        prev = Some(patch as usize);
    }
    let z: f64 = gamma0.iter().sum();
    if z > 0.0 {
        for s in 0..N_STATE {
            counts.n_d[s] += gamma0[s] / z;
        }
    }
}

fn regime_prior(prior: &ModelParams) -> [f64; N_REGIME] {
    let mut r = [0.0; N_REGIME];
    for s in 0..N_STATE {
        r[s % N_REGIME] += prior.d[s];
    }
    let z = r[0] + r[1];
    if z > 0.0 {
        r[0] /= z;
        r[1] /= z;
    } else {
        r = [0.5, 0.5];
    }
    r
}

fn e_step(model: &ModelParams, ep: &ParsedEpisode, counts: &mut Counts) {
    let t_len = ep.steps.len();
    if t_len == 0 {
        return;
    }
    // alpha[k] is the filtered distribution of s_k, k = 0..=T
    // s_0 ~ D; action t transitions s_t -> s_{t+1} and emits o_t from s_{t+1}.
    let mut alpha: Vec<Belief> = Vec::with_capacity(t_len + 1);
    alpha.push(model.d);
    for step in &ep.steps {
        let prev = alpha.last().unwrap();
        let pred = predict(model, step.action, prev);
        let mut post = [0.0; N_STATE];
        let mut z = 0.0;
        for s in 0..N_STATE {
            let like = model.a[step.action as usize][step.obs as usize][s];
            post[s] = like * pred[s];
            z += post[s];
        }
        if z < 1e-300 {
            // Illegal observation under A: treat the emission as missing.
            post = pred;
            z = post.iter().sum();
        }
        if z > 0.0 {
            for s in 0..N_STATE {
                post[s] /= z;
            }
        }
        alpha.push(post);
    }

    let mut beta = vec![[0.0; N_STATE]; t_len + 1];
    for s in 0..N_STATE {
        beta[t_len][s] = outcome_like(ep.outcome, s);
    }
    for t in (0..t_len).rev() {
        let step = &ep.steps[t];
        let u = step.action as usize;
        let o = step.obs as usize;
        let mut prev_b = [0.0; N_STATE];
        for s in 0..N_STATE {
            let mut sum = 0.0;
            for sp in 0..N_STATE {
                let like = model.a[u][o][sp];
                sum += model.b[u][sp][s] * like * beta[t + 1][sp];
            }
            prev_b[s] = sum;
        }
        // Renormalize to keep the backward message on a stable scale.
        // Gamma is renormalized explicitly below, so this does not bias ξ.
        let z: f64 = prev_b.iter().sum();
        if z > 0.0 {
            for s in 0..N_STATE {
                prev_b[s] /= z;
            }
        } else {
            prev_b = [1.0 / N_STATE as f64; N_STATE];
        }
        beta[t] = prev_b;
    }

    for k in 0..=t_len {
        let mut g = [0.0; N_STATE];
        let mut z = 0.0;
        for s in 0..N_STATE {
            g[s] = alpha[k][s] * beta[k][s];
            z += g[s];
        }
        if z <= 0.0 {
            continue;
        }
        for s in 0..N_STATE {
            g[s] /= z;
        }
        if k == 0 {
            for s in 0..N_STATE {
                counts.n_d[s] += g[s];
            }
        } else {
            let step = &ep.steps[k - 1];
            let u = step.action as usize;
            let o = step.obs as usize;
            for s in 0..N_STATE {
                counts.n_a[u][o][s] += g[s];
                counts.support[u][s] += g[s];
            }
        }
    }

    for t in 0..t_len {
        let step = &ep.steps[t];
        if step.action != Action::RepairFast {
            continue;
        }
        let u = step.action as usize;
        let o = step.obs as usize;
        let mut mass = 0.0;
        let mut xi = [[0.0; N_STATE]; N_STATE];
        for s in 0..N_STATE {
            for sp in 0..N_STATE {
                let v = alpha[t][s]
                    * model.b[u][sp][s]
                    * model.a[u][o][sp]
                    * beta[t + 1][sp];
                xi[sp][s] = v;
                mass += v;
            }
        }
        if mass <= 0.0 {
            continue;
        }
        for s in 0..N_STATE {
            for sp in 0..N_STATE {
                let w = xi[sp][s] / mass;
                counts.n_b[sp][s] += w;
                counts.support_b[s] += w;
            }
        }
    }
}

fn outcome_like(outcome: Outcome, state: usize) -> f64 {
    let correct = state / N_REGIME == 0;
    match outcome {
        Outcome::PassedCi => {
            if correct {
                0.97
            } else {
                0.03
            }
        }
        Outcome::FailedCi => {
            if correct {
                0.05
            } else {
                0.95
            }
        }
        Outcome::Aborted => 1.0,
    }
}

fn blend(prior: &ModelParams, counts: &Counts, strength: f64) -> ModelParams {
    let mut model = prior.clone();
    for u in 0..N_ACTION {
        for s in 0..N_STATE {
            let n = counts.support[u][s];
            let denom = n + strength;
            if denom <= 0.0 {
                continue;
            }
            for o in 0..N_OBS {
                model.a[u][o][s] =
                    (counts.n_a[u][o][s] + strength * prior.a[u][o][s]) / denom;
            }
        }
    }
    let u = Action::RepairFast as usize;
    for s in 0..N_STATE {
        let n = counts.support_b[s];
        let denom = n + strength;
        if denom <= 0.0 {
            continue;
        }
        for sp in 0..N_STATE {
            model.b[u][sp][s] = (counts.n_b[sp][s] + strength * prior.b[u][sp][s]) / denom;
        }
    }
    let n_d: f64 = counts.n_d.iter().sum();
    let denom = n_d + strength;
    if denom > 0.0 {
        for s in 0..N_STATE {
            model.d[s] = (counts.n_d[s] + strength * prior.d[s]) / denom;
        }
    }
    model.sync_counts_from_probs();
    // Re-scale Dirichlet counts so the data's effective sample size is kept
    // on top of the structural concentration, not thrown away by sync.
    // `sync_counts_from_probs` resets concentration to the structural default,
    // which is what online adaptation should start from after a fit.
    model.rebuild_cache();
    model
}
