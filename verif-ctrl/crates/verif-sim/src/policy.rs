//! Evaluation policies on a shared interface.
//!
//! `verif-ctrl` is the finite-horizon Expected Free Energy controller with
//! online Dirichlet adaptation. The other four are competitive baselines:
//! a budget-blind engineering cascade, an always-frontier policy, a stateless
//! Beta-Bernoulli Thompson sampler, and a myopic ablation (β = 0, H = 1).

use verif_core::{
    regime_marginal, Action, Belief, Controller, ModelParams, Observation, PatchState,
    UtilityConfig, N_STATE,
};

use crate::log::Outcome;
use crate::rng::{mix_seed, Rng};

pub trait Policy {
    fn reset_episode(&mut self);
    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action;
    fn observe(&mut self, action: Action, obs: Observation);
    fn end_episode(&mut self, outcome: Outcome);
    fn last_decision_us(&self) -> f64;
}

pub struct VerifPolicy {
    ctrl: Controller,
    /// Patch base rate is not re-estimated from the terminal belief: that
    /// belief is usually Correct after a successful repair, and writing it
    /// back into `D` makes the next episode look already solved.
    patch_prior: [f64; 4],
    regime_counts: [f64; 2],
    probes: Vec<(u32, Action, Observation)>,
    step: u32,
    last_repair_step: u32,
    fast_pre: Option<Belief>,
    used_frontier: bool,
    adapt: bool,
    last_us: f64,
    pub flake_rate: f64,
}

impl VerifPolicy {
    pub fn new(model: ModelParams, util: UtilityConfig, adapt: bool) -> Self {
        let mut patch_prior = [0.0; 4];
        let mut regime_counts = [0.0; 2];
        for s in 0..N_STATE {
            patch_prior[s / 2] += model.d[s];
            regime_counts[s % 2] += 40.0 * model.d[s];
        }
        let flake = model.probe_flake_rate(Action::ProbeTargetedTest);
        let ctrl = Controller::new(model, util);
        Self {
            ctrl,
            patch_prior,
            regime_counts,
            probes: Vec::new(),
            step: 0,
            last_repair_step: 0,
            fast_pre: None,
            used_frontier: false,
            adapt,
            last_us: 0.0,
            flake_rate: flake,
        }
    }

}

impl Policy for VerifPolicy {
    fn reset_episode(&mut self) {
        self.ctrl.reset();
        self.probes.clear();
        self.step = 0;
        self.last_repair_step = 0;
        self.fast_pre = None;
        self.used_frontier = false;
    }

    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action {
        let trace = self.ctrl.plan(budget_usd, steps_left);
        self.last_us = trace.compute_ns as f64 / 1_000.0;
        trace.chosen
    }

    fn observe(&mut self, action: Action, obs: Observation) {
        if action == Action::RepairFast && self.fast_pre.is_none() {
            self.fast_pre = Some(self.ctrl.belief);
        }
        if action == Action::RepairFrontier {
            self.used_frontier = true;
        }
        self.ctrl.observe(action, obs);
        if action.is_probe() {
            self.probes.push((self.step, action, obs));
        }
        if action.is_repair() {
            self.last_repair_step = self.step + 1;
        }
        self.step += 1;
    }

    fn end_episode(&mut self, outcome: Outcome) {
        if !self.adapt {
            return;
        }
        // Lower concentration so a shift in flake rate or repair effectiveness
        // can move the posterior mean within a few hundred episodes.
        // Slow exponential decay of effective sample size. A per-episode
        // factor near 0.996 wipes a concentration of ~50 within a thousand
        // episodes and the likelihood degenerates; 0.999 keeps a few hundred
        // episodes of memory, which is enough to track the flaky-CI shift.
        self.ctrl.model.forget_concentration(0.999);
        if outcome == Outcome::PassedCi {
            let reg = regime_marginal(&self.ctrl.belief);
            for (step, action, obs) in &self.probes {
                if *step >= self.last_repair_step {
                    self.ctrl.model.adapt_emission_patch(
                        *action,
                        *obs,
                        PatchState::Correct,
                        reg,
                        1.0,
                        1.0,
                    );
                }
            }
        }
        if let Some(pre) = self.fast_pre.take() {
            if !self.used_frontier {
                let next = if outcome == Outcome::PassedCi {
                    let mut reg = [0.0; 2];
                    for s in 0..N_STATE {
                        reg[s % 2] += pre[s];
                    }
                    let z = reg[0] + reg[1];
                    let mut next = [0.0; N_STATE];
                    if z > 0.0 {
                        next[0] = reg[0] / z;
                        next[1] = reg[1] / z;
                    }
                    next
                } else {
                    self.ctrl.belief
                };
                self.ctrl
                    .model
                    .adapt_fast_transition(&pre, &next, 0.15, 1.0);
            }
        }
        let reg = regime_marginal(&self.ctrl.belief);
        self.regime_counts[0] = self.regime_counts[0] * 0.985 + reg[0];
        self.regime_counts[1] = self.regime_counts[1] * 0.985 + reg[1];
        let z = self.regime_counts[0] + self.regime_counts[1];
        if z > 0.0 {
            for s in 0..N_STATE {
                self.ctrl.model.d[s] =
                    self.patch_prior[s / 2] * self.regime_counts[s % 2] / z;
            }
        }
        self.flake_rate = self
            .ctrl
            .model
            .probe_flake_rate(Action::ProbeTargetedTest);
    }

    fn last_decision_us(&self) -> f64 {
        self.last_us
    }
}

pub struct MyopicPolicy {
    inner: VerifPolicy,
}

impl MyopicPolicy {
    pub fn new(model: ModelParams, mut util: UtilityConfig) -> Self {
        util.beta = 0.0;
        util.horizon = 1;
        Self {
            inner: VerifPolicy::new(model, util, false),
        }
    }
}

impl Policy for MyopicPolicy {
    fn reset_episode(&mut self) {
        self.inner.reset_episode();
    }
    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action {
        self.inner.act(budget_usd, steps_left)
    }
    fn observe(&mut self, action: Action, obs: Observation) {
        self.inner.observe(action, obs);
    }
    fn end_episode(&mut self, outcome: Outcome) {
        self.inner.end_episode(outcome);
    }
    fn last_decision_us(&self) -> f64 {
        self.inner.last_decision_us()
    }
}

/// ProbeStatic → ProbeTargetedTest → submit on pass.
/// On a failure: up to two RepairFast, then RepairFrontier, then retest.
/// Not budget-aware beyond "can I pay for the action I am about to take".
pub struct StaticCascade {
    fast_used: u8,
    frontier_used: u8,
    retest: Action,
    last_obs: Option<Observation>,
    last_us: f64,
}

impl StaticCascade {
    pub fn new() -> Self {
        Self {
            fast_used: 0,
            frontier_used: 0,
            retest: Action::ProbeStatic,
            last_obs: None,
            last_us: 0.0,
        }
    }

    fn decide(&mut self, budget: f64, steps_left: u32) -> Action {
        if steps_left <= 1 {
            return if matches!(self.last_obs, Some(o) if o.is_pass()) {
                Action::SubmitPatch
            } else {
                Action::AbortEscalate
            };
        }
        let Some(obs) = self.last_obs else {
            return Action::ProbeStatic;
        };
        match obs {
            Observation::StaticPass => Action::ProbeTargetedTest,
            Observation::TargetedPass | Observation::FullPass => Action::SubmitPatch,
            Observation::StaticFail | Observation::TargetedFail | Observation::FullFail => {
                self.repair(budget)
            }
            Observation::RepairApplied | Observation::RepairNoOp => self.retest,
        }
    }

    fn repair(&mut self, budget: f64) -> Action {
        if self.fast_used < 2 && budget + 1e-12 >= 0.01 {
            self.fast_used += 1;
            return Action::RepairFast;
        }
        if self.frontier_used < 2 && budget + 1e-12 >= 0.18 {
            self.frontier_used += 1;
            return Action::RepairFrontier;
        }
        Action::AbortEscalate
    }
}

impl Default for StaticCascade {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for StaticCascade {
    fn reset_episode(&mut self) {
        self.fast_used = 0;
        self.frontier_used = 0;
        self.retest = Action::ProbeStatic;
        self.last_obs = None;
    }

    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action {
        let t0 = std::time::Instant::now();
        let action = self.decide(budget_usd, steps_left);
        self.last_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
        action
    }

    fn observe(&mut self, action: Action, obs: Observation) {
        if action.is_probe() {
            self.retest = action;
        }
        self.last_obs = Some(obs);
    }

    fn end_episode(&mut self, _outcome: Outcome) {}

    fn last_decision_us(&self) -> f64 {
        self.last_us
    }
}

pub struct FrontierAlways {
    last_obs: Option<Observation>,
    last_us: f64,
    frontier_used: u8,
}

impl FrontierAlways {
    pub fn new() -> Self {
        Self {
            last_obs: None,
            last_us: 0.0,
            frontier_used: 0,
        }
    }
}

impl Default for FrontierAlways {
    fn default() -> Self {
        Self::new()
    }
}

impl Policy for FrontierAlways {
    fn reset_episode(&mut self) {
        self.last_obs = None;
        self.frontier_used = 0;
    }

    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action {
        let t0 = std::time::Instant::now();
        let action = if steps_left <= 1 {
            if matches!(self.last_obs, Some(Observation::FullPass)) {
                Action::SubmitPatch
            } else {
                Action::AbortEscalate
            }
        } else {
            match self.last_obs {
                None | Some(Observation::RepairApplied) | Some(Observation::RepairNoOp) => {
                    if budget_usd + 1e-12 >= 0.015 {
                        Action::ProbeFullSuite
                    } else {
                        Action::AbortEscalate
                    }
                }
                Some(Observation::FullPass) => Action::SubmitPatch,
                Some(_) => {
                    if self.frontier_used < 2 && budget_usd + 1e-12 >= 0.18 {
                        self.frontier_used += 1;
                        Action::RepairFrontier
                    } else if budget_usd + 1e-12 >= 0.015 {
                        Action::ProbeFullSuite
                    } else {
                        Action::AbortEscalate
                    }
                }
            }
        };
        self.last_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
        action
    }

    fn observe(&mut self, _action: Action, obs: Observation) {
        self.last_obs = Some(obs);
    }

    fn end_episode(&mut self, _outcome: Outcome) {}

    fn last_decision_us(&self) -> f64 {
        self.last_us
    }
}

/// Stateless Thompson sampling over the five non-terminal actions.
/// Submits once a targeted or full-suite pass has been observed and the
/// sampled success probability of that probe clears `SUBMIT_MEAN`.
pub struct ThompsonBandit {
    rng: Rng,
    alpha: [f64; 5],
    beta: [f64; 5],
    last_action: Option<Action>,
    last_obs: Option<Observation>,
    last_us: f64,
}

const SUBMIT_MEAN: f64 = 0.55;

impl ThompsonBandit {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            alpha: [1.0; 5],
            beta: [1.0; 5],
            last_action: None,
            last_obs: None,
            last_us: 0.0,
        }
    }
}

impl Policy for ThompsonBandit {
    fn reset_episode(&mut self) {
        self.last_action = None;
        self.last_obs = None;
    }

    fn act(&mut self, budget_usd: f64, steps_left: u32) -> Action {
        let t0 = std::time::Instant::now();
        let action = if steps_left <= 1 {
            if matches!(
                self.last_obs,
                Some(Observation::TargetedPass) | Some(Observation::FullPass)
            ) {
                Action::SubmitPatch
            } else {
                Action::AbortEscalate
            }
        } else if matches!(
            self.last_obs,
            Some(Observation::TargetedPass) | Some(Observation::FullPass)
        ) {
            Action::SubmitPatch
        } else {
            let mut best_a = Action::ProbeStatic;
            let mut best_s = -1.0;
            for i in 0..5 {
                let action = verif_core::ACTIONS[i];
                if self.ctrl_cost(action) > budget_usd + 1e-12 {
                    continue;
                }
                let sample = self.rng.beta(self.alpha[i], self.beta[i]);
                if sample > best_s {
                    best_s = sample;
                    best_a = action;
                }
            }
            if best_s < 0.0 {
                Action::AbortEscalate
            } else if best_s < SUBMIT_MEAN
                && matches!(self.last_obs, Some(o) if o.is_pass())
            {
                Action::SubmitPatch
            } else {
                best_a
            }
        };
        self.last_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
        self.last_action = Some(action);
        action
    }

    fn observe(&mut self, action: Action, obs: Observation) {
        if let Some(i) = nonterminal_index(action) {
            let success = match obs {
                Observation::StaticPass
                | Observation::TargetedPass
                | Observation::FullPass
                | Observation::RepairApplied => true,
                _ => false,
            };
            if success {
                self.alpha[i] += 1.0;
            } else {
                self.beta[i] += 1.0;
            }
        }
        self.last_obs = Some(obs);
        let _ = self.last_action;
    }

    fn end_episode(&mut self, _outcome: Outcome) {}

    fn last_decision_us(&self) -> f64 {
        self.last_us
    }
}

impl ThompsonBandit {
    fn ctrl_cost(&self, action: Action) -> f64 {
        match action {
            Action::ProbeStatic => 0.0005,
            Action::ProbeTargetedTest => 0.002,
            Action::ProbeFullSuite => 0.015,
            Action::RepairFast => 0.01,
            Action::RepairFrontier => 0.18,
            _ => 0.0,
        }
    }
}

fn nonterminal_index(action: Action) -> Option<usize> {
    match action {
        Action::ProbeStatic => Some(0),
        Action::ProbeTargetedTest => Some(1),
        Action::ProbeFullSuite => Some(2),
        Action::RepairFast => Some(3),
        Action::RepairFrontier => Some(4),
        _ => None,
    }
}

pub fn miscalibrated_pair() -> (ModelParams, UtilityConfig) {
    (
        ModelParams::miscalibrated_optimistic(),
        UtilityConfig::default_coding(),
    )
}

pub fn seed_for(base: u64, regime: u64, episode: u64, stream: u64) -> u64 {
    mix_seed(base ^ stream.wrapping_mul(0x1000), regime, episode)
}
