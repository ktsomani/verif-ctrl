//! Structural generative model: observation likelihood `A`, controlled
//! transitions `B`, initial belief `D`, and the utility weights that turn
//! dollars, latency, and terminal payoffs into an Expected Free Energy cost.

use crate::types::*;

/// Pseudo-count mass placed on each emission column at initialization.
pub const EMISSION_CONCENTRATION: f64 = 48.0;
/// Pseudo-count mass placed on each RepairFast transition column.
pub const TRANSITION_CONCENTRATION: f64 = 80.0;

/// Regime persistence under non-terminal dynamics. The complementary mass
/// `REGIME_DRIFT` is the per-step volatility of `SolverRegime`.
pub const REGIME_STAY: f64 = 0.99;
pub const REGIME_DRIFT: f64 = 0.01;

/// Likelihood tensor `A[action][obs][state] = P(o | s, u)`.
pub type Likelihood = [[[f64; N_STATE]; N_OBS]; N_ACTION];
/// Transition tensor `B[action][s_next][s_prev] = P(s' | s, u)`.
pub type Transitions = [[[f64; N_STATE]; N_STATE]; N_ACTION];

/// Dirichlet counts and normalized kernels for the POMDP generative model.
#[derive(Clone, Debug)]
pub struct ModelParams {
    pub a: Likelihood,
    pub b: Transitions,
    /// Initial-state prior `D`, also the reset belief.
    pub d: Belief,
    /// Emission Dirichlet counts, same layout as `a`.
    pub p_a: Likelihood,
    /// RepairFast transition Dirichlet counts, layout `[s_next][s_prev]`.
    pub p_b_fast: StateMatrix,
    /// Shannon entropy `H[P(o | s, u)]` cached for the information-gain term.
    pub obs_entropy: [[f64; N_STATE]; N_ACTION],
    /// Observations with nonzero mass for each action, packed at the front.
    pub active_obs: [[u8; N_OBS]; N_ACTION],
    pub n_active_obs: [u8; N_ACTION],
}

/// Preference and resource weights. Terminal payoffs are utilities (higher is
/// better). The planner minimizes cost, so pragmatic cost is minus expected payoff.
#[derive(Clone, Debug)]
pub struct UtilityConfig {
    pub cost_usd: [f64; N_ACTION],
    pub latency_s: [f64; N_ACTION],
    pub cost_weight: f64,
    pub latency_weight: f64,
    pub payoff_submit_correct: f64,
    pub payoff_submit_bug: f64,
    pub payoff_abort: f64,
    pub gamma: f64,
    pub beta: f64,
    /// Planning depth. Clamped to `1..=4` inside the tree.
    pub horizon: u8,
}

impl ModelParams {
    pub fn structural_default() -> Self {
        let mut a = zero_lik();
        let mut b = zero_trn();
        fill_probe_likelihood(&mut a);
        fill_repair_likelihood(&mut a);
        fill_terminal_likelihood(&mut a);
        fill_transitions(&mut b);
        let d = standard_prior();
        let mut model = Self {
            a,
            b,
            d,
            p_a: zero_lik(),
            p_b_fast: [[0.0; N_STATE]; N_STATE],
            obs_entropy: [[0.0; N_STATE]; N_ACTION],
            active_obs: [[0; N_OBS]; N_ACTION],
            n_active_obs: [0; N_ACTION],
        };
        model.sync_counts_from_probs();
        model.rebuild_cache();
        model
    }

    /// Optimistic misspecification: overstates P(Correct), treats probes as
    /// nearly deterministic, and treats RepairFast as regime-independent.
    /// Used only as the "before fit" arm of the calibration stress test.
    pub fn miscalibrated_optimistic() -> Self {
        let mut model = Self::structural_default();
        for s in 0..N_STATE {
            let patch = s / N_REGIME;
            for action in [
                Action::ProbeStatic,
                Action::ProbeTargetedTest,
                Action::ProbeFullSuite,
            ] {
                let (pass, fail) = action.probe_channels().unwrap();
                let p_pass = if patch == 0 { 0.995 } else { 0.01 };
                for o in 0..N_OBS {
                    model.a[action as usize][o][s] = 0.0;
                }
                model.a[action as usize][pass as usize][s] = p_pass;
                model.a[action as usize][fail as usize][s] = 1.0 - p_pass;
            }
        }
        // RepairFast "always works", both regimes, almost no regression.
        for s_prev in 0..N_STATE {
            let prev_patch = s_prev / N_REGIME;
            let kernel = if prev_patch == 0 {
                patch_kernel(0, 0.0, 0.005)
            } else {
                patch_kernel(prev_patch, 0.97, 0.0)
            };
            write_regime_split(&mut model.b[Action::RepairFast as usize], s_prev, &kernel);
        }
        // 90% already correct, 95% fast-capable.
        let mix = [
            (PatchState::Correct, 0.90),
            (PatchState::SyntaxTypeBug, 0.05),
            (PatchState::LocalLogicBug, 0.03),
            (PatchState::SystemicRegression, 0.02),
        ];
        model.d = [0.0; N_STATE];
        for (patch, p) in mix {
            model.d[state_index(patch, SolverRegime::FastCapable)] = p * 0.95;
            model.d[state_index(patch, SolverRegime::NeedsFrontier)] = p * 0.05;
        }
        model.sync_counts_from_probs();
        model.rebuild_cache();
        model
    }

    pub fn sync_counts_from_probs(&mut self) {
        for u in 0..N_ACTION {
            for o in 0..N_OBS {
                for s in 0..N_STATE {
                    self.p_a[u][o][s] = EMISSION_CONCENTRATION * self.a[u][o][s];
                }
            }
        }
        let u = Action::RepairFast as usize;
        for s_next in 0..N_STATE {
            for s_prev in 0..N_STATE {
                self.p_b_fast[s_next][s_prev] =
                    TRANSITION_CONCENTRATION * self.b[u][s_next][s_prev];
            }
        }
    }

    pub fn rebuild_cache(&mut self) {
        for u in 0..N_ACTION {
            self.refresh_action_cache(u);
        }
    }

    fn refresh_action_cache(&mut self, u: usize) {
        let mut n = 0u8;
        let mut seen = [false; N_OBS];
        for s in 0..N_STATE {
            for o in 0..N_OBS {
                if self.a[u][o][s] > 0.0 {
                    seen[o] = true;
                }
            }
        }
        for o in 0..N_OBS {
            if seen[o] {
                self.active_obs[u][n as usize] = o as u8;
                n += 1;
            }
        }
        self.n_active_obs[u] = n;
        for s in 0..N_STATE {
            let mut h = 0.0;
            for k in 0..n as usize {
                let p = self.a[u][self.active_obs[u][k] as usize][s];
                if p > 0.0 {
                    h -= p * p.ln();
                }
            }
            self.obs_entropy[u][s] = h;
        }
    }

    pub fn recompute_emissions_from_counts(&mut self, action: Action) {
        let u = action as usize;
        for s in 0..N_STATE {
            let mut z = 0.0;
            for o in 0..N_OBS {
                z += self.p_a[u][o][s];
            }
            if z > 0.0 {
                let inv = 1.0 / z;
                for o in 0..N_OBS {
                    self.a[u][o][s] = self.p_a[u][o][s] * inv;
                }
            }
        }
        self.refresh_action_cache(u);
    }

    pub fn recompute_fast_transitions_from_counts(&mut self) {
        let u = Action::RepairFast as usize;
        for s_prev in 0..N_STATE {
            let mut z = 0.0;
            for s_next in 0..N_STATE {
                z += self.p_b_fast[s_next][s_prev];
            }
            if z > 0.0 {
                let inv = 1.0 / z;
                for s_next in 0..N_STATE {
                    self.b[u][s_next][s_prev] = self.p_b_fast[s_next][s_prev] * inv;
                }
            }
        }
    }

    /// Selective-forgetting Dirichlet update of `P(o | s, u)` for one action.
    /// `state_weights` is a distribution (or unnormalized mass) over states
    /// that receive the new count. Counts on touched columns are decayed by
    /// `forget` before the increment, which is the online forgetting factor.
    pub fn adapt_emission(
        &mut self,
        action: Action,
        obs: Observation,
        state_weights: &Belief,
        mass: f64,
        forget: f64,
    ) {
        let u = action as usize;
        let o_star = obs as usize;
        for s in 0..N_STATE {
            let w = state_weights[s];
            if w <= 0.0 {
                continue;
            }
            for o in 0..N_OBS {
                self.p_a[u][o][s] *= forget;
            }
            self.p_a[u][o_star][s] += mass * w;
        }
        self.recompute_emissions_from_counts(action);
    }

    /// Ground-truth emission update. Regime is latent, so `mass` is split by
    /// `regime_weights` across the two joint states of `patch`.
    pub fn adapt_emission_patch(
        &mut self,
        action: Action,
        obs: Observation,
        patch: PatchState,
        regime_weights: [f64; N_REGIME],
        mass: f64,
        forget: f64,
    ) {
        let mut w = [0.0; N_STATE];
        let z = regime_weights[0] + regime_weights[1];
        if z <= 0.0 {
            w[state_index(patch, SolverRegime::FastCapable)] = 0.5;
            w[state_index(patch, SolverRegime::NeedsFrontier)] = 0.5;
        } else {
            w[state_index(patch, SolverRegime::FastCapable)] = regime_weights[0] / z;
            w[state_index(patch, SolverRegime::NeedsFrontier)] = regime_weights[1] / z;
        }
        self.adapt_emission(action, obs, &w, mass, forget);
    }

    /// Online Dirichlet update of RepairFast transitions.
    /// `prev` and `next` are state distributions; the increment is their
    /// outer product, which is the expected complete-data count.
    pub fn adapt_fast_transition(&mut self, prev: &Belief, next: &Belief, mass: f64, forget: f64) {
        for s_prev in 0..N_STATE {
            let ps = prev[s_prev];
            for s_next in 0..N_STATE {
                self.p_b_fast[s_next][s_prev] =
                    self.p_b_fast[s_next][s_prev] * forget + mass * ps * next[s_next];
            }
        }
        self.recompute_fast_transitions_from_counts();
    }

    /// Decay every emission count by `forget` without changing the normalized
    /// kernel. This lowers concentration so the next batch of counts moves
    /// the mean faster (exponential forgetting of effective sample size).
    pub fn forget_concentration(&mut self, forget: f64) {
        for u in 0..N_ACTION {
            for o in 0..N_OBS {
                for s in 0..N_STATE {
                    self.p_a[u][o][s] *= forget;
                }
            }
        }
        for s_next in 0..N_STATE {
            for s_prev in 0..N_STATE {
                self.p_b_fast[s_next][s_prev] *= forget;
            }
        }
    }

    pub fn emission(&self, action: Action, obs: Observation, state: usize) -> f64 {
        self.a[action as usize][obs as usize][state]
    }

    /// `P(fail | Correct)` averaged over the two regimes, for probe actions.
    pub fn probe_flake_rate(&self, action: Action) -> f64 {
        let Some((_, fail)) = action.probe_channels() else {
            return 0.0;
        };
        let s0 = state_index(PatchState::Correct, SolverRegime::FastCapable);
        let s1 = state_index(PatchState::Correct, SolverRegime::NeedsFrontier);
        0.5 * (self.a[action as usize][fail as usize][s0]
            + self.a[action as usize][fail as usize][s1])
    }

    /// Mean `P(s' is Correct | s is bug, FastCapable, RepairFast)`.
    pub fn fast_fix_rate_when_capable(&self) -> f64 {
        fix_rate(&self.b, Action::RepairFast, SolverRegime::FastCapable)
    }

    pub fn frontier_fix_rate(&self) -> f64 {
        let fast = fix_rate(&self.b, Action::RepairFrontier, SolverRegime::FastCapable);
        let slow = fix_rate(&self.b, Action::RepairFrontier, SolverRegime::NeedsFrontier);
        0.5 * (fast + slow)
    }

    pub fn validate(&self) -> Result<(), String> {
        for u in 0..N_ACTION {
            for s in 0..N_STATE {
                let mut z = 0.0;
                for o in 0..N_OBS {
                    let p = self.a[u][o][s];
                    if !(0.0..=1.0).contains(&p) || !p.is_finite() {
                        return Err(format!("A[{u}][*][{s}] not a probability"));
                    }
                    z += p;
                }
                if (z - 1.0).abs() > 1e-8 {
                    return Err(format!("A[{u}] column {s} sums to {z}"));
                }
                let mut zb = 0.0;
                for sp in 0..N_STATE {
                    let p = self.b[u][sp][s];
                    if !(0.0..=1.0).contains(&p) || !p.is_finite() {
                        return Err(format!("B[{u}][*][{s}] not a probability"));
                    }
                    zb += p;
                }
                if (zb - 1.0).abs() > 1e-8 {
                    return Err(format!("B[{u}] column {s} sums to {zb}"));
                }
            }
        }
        let zd: f64 = self.d.iter().sum();
        if (zd - 1.0).abs() > 1e-8 {
            return Err(format!("D sums to {zd}"));
        }
        Ok(())
    }
}

impl UtilityConfig {
    pub fn default_coding() -> Self {
        let mut cost_usd = [0.0; N_ACTION];
        let mut latency_s = [0.0; N_ACTION];
        cost_usd[Action::ProbeStatic as usize] = 0.0005;
        latency_s[Action::ProbeStatic as usize] = 0.5;
        cost_usd[Action::ProbeTargetedTest as usize] = 0.002;
        latency_s[Action::ProbeTargetedTest as usize] = 2.5;
        cost_usd[Action::ProbeFullSuite as usize] = 0.015;
        latency_s[Action::ProbeFullSuite as usize] = 25.0;
        cost_usd[Action::RepairFast as usize] = 0.01;
        latency_s[Action::RepairFast as usize] = 2.0;
        cost_usd[Action::RepairFrontier as usize] = 0.18;
        latency_s[Action::RepairFrontier as usize] = 12.0;
        Self {
            cost_usd,
            latency_s,
            // Dollars of terminal payoff are the numeraire. Latency is priced
            // at $0.05/s so a 25s suite costs about $1.25 of preference,
            // comparable to a small chance of shipping a defect worth $18.
            cost_weight: 1.0,
            // Latency is priced at $0.70/s so a 12s frontier repair costs
            // about 8.6 payoff units: worth it once a defect is known to
            // need the frontier solver, and not worth a blind call under
            // the mixture prior. Dollar prices alone (cents) cannot move
            // a +10/−18 terminal gap.
            latency_weight: 0.70,
            payoff_submit_correct: 10.0,
            payoff_submit_bug: -18.0,
            payoff_abort: -3.5,
            gamma: 0.92,
            beta: 1.0,
            horizon: 3,
        }
    }

    #[inline]
    pub fn immediate_cost(&self, action: Action) -> f64 {
        let u = action as usize;
        self.cost_weight * self.cost_usd[u] + self.latency_weight * self.latency_s[u]
    }

    #[inline]
    pub fn horizon(&self) -> u8 {
        self.horizon.clamp(1, 4)
    }

    /// Pragmatic cost of a terminal action under `belief` (minus expected payoff).
    pub fn terminal_pragmatic(&self, belief: &Belief, action: Action) -> f64 {
        match action {
            Action::SubmitPatch => {
                let pc = prob_correct(belief);
                let expected = self.payoff_submit_correct * pc + self.payoff_submit_bug * (1.0 - pc);
                -expected
            }
            Action::AbortEscalate => -self.payoff_abort,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn best_terminal_pragmatic(&self, belief: &Belief) -> f64 {
        self.terminal_pragmatic(belief, Action::SubmitPatch)
            .min(self.terminal_pragmatic(belief, Action::AbortEscalate))
    }
}

fn zero_lik() -> Likelihood {
    [[[0.0; N_STATE]; N_OBS]; N_ACTION]
}

fn zero_trn() -> Transitions {
    [[[0.0; N_STATE]; N_STATE]; N_ACTION]
}

fn fill_probe_likelihood(a: &mut Likelihood) {
    // P(pass | patch). Regime does not affect the sensor model: probes carry
    // no direct information about SolverRegime.
    //            Correct  Syntax  Local  Systemic
    set_probe(
        a,
        Action::ProbeStatic,
        [0.97, 0.04, 0.20, 0.38],
    );
    set_probe(
        a,
        Action::ProbeTargetedTest,
        [0.96, 0.16, 0.10, 0.55],
    );
    set_probe(
        a,
        Action::ProbeFullSuite,
        [0.98, 0.03, 0.05, 0.07],
    );
}

fn set_probe(a: &mut Likelihood, action: Action, p_pass_by_patch: [f64; N_PATCH]) {
    let (pass, fail) = action.probe_channels().unwrap();
    let u = action as usize;
    for patch in 0..N_PATCH {
        for regime in 0..N_REGIME {
            let s = patch * N_REGIME + regime;
            let p = p_pass_by_patch[patch];
            a[u][pass as usize][s] = p;
            a[u][fail as usize][s] = 1.0 - p;
        }
    }
}

fn fill_repair_likelihood(a: &mut Likelihood) {
    // P(RepairApplied | s). A successful transition lands on Correct, which
    // emits Applied; a failed transition stays on a bug and usually emits NoOp.
    // The same sensor is used for both repair actions; regime identification
    // comes from B, not from a direct regime cue in A.
    for action in [Action::RepairFast, Action::RepairFrontier] {
        let u = action as usize;
        for s in 0..N_STATE {
            let p_applied = if s / N_REGIME == 0 { 0.86 } else { 0.22 };
            a[u][Observation::RepairApplied as usize][s] = p_applied;
            a[u][Observation::RepairNoOp as usize][s] = 1.0 - p_applied;
        }
    }
}

fn fill_terminal_likelihood(a: &mut Likelihood) {
    // Terminals end the episode before another observation. The row is a
    // point mass so the tensor stays column-stochastic if it is ever queried.
    for action in [Action::SubmitPatch, Action::AbortEscalate] {
        let u = action as usize;
        for s in 0..N_STATE {
            a[u][Observation::RepairNoOp as usize][s] = 1.0;
        }
    }
}

fn fill_transitions(b: &mut Transitions) {
    for s_prev in 0..N_STATE {
        let patch = s_prev / N_REGIME;
        let mut stay = [0.0; N_PATCH];
        stay[patch] = 1.0;
        for action in [
            Action::ProbeStatic,
            Action::ProbeTargetedTest,
            Action::ProbeFullSuite,
        ] {
            write_regime_split(&mut b[action as usize], s_prev, &stay);
        }

        let fast_kernel = fast_kernel(s_prev);
        write_regime_split(&mut b[Action::RepairFast as usize], s_prev, &fast_kernel);
        let frontier_kernel = frontier_kernel(s_prev);
        write_regime_split(
            &mut b[Action::RepairFrontier as usize],
            s_prev,
            &frontier_kernel,
        );

        // Terminals are absorbing.
        for action in [Action::SubmitPatch, Action::AbortEscalate] {
            b[action as usize][s_prev][s_prev] = 1.0;
        }
    }
}

fn fast_kernel(s_prev: usize) -> [f64; N_PATCH] {
    let patch = s_prev / N_REGIME;
    let frontier = s_prev % N_REGIME == 1;
    if patch == 0 {
        // Small regression risk on an already-correct patch.
        return patch_kernel(0, 0.0, 0.18);
    }
    // Fast repair is strong on syntax under FastCapable and weak on
    // systemic defects. Local logic sits in between. NeedsFrontier recovery
    // stays low for every bug class, which is what identifies that regime.
    let recovery = match (patch, frontier) {
        (1, false) => 0.92,
        (1, true) => 0.08,
        (2, false) => 0.42,
        (2, true) => 0.06,
        (3, false) => 0.10,
        (3, true) => 0.04,
        _ => 0.0,
    };
    patch_kernel(patch, recovery, 0.0)
}

fn frontier_kernel(s_prev: usize) -> [f64; N_PATCH] {
    let patch = s_prev / N_REGIME;
    if patch == 0 {
        // Minimal but non-zero: blind frontier edits on a correct patch are
        // the main reason to probe before spending a frontier repair.
        return patch_kernel(0, 0.0, 0.10);
    }
    let recovery = match patch {
        1 => 0.94,
        2 => 0.91,
        3 => 0.86,
        _ => 0.0,
    };
    patch_kernel(patch, recovery, 0.0)
}

/// `to_correct` is used for bug origins. `regression` is used for Correct origins.
fn patch_kernel(prev: usize, to_correct: f64, regression: f64) -> [f64; N_PATCH] {
    let mut d = [0.0; N_PATCH];
    if prev == 0 {
        d[0] = 1.0 - regression;
        d[1] = regression * 0.50;
        d[2] = regression * 0.30;
        d[3] = regression * 0.20;
        return d;
    }
    d[0] = to_correct;
    let rem = 1.0 - to_correct;
    let stay = rem * 0.80;
    let spill = rem * 0.20;
    d[prev] += stay;
    let mut others = 0.0;
    for p in 1..N_PATCH {
        if p != prev {
            others += 1.0;
        }
    }
    for p in 1..N_PATCH {
        if p != prev {
            d[p] += spill / others;
        }
    }
    d
}

fn write_regime_split(matrix: &mut StateMatrix, s_prev: usize, patch_dist: &[f64; N_PATCH]) {
    let prev_regime = s_prev % N_REGIME;
    for patch in 0..N_PATCH {
        for regime in 0..N_REGIME {
            let pr = if regime == prev_regime {
                REGIME_STAY
            } else {
                REGIME_DRIFT
            };
            matrix[patch * N_REGIME + regime][s_prev] = patch_dist[patch] * pr;
        }
    }
}

fn standard_prior() -> Belief {
    // 30% correct, 30% syntax, 25% local, 15% systemic; 30% NeedsFrontier.
    let mix = [
        (PatchState::Correct, 0.30),
        (PatchState::SyntaxTypeBug, 0.30),
        (PatchState::LocalLogicBug, 0.25),
        (PatchState::SystemicRegression, 0.15),
    ];
    let mut d = [0.0; N_STATE];
    for (patch, p) in mix {
        d[state_index(patch, SolverRegime::FastCapable)] = p * 0.70;
        d[state_index(patch, SolverRegime::NeedsFrontier)] = p * 0.30;
    }
    d
}

fn fix_rate(b: &Transitions, action: Action, regime: SolverRegime) -> f64 {
    let u = action as usize;
    let mut acc = 0.0;
    let mut n = 0.0;
    for patch in [
        PatchState::SyntaxTypeBug,
        PatchState::LocalLogicBug,
        PatchState::SystemicRegression,
    ] {
        let s = state_index(patch, regime);
        let p_correct = b[u][state_index(PatchState::Correct, SolverRegime::FastCapable)][s]
            + b[u][state_index(PatchState::Correct, SolverRegime::NeedsFrontier)][s];
        acc += p_correct;
        n += 1.0;
    }
    acc / n
}
