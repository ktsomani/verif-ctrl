//! Hidden-state simulator for one coding-agent episode.
//!
//! Ground-truth transitions are the structural `B` kernel, with a cleaner
//! fast-repair kernel in `CleanDeterministic` so that a tuned cascade is
//! actually near-optimal there. Observation noise is the structural `A`,
//! except where a regime explicitly overrides flake or makes sensors sharp.

use verif_core::{
    Action, Likelihood, ModelParams, Observation, PatchState, SolverRegime, Transitions,
    UtilityConfig, N_ACTION, N_OBS, N_PATCH, N_REGIME, N_STATE,
};

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegimeKind {
    CleanDeterministic,
    Standard,
    FlakyCI,
    HardRepoShift,
}

impl RegimeKind {
    pub fn all() -> [RegimeKind; 4] {
        [
            RegimeKind::CleanDeterministic,
            RegimeKind::Standard,
            RegimeKind::FlakyCI,
            RegimeKind::HardRepoShift,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            RegimeKind::CleanDeterministic => "CleanDeterministic",
            RegimeKind::Standard => "Standard",
            RegimeKind::FlakyCI => "FlakyCI",
            RegimeKind::HardRepoShift => "HardRepoShift",
        }
    }

    pub fn id(self) -> u64 {
        match self {
            RegimeKind::CleanDeterministic => 1,
            RegimeKind::Standard => 2,
            RegimeKind::FlakyCI => 3,
            RegimeKind::HardRepoShift => 4,
        }
    }
}

#[derive(Clone)]
struct Ground {
    a: Likelihood,
    b: Transitions,
}

pub struct World {
    rng: Rng,
    ground: Ground,
    kind: RegimeKind,
    pub state: usize,
    pub cost_usd: [f64; N_ACTION],
    pub latency_s: [f64; N_ACTION],
}

impl World {
    pub fn new(kind: RegimeKind, util: &UtilityConfig) -> Self {
        Self {
            rng: Rng::new(1),
            ground: ground_for(kind),
            kind,
            state: 0,
            cost_usd: util.cost_usd,
            latency_s: util.latency_s,
        }
    }

    /// Draw the initial hidden state. `HardRepoShift` uses the fast-solver
    /// base rate on the first half of the run and the frontier base rate
    /// on the second half. A 1,000-episode run therefore flips at episode 500.
    pub fn begin_indexed(&mut self, seed: u64, episode: usize, run_len: usize) {
        self.rng = Rng::new(seed);
        self.state = self.sample_initial_at(episode, run_len);
    }

    pub fn patch(&self) -> PatchState {
        verif_core::patch_of(self.state)
    }

    /// Apply a non-terminal action. Returns the observation emitted by the
    /// post-transition state, plus the deterministic dollar and latency cost.
    pub fn step(&mut self, action: Action) -> (Observation, f64, f64) {
        let u = action as usize;
        let prev = self.state;
        let mut col = [0.0; N_STATE];
        for s in 0..N_STATE {
            col[s] = self.ground.b[u][s][prev];
        }
        self.state = self.rng.categorical(&col);
        let obs = self.sample_obs(action, self.state);
        (obs, self.cost_usd[u], self.latency_s[u])
    }

    fn sample_initial_at(&mut self, episode: usize, run_len: usize) -> usize {
        let (patch_p, p_fast) = initial_mix(self.kind, episode, run_len);
        let patch = self.rng.categorical(&patch_p);
        let regime = if self.rng.f64() < p_fast { 0 } else { 1 };
        patch * N_REGIME + regime
    }

    fn sample_obs(&mut self, action: Action, state: usize) -> Observation {
        let u = action as usize;
        let mut w = [0.0; N_OBS];
        for o in 0..N_OBS {
            w[o] = self.ground.a[u][o][state];
        }
        apply_sensor_override(self.kind, action, state, &mut w);
        let idx = self.rng.categorical(&w);
        verif_core::OBSERVATIONS[idx]
    }
}

fn initial_mix(kind: RegimeKind, episode: usize, run_len: usize) -> ([f64; N_PATCH], f64) {
    match kind {
        // Easy repos: syntax-heavy, almost no systemic risk, fast solver works.
        RegimeKind::CleanDeterministic => ([0.42, 0.48, 0.10, 0.00], 0.90),
        RegimeKind::Standard | RegimeKind::FlakyCI => ([0.30, 0.30, 0.25, 0.15], 0.70),
        RegimeKind::HardRepoShift => {
            let mid = run_len.max(2) / 2;
            let p_fast = if episode < mid { 0.80 } else { 0.15 };
            ([0.30, 0.30, 0.25, 0.15], p_fast)
        }
    }
}

fn ground_for(kind: RegimeKind) -> Ground {
    let model = ModelParams::structural_default();
    let mut a = model.a;
    let mut b = model.b;
    if kind == RegimeKind::CleanDeterministic {
        sharpen_clean_sensors(&mut a);
        boost_clean_fast_repair(&mut b);
    }
    Ground { a, b }
}

fn sharpen_clean_sensors(a: &mut Likelihood) {
    // Zero flake, syntax always fails static, local logic fails targeted
    // tests and passes a pure syntax screen. This is the regime in which a
    // fixed cascade is the right controller.
    for s in 0..N_STATE {
        let patch = s / N_REGIME;
        set_pass(
            a,
            Action::ProbeStatic,
            s,
            match patch {
                0 => 1.0,
                _ => 0.0,
            },
        );
        set_pass(
            a,
            Action::ProbeTargetedTest,
            s,
            match patch {
                0 => 1.0,
                1 => 0.0,
                2 => 0.0,
                _ => 0.0,
            },
        );
        set_pass(
            a,
            Action::ProbeFullSuite,
            s,
            if patch == 0 { 1.0 } else { 0.0 },
        );
    }
}

fn set_pass(a: &mut Likelihood, action: Action, state: usize, p_pass: f64) {
    let (pass, fail) = action.probe_channels().unwrap();
    let u = action as usize;
    for o in 0..N_OBS {
        a[u][o][state] = 0.0;
    }
    a[u][pass as usize][state] = p_pass;
    a[u][fail as usize][state] = 1.0 - p_pass;
}

fn boost_clean_fast_repair(b: &mut Transitions) {
    let u = Action::RepairFast as usize;
    for s_prev in 0..N_STATE {
        let patch = s_prev / N_REGIME;
        let regime = s_prev % N_REGIME;
        for s in 0..N_STATE {
            b[u][s][s_prev] = 0.0;
        }
        if patch == PatchState::Correct as usize {
            // Negligible regression in the clean regime.
            b[u][s_prev][s_prev] = 0.99;
            let other = if regime == 0 { s_prev + 1 } else { s_prev - 1 };
            b[u][other][s_prev] = 0.01;
            continue;
        }
        let p_fix = if regime == SolverRegime::FastCapable as usize {
            0.94
        } else {
            0.20
        };
        write_fix_column(&mut b[u], s_prev, patch, p_fix);
    }
}

fn write_fix_column(matrix: &mut verif_core::StateMatrix, s_prev: usize, prev_patch: usize, p_fix: f64) {
    let prev_reg = s_prev % N_REGIME;
    let stay = 1.0 - p_fix;
    for reg in 0..N_REGIME {
        let pr = if reg == prev_reg { 0.99 } else { 0.01 };
        matrix[reg][s_prev] += p_fix * pr;
        matrix[prev_patch * N_REGIME + reg][s_prev] += stay * pr;
    }
}

fn apply_sensor_override(kind: RegimeKind, action: Action, state: usize, w: &mut [f64; N_OBS]) {
    if kind != RegimeKind::FlakyCI || action != Action::ProbeTargetedTest {
        return;
    }
    // Hidden 25% false-failure rate on correct patches. The agent's
    // structural likelihood does not know this number; it has to learn it.
    if state / N_REGIME != PatchState::Correct as usize {
        return;
    }
    for o in 0..N_OBS {
        w[o] = 0.0;
    }
    w[Observation::TargetedFail as usize] = 0.25;
    w[Observation::TargetedPass as usize] = 0.75;
}

