//! Finite observation, action, and hidden-state alphabets for the
//! coding-agent verification POMDP.
//!
//! Hidden state is the Cartesian product
//! `PatchState × SolverRegime`, indexed as `s = patch * 2 + regime` in `0..8`.

/// Patch quality. This factor is what probes are informative about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PatchState {
    Correct = 0,
    SyntaxTypeBug = 1,
    LocalLogicBug = 2,
    SystemicRegression = 3,
}

/// Whether a fast local solver is sufficient for the current defect.
/// Probes do not observe this factor; repair transitions do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SolverRegime {
    FastCapable = 0,
    NeedsFrontier = 1,
}

/// Control inputs. Probes are pure information actions, repairs are
/// interventions, and the last two actions terminate the episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Action {
    ProbeStatic = 0,
    ProbeTargetedTest = 1,
    ProbeFullSuite = 2,
    RepairFast = 3,
    RepairFrontier = 4,
    SubmitPatch = 5,
    AbortEscalate = 6,
}

/// Observation alphabet. Each action family emits on a disjoint pair so the
/// likelihood tensors stay sparse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Observation {
    StaticPass = 0,
    StaticFail = 1,
    TargetedPass = 2,
    TargetedFail = 3,
    FullPass = 4,
    FullFail = 5,
    RepairApplied = 6,
    RepairNoOp = 7,
}

pub const N_PATCH: usize = 4;
pub const N_REGIME: usize = 2;
pub const N_STATE: usize = 8;
pub const N_ACTION: usize = 7;
pub const N_OBS: usize = 8;

pub const PATCHES: [PatchState; N_PATCH] = [
    PatchState::Correct,
    PatchState::SyntaxTypeBug,
    PatchState::LocalLogicBug,
    PatchState::SystemicRegression,
];

pub const REGIMES: [SolverRegime; N_REGIME] = [
    SolverRegime::FastCapable,
    SolverRegime::NeedsFrontier,
];

pub const ACTIONS: [Action; N_ACTION] = [
    Action::ProbeStatic,
    Action::ProbeTargetedTest,
    Action::ProbeFullSuite,
    Action::RepairFast,
    Action::RepairFrontier,
    Action::SubmitPatch,
    Action::AbortEscalate,
];

pub const OBSERVATIONS: [Observation; N_OBS] = [
    Observation::StaticPass,
    Observation::StaticFail,
    Observation::TargetedPass,
    Observation::TargetedFail,
    Observation::FullPass,
    Observation::FullFail,
    Observation::RepairApplied,
    Observation::RepairNoOp,
];

#[inline]
pub fn state_index(patch: PatchState, regime: SolverRegime) -> usize {
    (patch as usize) * N_REGIME + (regime as usize)
}

#[inline]
pub fn patch_of(state: usize) -> PatchState {
    PATCHES[state / N_REGIME]
}

#[inline]
pub fn regime_of(state: usize) -> SolverRegime {
    REGIMES[state % N_REGIME]
}

impl PatchState {
    pub fn as_str(self) -> &'static str {
        match self {
            PatchState::Correct => "Correct",
            PatchState::SyntaxTypeBug => "SyntaxTypeBug",
            PatchState::LocalLogicBug => "LocalLogicBug",
            PatchState::SystemicRegression => "SystemicRegression",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "Correct" => Some(PatchState::Correct),
            "SyntaxTypeBug" => Some(PatchState::SyntaxTypeBug),
            "LocalLogicBug" => Some(PatchState::LocalLogicBug),
            "SystemicRegression" => Some(PatchState::SystemicRegression),
            _ => None,
        }
    }
}

impl SolverRegime {
    pub fn as_str(self) -> &'static str {
        match self {
            SolverRegime::FastCapable => "FastCapable",
            SolverRegime::NeedsFrontier => "NeedsFrontier",
        }
    }
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Action::ProbeStatic => "ProbeStatic",
            Action::ProbeTargetedTest => "ProbeTargetedTest",
            Action::ProbeFullSuite => "ProbeFullSuite",
            Action::RepairFast => "RepairFast",
            Action::RepairFrontier => "RepairFrontier",
            Action::SubmitPatch => "SubmitPatch",
            Action::AbortEscalate => "AbortEscalate",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "ProbeStatic" => Some(Action::ProbeStatic),
            "ProbeTargetedTest" => Some(Action::ProbeTargetedTest),
            "ProbeFullSuite" => Some(Action::ProbeFullSuite),
            "RepairFast" => Some(Action::RepairFast),
            "RepairFrontier" => Some(Action::RepairFrontier),
            "SubmitPatch" => Some(Action::SubmitPatch),
            "AbortEscalate" => Some(Action::AbortEscalate),
            _ => None,
        }
    }

    #[inline]
    pub fn is_terminal(self) -> bool {
        matches!(self, Action::SubmitPatch | Action::AbortEscalate)
    }

    #[inline]
    pub fn is_probe(self) -> bool {
        matches!(
            self,
            Action::ProbeStatic | Action::ProbeTargetedTest | Action::ProbeFullSuite
        )
    }

    #[inline]
    pub fn is_repair(self) -> bool {
        matches!(self, Action::RepairFast | Action::RepairFrontier)
    }

    /// Pass/fail observation pair emitted by a probe. `None` for non-probes.
    pub fn probe_channels(self) -> Option<(Observation, Observation)> {
        match self {
            Action::ProbeStatic => Some((Observation::StaticPass, Observation::StaticFail)),
            Action::ProbeTargetedTest => {
                Some((Observation::TargetedPass, Observation::TargetedFail))
            }
            Action::ProbeFullSuite => Some((Observation::FullPass, Observation::FullFail)),
            _ => None,
        }
    }
}

impl Observation {
    pub fn as_str(self) -> &'static str {
        match self {
            Observation::StaticPass => "StaticPass",
            Observation::StaticFail => "StaticFail",
            Observation::TargetedPass => "TargetedPass",
            Observation::TargetedFail => "TargetedFail",
            Observation::FullPass => "FullPass",
            Observation::FullFail => "FullFail",
            Observation::RepairApplied => "RepairApplied",
            Observation::RepairNoOp => "RepairNoOp",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "StaticPass" => Some(Observation::StaticPass),
            "StaticFail" => Some(Observation::StaticFail),
            "TargetedPass" => Some(Observation::TargetedPass),
            "TargetedFail" => Some(Observation::TargetedFail),
            "FullPass" => Some(Observation::FullPass),
            "FullFail" => Some(Observation::FullFail),
            "RepairApplied" => Some(Observation::RepairApplied),
            "RepairNoOp" => Some(Observation::RepairNoOp),
            _ => None,
        }
    }

    #[inline]
    pub fn is_failure(self) -> bool {
        matches!(
            self,
            Observation::StaticFail | Observation::TargetedFail | Observation::FullFail
        )
    }

    #[inline]
    pub fn is_pass(self) -> bool {
        matches!(
            self,
            Observation::StaticPass | Observation::TargetedPass | Observation::FullPass
        )
    }
}

/// Predictive or posterior distribution over the 8 joint states.
pub type Belief = [f64; N_STATE];

/// Column-stochastic matrix stored as `[to][from]`.
pub type StateMatrix = [[f64; N_STATE]; N_STATE];

#[inline]
pub fn patch_marginal(belief: &Belief) -> [f64; N_PATCH] {
    let mut m = [0.0; N_PATCH];
    for s in 0..N_STATE {
        m[s / N_REGIME] += belief[s];
    }
    m
}

#[inline]
pub fn regime_marginal(belief: &Belief) -> [f64; N_REGIME] {
    let mut m = [0.0; N_REGIME];
    for s in 0..N_STATE {
        m[s % N_REGIME] += belief[s];
    }
    m
}

#[inline]
pub fn prob_correct(belief: &Belief) -> f64 {
    belief[state_index(PatchState::Correct, SolverRegime::FastCapable)]
        + belief[state_index(PatchState::Correct, SolverRegime::NeedsFrontier)]
}

#[inline]
pub fn prob_needs_frontier(belief: &Belief) -> f64 {
    regime_marginal(belief)[SolverRegime::NeedsFrontier as usize]
}

pub fn normalize(v: &mut Belief) -> f64 {
    let mut z = 0.0;
    for s in 0..N_STATE {
        z += v[s];
    }
    if z > 0.0 {
        let inv = 1.0 / z;
        for s in 0..N_STATE {
            v[s] *= inv;
        }
    } else {
        let u = 1.0 / N_STATE as f64;
        for s in 0..N_STATE {
            v[s] = u;
        }
        return 1.0;
    }
    z
}
