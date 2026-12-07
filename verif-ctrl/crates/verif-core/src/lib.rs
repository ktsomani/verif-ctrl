//! Exact finite-state POMDP controller for test-time compute allocation.
//!
//! The hidden state is an 8-element product of patch quality and solver
//! regime. Beliefs are categorical distributions updated by the controlled
//! Bayes filter. Actions are chosen by minimizing a finite-horizon Expected
//! Free Energy, with an explicit expected-information-gain term
//! (Expected Value of Information) and a Dirichlet posterior over probe
//! likelihoods and RepairFast transitions.
//!
//! This crate depends only on `std`.

mod controller;
mod infer;
mod model;
mod plan;
mod types;

pub use controller::Controller;
pub use infer::{bayes_update, info_gain, predict, prob_obs};
pub use model::{
    Likelihood, ModelParams, Transitions, UtilityConfig, EMISSION_CONCENTRATION,
    TRANSITION_CONCENTRATION,
};
pub use plan::{ActionEval, DecisionTrace};
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_simplex(b: &Belief) {
        let s: f64 = b.iter().sum();
        assert!((s - 1.0).abs() < 1e-9, "belief sums to {s}");
        for p in b {
            assert!(p.is_finite() && *p >= -1e-15);
        }
    }

    #[test]
    fn structural_model_is_column_stochastic() {
        let m = ModelParams::structural_default();
        m.validate().unwrap();
        let bad = ModelParams::miscalibrated_optimistic();
        bad.validate().unwrap();
    }

    #[test]
    fn posterior_stays_normalized_across_a_trajectory() {
        let mut c = Controller::default_coding();
        assert_simplex(&c.belief);
        let script = [
            (Action::ProbeStatic, Observation::StaticFail),
            (Action::RepairFast, Observation::RepairNoOp),
            (Action::ProbeTargetedTest, Observation::TargetedFail),
            (Action::RepairFrontier, Observation::RepairApplied),
            (Action::ProbeFullSuite, Observation::FullPass),
        ];
        for (a, o) in script {
            let f = c.observe(a, o);
            assert!(f.is_finite() && f >= 0.0, "surprise {f}");
            assert_simplex(&c.belief);
        }
    }

    #[test]
    fn surprise_matches_predictive_likelihood() {
        let mut c = Controller::default_coding();
        let pred = predict(&c.model, Action::ProbeStatic, &c.belief);
        let q = prob_obs(&c.model, &pred, Action::ProbeStatic, Observation::StaticPass);
        let f = c.observe(Action::ProbeStatic, Observation::StaticPass);
        assert!((f - (-q.ln())).abs() < 1e-12);
    }

    #[test]
    fn known_state_has_zero_information_gain_when_sensors_ignore_regime() {
        // Point mass on Correct/Fast. Probe likelihoods do not depend on
        // regime, and the 0.01 regime drift mixes two states with the same
        // sensor row, so expected information gain is numerically zero.
        let model = ModelParams::structural_default();
        let mut b = [0.0; N_STATE];
        b[state_index(PatchState::Correct, SolverRegime::FastCapable)] = 1.0;
        let pred = predict(&model, Action::ProbeStatic, &b);
        let ig = info_gain(&model, Action::ProbeStatic, &pred);
        assert!(ig < 1e-9, "ig={ig}");
    }

    #[test]
    fn uncertain_belief_selects_a_cheap_probe() {
        let c = Controller::default_coding();
        let d = c.plan(2.0, 8);
        assert!(
            matches!(
                d.chosen,
                Action::ProbeStatic | Action::ProbeTargetedTest
            ),
            "chose {:?} under the standard prior",
            d.chosen
        );
        // The chosen probe must carry strictly positive information gain.
        let ev = d.evals[d.chosen as usize];
        assert!(ev.epistemic > 0.05, "epistemic {}", ev.epistemic);
    }

    #[test]
    fn two_failed_fast_repairs_raise_frontier_regime_and_escalate() {
        let mut c = Controller::default_coding();
        // Known syntax defect, regime uncertain. Probes cannot see regime.
        c.belief = [0.0; N_STATE];
        c.belief[state_index(PatchState::SyntaxTypeBug, SolverRegime::FastCapable)] = 0.5;
        c.belief[state_index(PatchState::SyntaxTypeBug, SolverRegime::NeedsFrontier)] = 0.5;
        c.observe(Action::RepairFast, Observation::RepairNoOp);
        c.observe(Action::RepairFast, Observation::RepairNoOp);
        assert_simplex(&c.belief);
        let p_front = c.prob_needs_frontier();
        assert!(
            p_front > 0.75,
            "P(NeedsFrontier)={p_front} after two RepairNoOp outcomes"
        );
        let d = c.plan(2.0, 6);
        assert_eq!(
            d.chosen,
            Action::RepairFrontier,
            "expected escalation, got {:?} (P_front={p_front})",
            d.chosen
        );
    }

    #[test]
    fn epistemic_weight_changes_exploration() {
        // Leaf evaluation (H = 1) makes β a direct trade of information gain
        // against sensor cost, so the ablation is not confounded by deeper
        // pragmatic value of information already present in the tree.
        let mut util = UtilityConfig::default_coding();
        util.horizon = 1;
        util.latency_weight = 0.0;
        util.cost_weight = 1.0;
        // Repairs are priced out so the ablation is a pure sensor choice.
        // Full-suite cost sits between the β=0 and β=1 break-even against
        // the cheaper static probe (see the score identity in plan.rs).
        util.cost_usd[Action::ProbeStatic as usize] = 0.02;
        util.cost_usd[Action::ProbeTargetedTest as usize] = 0.35;
        util.cost_usd[Action::ProbeFullSuite as usize] = 1.67;
        util.cost_usd[Action::RepairFast as usize] = 40.0;
        util.cost_usd[Action::RepairFrontier as usize] = 40.0;

        let mut lo = Controller::new(ModelParams::structural_default(), util.clone());
        lo.util.beta = 0.0;
        let mut hi = Controller::new(ModelParams::structural_default(), util);
        hi.util.beta = 1.0;
        // Broad uncertainty so both probes have material information gain
        // and the targeted probe separates bug classes more sharply.
        lo.belief = [0.125; N_STATE];
        hi.belief = [0.125; N_STATE];

        let a0 = lo.plan(5.0, 4);
        let a1 = hi.plan(5.0, 4);
        assert_eq!(a0.chosen, Action::ProbeStatic, "beta=0 should keep the cheap probe");
        assert_eq!(
            a1.chosen,
            Action::ProbeFullSuite,
            "beta=1 should buy the higher-gain suite"
        );
        let ig_static = a1.evals[Action::ProbeStatic as usize].epistemic;
        let ig_full = a1.evals[Action::ProbeFullSuite as usize].epistemic;
        assert!(
            ig_full > ig_static + 0.05,
            "full-suite IG {ig_full} should exceed static IG {ig_static}"
        );
    }

    #[test]
    fn false_failures_on_correct_patches_inflate_flake_and_suppress_repairs() {
        let baseline = ModelParams::structural_default();
        let s_fast = state_index(PatchState::Correct, SolverRegime::FastCapable);
        let before = baseline.a[Action::ProbeTargetedTest as usize]
            [Observation::TargetedFail as usize][s_fast];

        let mut adapted = baseline.clone();
        let mut weights = [0.0; N_STATE];
        weights[s_fast] = 0.7;
        weights[state_index(PatchState::Correct, SolverRegime::NeedsFrontier)] = 0.3;
        for _ in 0..36 {
            adapted.adapt_emission(
                Action::ProbeTargetedTest,
                Observation::TargetedFail,
                &weights,
                1.0,
                0.99,
            );
        }
        let after = adapted.a[Action::ProbeTargetedTest as usize]
            [Observation::TargetedFail as usize][s_fast];
        assert!(
            after > before + 0.15,
            "flake rate moved {before} -> {after}"
        );
        adapted.validate().unwrap();

        // Both controllers see StaticPass then TargetedFail. The unadapted
        // likelihood treats the fail as strong evidence of a local bug and
        // spends a repair. The adapted likelihood explains the fail as flake
        // on an otherwise correct patch and does not repair.
        let mut naive = Controller::default_coding();
        let mut aware = Controller::new(adapted, UtilityConfig::default_coding());
        for c in [&mut naive, &mut aware] {
            c.observe(Action::ProbeStatic, Observation::StaticPass);
            c.observe(Action::ProbeTargetedTest, Observation::TargetedFail);
            assert_simplex(&c.belief);
        }
        let naive_act = naive.plan(2.0, 6).chosen;
        let aware_act = aware.plan(2.0, 6).chosen;
        assert!(
            matches!(naive_act, Action::RepairFast | Action::RepairFrontier | Action::ProbeFullSuite),
            "naive response was {naive_act:?}"
        );
        assert!(
            !matches!(aware_act, Action::RepairFast | Action::RepairFrontier),
            "adapted controller still repaired: {aware_act:?} belief_correct={}",
            aware.prob_correct()
        );
        assert!(
            aware.prob_correct() > naive.prob_correct() + 0.15,
            "adapted P(correct)={} naive={}",
            aware.prob_correct(),
            naive.prob_correct()
        );
    }

    #[test]
    fn zero_budget_allows_only_terminal_actions() {
        let c = Controller::default_coding();
        let d = c.plan(0.0, 4);
        assert!(d.chosen.is_terminal(), "chose {:?}", d.chosen);
    }

    #[test]
    fn fast_transition_dirichlet_moves_recovery() {
        let mut m = ModelParams::structural_default();
        let s = state_index(PatchState::SyntaxTypeBug, SolverRegime::FastCapable);
        let before = m.b[Action::RepairFast as usize]
            [state_index(PatchState::Correct, SolverRegime::FastCapable)][s]
            + m.b[Action::RepairFast as usize]
                [state_index(PatchState::Correct, SolverRegime::NeedsFrontier)][s];
        let mut prev = [0.0; N_STATE];
        prev[s] = 1.0;
        let mut next = [0.0; N_STATE];
        next[s] = 1.0; // repair left the syntax bug in place
        for _ in 0..25 {
            m.adapt_fast_transition(&prev, &next, 2.0, 0.99);
        }
        let after = m.b[Action::RepairFast as usize]
            [state_index(PatchState::Correct, SolverRegime::FastCapable)][s]
            + m.b[Action::RepairFast as usize]
                [state_index(PatchState::Correct, SolverRegime::NeedsFrontier)][s];
        assert!(after < before - 0.05, "recovery {before} -> {after}");
        m.validate().unwrap();
    }
}
