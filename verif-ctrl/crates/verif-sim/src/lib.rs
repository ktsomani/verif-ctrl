//! Simulator, empirical fitter, baselines, and the seeded benchmark harness.
//!
//! `verif-core` stays dependency-free. JSON and the evaluation stack live here.

mod bench;
mod fit;
mod log;
mod model_io;
mod policy;
mod rng;
mod world;

pub use bench::{
    flaky_adaptation_curve, generate_sample_episodes, replay_text, run_benchmark,
    sample_belief_trace, sweep_cost_weight, BeliefStep, BenchOutput, FlakePoint, Metrics,
    ParetoPoint, BENCH_BUDGET_USD, BENCH_MAX_STEPS,
};
pub use fit::{fit_episodes, FitReport};
pub use log::{load_jsonl, to_jsonl, EpisodeRec, Outcome, StepRec};
pub use model_io::{load_json, save_json, save_report_json};
pub use world::RegimeKind;

#[cfg(test)]
mod tests {
    use super::*;
    use verif_core::{Action, ModelParams, Observation, PatchState, UtilityConfig};

    fn step(action: Action, obs: Observation, patch: Option<PatchState>) -> StepRec {
        StepRec {
            action: action.as_str().to_string(),
            obs: obs.as_str().to_string(),
            cost_usd: 0.002,
            latency_s: 2.5,
            true_patch_state: patch.map(|p| p.as_str().to_string()),
        }
    }

    fn episode(id: &str, steps: Vec<StepRec>, outcome: Outcome) -> EpisodeRec {
        EpisodeRec {
            episode_id: id.into(),
            repo_tag: "payments-api".into(),
            steps,
            final_outcome: outcome.as_str().into(),
        }
    }

    #[test]
    fn supervised_fit_raises_targeted_flake_on_correct_patches() {
        let mut episodes = Vec::new();
        for i in 0..28 {
            episodes.push(episode(
                &format!("l{i}"),
                vec![step(
                    Action::ProbeTargetedTest,
                    Observation::TargetedFail,
                    Some(PatchState::Correct),
                )],
                Outcome::PassedCi,
            ));
        }
        let report = fit_episodes(&episodes, 2.0, UtilityConfig::default_coding()).unwrap();
        let prior = ModelParams::structural_default().probe_flake_rate(Action::ProbeTargetedTest);
        let est = report
            .probe_flake
            .iter()
            .find(|(n, _, _)| n == "ProbeTargetedTest")
            .unwrap()
            .1;
        assert!(
            est > prior + 0.25,
            "supervised flake {est} vs prior {prior}"
        );
        assert!(report.format_text().contains("labeled steps: 28"));
    }

    #[test]
    fn em_fit_attributes_targeted_failures_when_ci_passes() {
        // No step labels. A static pass plus a targeted failure plus passed_ci
        // is the production pattern the EM pass has to explain: the patch was
        // correct, so the targeted failure is flake.
        let mut episodes = Vec::new();
        for i in 0..24 {
            episodes.push(episode(
                &format!("u{i}"),
                vec![
                    step(Action::ProbeStatic, Observation::StaticPass, None),
                    step(
                        Action::ProbeTargetedTest,
                        Observation::TargetedFail,
                        None,
                    ),
                ],
                Outcome::PassedCi,
            ));
        }
        let report = fit_episodes(&episodes, 2.0, UtilityConfig::default_coding()).unwrap();
        assert_eq!(report.unlabeled_episodes, 24);
        assert_eq!(report.labeled_steps, 0);
        let prior = ModelParams::structural_default().probe_flake_rate(Action::ProbeTargetedTest);
        let est = report
            .probe_flake
            .iter()
            .find(|(n, _, _)| n == "ProbeTargetedTest")
            .unwrap()
            .1;
        assert!(
            est > prior + 0.05,
            "EM flake {est} vs prior {prior}\n{}",
            report.format_text()
        );
    }

    #[test]
    fn tiny_log_emits_low_support_warnings() {
        let episodes = vec![episode(
            "one",
            vec![step(
                Action::ProbeStatic,
                Observation::StaticFail,
                Some(PatchState::SyntaxTypeBug),
            )],
            Outcome::FailedCi,
        )];
        let report = fit_episodes(&episodes, 2.0, UtilityConfig::default_coding()).unwrap();
        assert!(!report.warnings.is_empty());
        assert!(report.format_text().contains("low-support"));
    }

    #[test]
    fn model_json_roundtrip_preserves_likelihood() {
        let model = ModelParams::structural_default();
        let util = UtilityConfig::default_coding();
        let text = save_json(&model, &util, 2.0);
        let (loaded, loaded_util) = load_json(&text).unwrap();
        loaded.validate().unwrap();
        assert!((loaded.a[0][0][0] - model.a[0][0][0]).abs() < 1e-12);
        assert!((loaded_util.latency_weight - util.latency_weight).abs() < 1e-12);
        assert_eq!(loaded_util.horizon, util.horizon);
    }

    #[test]
    fn jsonl_loader_rejects_garbage_and_parses_a_line() {
        let err = load_jsonl("not json\n").unwrap_err();
        assert!(err.contains("line 1"));
        let raw = r#"{"episode_id":"ep","repo_tag":"auth-service","steps":[{"action":"ProbeStatic","obs":"StaticPass","cost_usd":0.0005,"latency_s":0.5}],"final_outcome":"passed_ci"}"#;
        let eps = load_jsonl(raw).unwrap();
        assert_eq!(eps.len(), 1);
        assert!(eps[0].parsed_steps().unwrap()[0].true_patch.is_none());
    }
}
