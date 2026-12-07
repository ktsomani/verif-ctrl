//! JSONL episode logs. Field names match the calibration schema.

use serde::{Deserialize, Serialize};
use verif_core::{Action, Observation, PatchState};

/// Terminal label available to a fitter. `Aborted` is uninformative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    PassedCi,
    FailedCi,
    Aborted,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::PassedCi => "passed_ci",
            Outcome::FailedCi => "failed_ci",
            Outcome::Aborted => "aborted",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "passed_ci" => Some(Outcome::PassedCi),
            "failed_ci" => Some(Outcome::FailedCi),
            "aborted" => Some(Outcome::Aborted),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepRec {
    pub action: String,
    pub obs: String,
    pub cost_usd: f64,
    pub latency_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_patch_state: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeRec {
    pub episode_id: String,
    pub repo_tag: String,
    pub steps: Vec<StepRec>,
    pub final_outcome: String,
}

impl EpisodeRec {
    pub fn outcome(&self) -> Result<Outcome, String> {
        Outcome::parse(&self.final_outcome)
            .ok_or_else(|| format!("unknown final_outcome '{}'", self.final_outcome))
    }

    pub fn parsed_steps(&self) -> Result<Vec<ParsedStep>, String> {
        let mut out = Vec::with_capacity(self.steps.len());
        for (i, step) in self.steps.iter().enumerate() {
            let action = Action::parse(&step.action)
                .ok_or_else(|| format!("step {i}: unknown action '{}'", step.action))?;
            let obs = Observation::parse(&step.obs)
                .ok_or_else(|| format!("step {i}: unknown obs '{}'", step.obs))?;
            let true_patch = match &step.true_patch_state {
                None => None,
                Some(name) => Some(
                    PatchState::parse(name)
                        .ok_or_else(|| format!("step {i}: unknown patch state '{name}'"))?,
                ),
            };
            out.push(ParsedStep {
                action,
                obs,
                cost_usd: step.cost_usd,
                latency_s: step.latency_s,
                true_patch,
            });
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ParsedStep {
    pub action: Action,
    pub obs: Observation,
    pub cost_usd: f64,
    pub latency_s: f64,
    pub true_patch: Option<PatchState>,
}

pub fn load_jsonl(text: &str) -> Result<Vec<EpisodeRec>, String> {
    let mut episodes = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let ep: EpisodeRec = serde_json::from_str(line)
            .map_err(|err| format!("line {}: {err}", i + 1))?;
        episodes.push(ep);
    }
    if episodes.is_empty() {
        return Err("no episodes in trace file".into());
    }
    Ok(episodes)
}

pub fn to_jsonl(episodes: &[EpisodeRec]) -> String {
    let mut out = String::new();
    for ep in episodes {
        out.push_str(&serde_json::to_string(ep).expect("episode serializes"));
        out.push('\n');
    }
    out
}
