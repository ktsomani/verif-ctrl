//! Episode-level controller: belief state, Bayes filter, planner, and the
//! Dirichlet adaptation hooks used by online calibration.

use crate::infer::{bayes_update, predict};
use crate::model::{ModelParams, UtilityConfig};
use crate::plan::{decide, DecisionTrace};
use crate::types::*;

#[derive(Clone, Debug)]
pub struct Controller {
    pub model: ModelParams,
    pub util: UtilityConfig,
    pub belief: Belief,
}

impl Controller {
    pub fn new(model: ModelParams, util: UtilityConfig) -> Self {
        let belief = model.d;
        Self { model, util, belief }
    }

    pub fn default_coding() -> Self {
        Self::new(ModelParams::structural_default(), UtilityConfig::default_coding())
    }

    pub fn reset(&mut self) {
        self.belief = self.model.d;
    }

    /// Bayes filter for one controlled transition and one observation.
    /// Returns the surprise `F = -ln P(o | b, u)`.
    pub fn observe(&mut self, action: Action, obs: Observation) -> f64 {
        let pred = predict(&self.model, action, &self.belief);
        let (post, surprise) = bayes_update(&self.model, &pred, action, obs);
        self.belief = post;
        surprise
    }

    /// Minimize finite-horizon Expected Free Energy under a hard dollar budget
    /// and a hard remaining-step count.
    pub fn plan(&self, budget_usd: f64, steps_left: u32) -> DecisionTrace {
        decide(&self.model, &self.util, &self.belief, budget_usd, steps_left)
    }

    pub fn prob_needs_frontier(&self) -> f64 {
        prob_needs_frontier(&self.belief)
    }

    pub fn prob_correct(&self) -> f64 {
        prob_correct(&self.belief)
    }
}
