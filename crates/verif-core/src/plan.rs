//! Finite-horizon sophisticated active inference.
//!
//! The tree minimizes Expected Free Energy. For a non-terminal action the
//! one-step objective is
//!
//! ```text
//! G(u | b) = γ · E_{q(o)}[ G*(b') ] + c(u) − β · I(S'; O' | b, u)
//! ```
//!
//! where `c(u)` is the weighted dollar-plus-latency cost, `I` is expected
//! information gain, and `G*` is the optimal continuation (or, at the leaf,
//! the best terminal pragmatic cost). Terminal actions contribute only their
//! immediate pragmatic cost. Dollar budget and remaining step count are hard
//! constraints: infeasible branches are assigned a large positive cost.

use std::time::Instant;

use crate::infer::{bayes_update, info_gain, predict, prob_obs};
use crate::model::{ModelParams, UtilityConfig};
use crate::types::*;

const INFEASIBLE: f64 = 1.0e8;
const OBS_BRANCH_FLOOR: f64 = 1.0e-4;

#[derive(Clone, Copy, Debug)]
pub struct ActionEval {
    pub action: Action,
    pub total_efe: f64,
    pub pragmatic: f64,
    pub epistemic: f64,
    pub immediate_cost: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct DecisionTrace {
    pub chosen: Action,
    pub evals: [ActionEval; N_ACTION],
    pub belief: Belief,
    pub compute_ns: u128,
}

#[derive(Clone, Copy)]
struct Parts {
    total: f64,
    pragmatic: f64,
    epistemic: f64,
    immediate_cost: f64,
}

pub fn decide(
    model: &ModelParams,
    util: &UtilityConfig,
    belief: &Belief,
    budget_usd: f64,
    steps_left: u32,
) -> DecisionTrace {
    let t0 = Instant::now();
    let depth = util.horizon();
    let mut evals = [ActionEval {
        action: Action::AbortEscalate,
        total_efe: INFEASIBLE,
        pragmatic: 0.0,
        epistemic: 0.0,
        immediate_cost: 0.0,
    }; N_ACTION];
    let mut best_i = Action::AbortEscalate as usize;
    let mut best_g = INFEASIBLE;
    for (i, action) in ACTIONS.iter().enumerate() {
        let parts = eval_efe(model, util, *action, belief, depth, budget_usd, steps_left);
        evals[i] = ActionEval {
            action: *action,
            total_efe: parts.total,
            pragmatic: parts.pragmatic,
            epistemic: parts.epistemic,
            immediate_cost: parts.immediate_cost,
        };
        // Strict < keeps the lowest action index on a tie (deterministic).
        if parts.total < best_g {
            best_g = parts.total;
            best_i = i;
        }
    }
    let compute_ns = t0.elapsed().as_nanos();
    DecisionTrace {
        chosen: ACTIONS[best_i],
        evals,
        belief: *belief,
        compute_ns,
    }
}

#[inline(always)]
fn eval_efe(
    model: &ModelParams,
    util: &UtilityConfig,
    action: Action,
    belief: &Belief,
    depth: u8,
    budget_usd: f64,
    steps_left: u32,
) -> Parts {
    let u = action as usize;
    let dollar = util.cost_usd[u];
    if steps_left == 0 || dollar > budget_usd + 1e-12 {
        return infeasible(action, util);
    }
    if !action.is_terminal() && steps_left <= 1 {
        return infeasible(action, util);
    }
    let immediate_cost = util.immediate_cost(action);
    if action.is_terminal() {
        let pragmatic = util.terminal_pragmatic(belief, action);
        return Parts {
            total: pragmatic + immediate_cost,
            pragmatic,
            epistemic: 0.0,
            immediate_cost,
        };
    }

    let pred = predict(model, action, belief);
    let epistemic = info_gain(model, action, &pred);
    let next_budget = budget_usd - dollar;
    let next_steps = steps_left - 1;

    if depth <= 1 {
        let prag = expected_leaf_pragmatic(model, util, action, &pred);
        let pragmatic = util.gamma * prag;
        return Parts {
            total: pragmatic + immediate_cost - util.beta * epistemic,
            pragmatic,
            epistemic,
            immediate_cost,
        };
    }

    let mut acc = 0.0;
    let mut z = 0.0;
    let n_obs = model.n_active_obs[action as usize] as usize;
    for k in 0..n_obs {
        let obs = OBSERVATIONS[model.active_obs[action as usize][k] as usize];
        let q = prob_obs(model, &pred, action, obs);
        if q <= OBS_BRANCH_FLOOR {
            continue;
        }
        let (post, _) = bayes_update(model, &pred, action, obs);
        let cont = min_continuation(model, util, &post, depth - 1, next_budget, next_steps);
        acc += q * cont;
        z += q;
    }
    let future = if z > 0.0 {
        acc / z
    } else {
        util.best_terminal_pragmatic(belief)
    };
    let pragmatic = util.gamma * future;
    Parts {
        total: pragmatic + immediate_cost - util.beta * epistemic,
        pragmatic,
        epistemic,
        immediate_cost,
    }
}

fn min_continuation(
    model: &ModelParams,
    util: &UtilityConfig,
    belief: &Belief,
    depth: u8,
    budget_usd: f64,
    steps_left: u32,
) -> f64 {
    let mut best = INFEASIBLE;
    for action in ACTIONS {
        let g = eval_efe(model, util, action, belief, depth, budget_usd, steps_left).total;
        if g < best {
            best = g;
        }
    }
    best
}

fn expected_leaf_pragmatic(
    model: &ModelParams,
    util: &UtilityConfig,
    action: Action,
    pred: &Belief,
) -> f64 {
    let mut acc = 0.0;
    let mut z = 0.0;
    let n_obs = model.n_active_obs[action as usize] as usize;
    for k in 0..n_obs {
        let obs = OBSERVATIONS[model.active_obs[action as usize][k] as usize];
        let q = prob_obs(model, pred, action, obs);
        if q <= OBS_BRANCH_FLOOR {
            continue;
        }
        let (post, _) = bayes_update(model, pred, action, obs);
        acc += q * util.best_terminal_pragmatic(&post);
        z += q;
    }
    if z > 0.0 {
        acc / z
    } else {
        util.best_terminal_pragmatic(pred)
    }
}

fn infeasible(action: Action, util: &UtilityConfig) -> Parts {
    Parts {
        total: INFEASIBLE,
        pragmatic: INFEASIBLE,
        epistemic: 0.0,
        immediate_cost: util.immediate_cost(action),
    }
}
