//! JSON encoding of a calibrated `ModelParams` + `UtilityConfig`.
//! Serde stays in this crate; `verif-core` has no external dependencies.

use serde::{Deserialize, Serialize};
use verif_core::{
    Likelihood, ModelParams, StateMatrix, Transitions, UtilityConfig, N_ACTION, N_OBS, N_STATE,
};

use crate::fit::FitReport;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedModel {
    pub format: u32,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub d: Vec<f64>,
    pub p_a: Vec<f64>,
    pub p_b_fast: Vec<f64>,
    pub cost_usd: Vec<f64>,
    pub latency_s: Vec<f64>,
    pub cost_weight: f64,
    pub latency_weight: f64,
    pub payoff_submit_correct: f64,
    pub payoff_submit_bug: f64,
    pub payoff_abort: f64,
    pub gamma: f64,
    pub beta: f64,
    pub horizon: u8,
    pub prior_strength: f64,
}

pub fn save_json(model: &ModelParams, util: &UtilityConfig, prior_strength: f64) -> String {
    let saved = SavedModel {
        format: 1,
        a: flatten_lik(&model.a),
        b: flatten_trn(&model.b),
        d: model.d.to_vec(),
        p_a: flatten_lik(&model.p_a),
        p_b_fast: flatten_mat(&model.p_b_fast),
        cost_usd: util.cost_usd.to_vec(),
        latency_s: util.latency_s.to_vec(),
        cost_weight: util.cost_weight,
        latency_weight: util.latency_weight,
        payoff_submit_correct: util.payoff_submit_correct,
        payoff_submit_bug: util.payoff_submit_bug,
        payoff_abort: util.payoff_abort,
        gamma: util.gamma,
        beta: util.beta,
        horizon: util.horizon,
        prior_strength,
    };
    serde_json::to_string_pretty(&saved).expect("model serializes")
}

pub fn save_report_json(report: &FitReport) -> String {
    save_json(&report.model, &report.util, report.prior_strength)
}

pub fn load_json(text: &str) -> Result<(ModelParams, UtilityConfig), String> {
    let saved: SavedModel = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if saved.format != 1 {
        return Err(format!("unsupported model format {}", saved.format));
    }
    let mut model = ModelParams::structural_default();
    model.a = unflatten_lik(&saved.a)?;
    model.b = unflatten_trn(&saved.b)?;
    if saved.d.len() != N_STATE {
        return Err("D has the wrong length".into());
    }
    for s in 0..N_STATE {
        model.d[s] = saved.d[s];
    }
    model.p_a = unflatten_lik(&saved.p_a)?;
    model.p_b_fast = unflatten_mat(&saved.p_b_fast)?;
    model.rebuild_cache();
    model
        .validate()
        .map_err(|e| format!("loaded model failed validation: {e}"))?;

    let mut util = UtilityConfig::default_coding();
    copy_action_array(&saved.cost_usd, &mut util.cost_usd, "cost_usd")?;
    copy_action_array(&saved.latency_s, &mut util.latency_s, "latency_s")?;
    util.cost_weight = saved.cost_weight;
    util.latency_weight = saved.latency_weight;
    util.payoff_submit_correct = saved.payoff_submit_correct;
    util.payoff_submit_bug = saved.payoff_submit_bug;
    util.payoff_abort = saved.payoff_abort;
    util.gamma = saved.gamma;
    util.beta = saved.beta;
    util.horizon = saved.horizon.clamp(1, 4);
    Ok((model, util))
}

fn copy_action_array(src: &[f64], dst: &mut [f64; N_ACTION], name: &str) -> Result<(), String> {
    if src.len() != N_ACTION {
        return Err(format!("{name} has length {}, expected {N_ACTION}", src.len()));
    }
    dst.copy_from_slice(src);
    Ok(())
}

fn flatten_lik(a: &Likelihood) -> Vec<f64> {
    let mut v = Vec::with_capacity(N_ACTION * N_OBS * N_STATE);
    for u in 0..N_ACTION {
        for o in 0..N_OBS {
            for s in 0..N_STATE {
                v.push(a[u][o][s]);
            }
        }
    }
    v
}

fn flatten_trn(b: &Transitions) -> Vec<f64> {
    let mut v = Vec::with_capacity(N_ACTION * N_STATE * N_STATE);
    for u in 0..N_ACTION {
        for sp in 0..N_STATE {
            for s in 0..N_STATE {
                v.push(b[u][sp][s]);
            }
        }
    }
    v
}

fn flatten_mat(m: &StateMatrix) -> Vec<f64> {
    let mut v = Vec::with_capacity(N_STATE * N_STATE);
    for sp in 0..N_STATE {
        for s in 0..N_STATE {
            v.push(m[sp][s]);
        }
    }
    v
}

fn unflatten_lik(v: &[f64]) -> Result<Likelihood, String> {
    let need = N_ACTION * N_OBS * N_STATE;
    if v.len() != need {
        return Err(format!("A/p_a length {}, expected {need}", v.len()));
    }
    let mut a = [[[0.0; N_STATE]; N_OBS]; N_ACTION];
    let mut i = 0;
    for u in 0..N_ACTION {
        for o in 0..N_OBS {
            for s in 0..N_STATE {
                a[u][o][s] = v[i];
                i += 1;
            }
        }
    }
    Ok(a)
}

fn unflatten_trn(v: &[f64]) -> Result<Transitions, String> {
    let need = N_ACTION * N_STATE * N_STATE;
    if v.len() != need {
        return Err(format!("B length {}, expected {need}", v.len()));
    }
    let mut b = [[[0.0; N_STATE]; N_STATE]; N_ACTION];
    let mut i = 0;
    for u in 0..N_ACTION {
        for sp in 0..N_STATE {
            for s in 0..N_STATE {
                b[u][sp][s] = v[i];
                i += 1;
            }
        }
    }
    Ok(b)
}

fn unflatten_mat(v: &[f64]) -> Result<StateMatrix, String> {
    let need = N_STATE * N_STATE;
    if v.len() != need {
        return Err(format!("p_b_fast length {}, expected {need}", v.len()));
    }
    let mut m = [[0.0; N_STATE]; N_STATE];
    let mut i = 0;
    for sp in 0..N_STATE {
        for s in 0..N_STATE {
            m[sp][s] = v[i];
            i += 1;
        }
    }
    Ok(m)
}
