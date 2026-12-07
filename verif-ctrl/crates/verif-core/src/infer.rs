//! Exact discrete Bayes filter and expected information gain.
//!
//! Predictive state: `q(s') = Σ_s B_u(s' | s) b(s)`.
//! Posterior: `b'(s') ∝ A_u(o | s') q(s')`.
//! Surprise (variational free energy of a single observation, under an exact
//! categorical posterior): `F = -ln P(o | b, u) = -ln Σ_s' A_u(o | s') q(s')`.
//!
//! Expected information gain of a prospective action:
//! `I(S'; O' | b, u) = H[q(o')] - E_{q(s')}[H[P(o' | s', u)]]`.

use crate::model::ModelParams;
use crate::types::*;

#[inline(always)]
pub fn predict(model: &ModelParams, action: Action, belief: &Belief) -> Belief {
    let b = &model.b[action as usize];
    let mut pred = [0.0; N_STATE];
    for s_prev in 0..N_STATE {
        let p = belief[s_prev];
        if p == 0.0 {
            continue;
        }
        for s_next in 0..N_STATE {
            pred[s_next] += b[s_next][s_prev] * p;
        }
    }
    pred
}

/// Returns `(posterior, surprise)`. `surprise` is `+∞` only if the predictive
/// likelihood underflows to zero; callers then keep a large finite sentinel.
#[inline(always)]
pub fn bayes_update(
    model: &ModelParams,
    pred: &Belief,
    action: Action,
    obs: Observation,
) -> (Belief, f64) {
    let col = &model.a[action as usize][obs as usize];
    let mut post = [0.0; N_STATE];
    let mut z = 0.0;
    for s in 0..N_STATE {
        let v = col[s] * pred[s];
        post[s] = v;
        z += v;
    }
    if z > 1e-300 {
        let inv = 1.0 / z;
        for s in 0..N_STATE {
            post[s] *= inv;
        }
        (post, -z.ln())
    } else {
        // Impossible under the current kernel: report a large surprise and
        // fall back to the predictive state so the filter stays a simplex.
        (normalize_copy(pred), 40.0)
    }
}

#[inline]
pub fn prob_obs(model: &ModelParams, pred: &Belief, action: Action, obs: Observation) -> f64 {
    let col = &model.a[action as usize][obs as usize];
    let mut q = 0.0;
    for s in 0..N_STATE {
        q += col[s] * pred[s];
    }
    q
}

/// Exact expected information gain in nats. Non-negative up to roundoff.
#[inline(always)]
pub fn info_gain(model: &ModelParams, action: Action, pred: &Belief) -> f64 {
    let u = action as usize;
    let n_obs = model.n_active_obs[u] as usize;
    let mut q = [0.0; N_OBS];
    for s in 0..N_STATE {
        let ps = pred[s];
        if ps == 0.0 {
            continue;
        }
        for k in 0..n_obs {
            let o = model.active_obs[u][k] as usize;
            q[o] += model.a[u][o][s] * ps;
        }
    }
    let mut h_q = 0.0;
    for k in 0..n_obs {
        let qo = q[model.active_obs[u][k] as usize];
        if qo > 0.0 {
            h_q -= qo * qo.ln();
        }
    }
    let mut e_h = 0.0;
    for s in 0..N_STATE {
        let ps = pred[s];
        if ps != 0.0 {
            e_h += ps * model.obs_entropy[u][s];
        }
    }
    let ig = h_q - e_h;
    if ig > 0.0 {
        ig
    } else {
        0.0
    }
}

#[inline]
fn normalize_copy(v: &Belief) -> Belief {
    let mut out = *v;
    normalize(&mut out);
    out
}
