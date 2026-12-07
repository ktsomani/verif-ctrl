//! `verif-ctrl` command line: fit, bench, pareto, replay, serve-stdio.

use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use verif_core::{Action, Controller, ModelParams, Observation, UtilityConfig};
use verif_report::{BeliefStep as HtmlStep, FlakePoint as HtmlFlake, ParetoPoint as HtmlPareto, Report};
use verif_sim::{
    flaky_adaptation_curve, fit_episodes, load_json, load_jsonl, replay_text, run_benchmark,
    sample_belief_trace, save_report_json, sweep_cost_weight,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return ExitCode::SUCCESS;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let result = match cmd {
        "fit" => cmd_fit(rest),
        "bench" => cmd_bench(rest),
        "pareto" => cmd_pareto(rest),
        "replay" => cmd_replay(rest),
        "serve-stdio" => cmd_serve(rest),
        other => Err(format!("unknown command '{other}'")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

fn print_usage() {
    eprintln!(
        "\
verif-ctrl — POMDP test-time compute controller

  verif-ctrl fit --traces traces/sample_agent_traces.jsonl --out calibrated_model.json [--prior-strength 2]
  verif-ctrl bench [--episodes 1000] [--seed 42] [--model calibrated_model.json]
  verif-ctrl pareto [--out benchmark_report.html] [--model calibrated_model.json] [--episodes 300] [--seed 42]
  verif-ctrl replay --traces traces/sample_agent_traces.jsonl [--limit 5] [--model calibrated_model.json]
  verif-ctrl serve-stdio [--model calibrated_model.json]
"
    );
}

fn cmd_fit(args: &[String]) -> Result<(), String> {
    let traces = required(args, "--traces")?;
    let out = required(args, "--out")?;
    let strength = optional_f64(args, "--prior-strength")?.unwrap_or(2.0);
    let text = fs::read_to_string(&traces).map_err(|e| format!("read {traces}: {e}"))?;
    let episodes = load_jsonl(&text)?;
    let report = fit_episodes(&episodes, strength, UtilityConfig::default_coding())?;
    print!("{}", report.format_text());
    let json = save_report_json(&report);
    fs::write(&out, json).map_err(|e| format!("write {out}: {e}"))?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let episodes = optional_usize(args, "--episodes")?.unwrap_or(1000);
    let seed = optional_u64(args, "--seed")?.unwrap_or(42);
    let (model, util) = load_optional_model(args)?;
    let output = run_benchmark(episodes, seed, model, util)?;
    print!("{}", output.markdown);
    Ok(())
}

fn cmd_pareto(args: &[String]) -> Result<(), String> {
    let out = optional(args, "--out").unwrap_or_else(|| "benchmark_report.html".into());
    let episodes = optional_usize(args, "--episodes")?.unwrap_or(300);
    let seed = optional_u64(args, "--seed")?.unwrap_or(42);
    let (model, util) = load_optional_model(args)?;
    let pareto = sweep_cost_weight(&model, &util, episodes, seed);
    let flake = flaky_adaptation_curve(&model, &util, episodes, seed);
    let trace = sample_belief_trace(&model, &util, seed);
    let notes = format!(
        "episodes per operating point: {episodes}\nseed: {seed}\nbudget and step cap are the benchmark defaults.\nPareto regime: Standard. Adaptation curve regime: FlakyCI."
    );
    let report = Report {
        title: "verif-ctrl benchmark report".into(),
        pareto: pareto
            .into_iter()
            .map(|p| HtmlPareto {
                cost_weight: p.cost_weight,
                pass_pct: p.pass_pct,
                cost_per_pass: p.cost_per_pass,
                seconds_per_pass: p.seconds_per_pass,
            })
            .collect(),
        flake: flake
            .into_iter()
            .map(|p| HtmlFlake {
                episode: p.episode,
                flake: p.flake,
            })
            .collect(),
        trace: trace
            .into_iter()
            .map(|s| HtmlStep {
                step: s.step,
                belief: s.belief,
                chosen: s.chosen,
                logged_action: s.logged_action,
                obs: s.obs,
                surprise: s.surprise,
                pragmatic: s.pragmatic,
                epistemic: s.epistemic,
                total_efe: s.total_efe,
            })
            .collect(),
        notes,
    };
    let html = verif_report::render(&report);
    fs::write(&out, html).map_err(|e| format!("write {out}: {e}"))?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_replay(args: &[String]) -> Result<(), String> {
    let traces = required(args, "--traces")?;
    let limit = optional_usize(args, "--limit")?.unwrap_or(5);
    let (model, util) = load_optional_model(args)?;
    let text = fs::read_to_string(&traces).map_err(|e| format!("read {traces}: {e}"))?;
    let episodes = load_jsonl(&text)?;
    let rendered = replay_text(&model, &util, &episodes, limit)?;
    print!("{rendered}");
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let (model, util) = load_optional_model(args)?;
    let mut ctrl = Controller::new(model, util);
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let response = match handle_rpc(&mut ctrl, line) {
            Ok(value) => value,
            Err(err) => serde_json::json!({"ok": false, "error": err}),
        };
        writeln!(stdout, "{response}").map_err(|e| format!("stdout: {e}"))?;
        stdout.flush().map_err(|e| format!("stdout: {e}"))?;
    }
    Ok(())
}

fn handle_rpc(ctrl: &mut Controller, line: &str) -> Result<serde_json::Value, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let cmd = v
        .get("cmd")
        .and_then(|c| c.as_str())
        .ok_or("missing string field cmd")?;
    match cmd {
        "reset" => {
            ctrl.reset();
            Ok(serde_json::json!({"ok": true, "belief": ctrl.belief}))
        }
        "plan" => {
            let budget = v.get("budget").and_then(|b| b.as_f64()).unwrap_or(1.0);
            let steps = v.get("steps").and_then(|s| s.as_u64()).unwrap_or(8) as u32;
            let trace = ctrl.plan(budget, steps);
            let scores: Vec<serde_json::Value> = trace
                .evals
                .iter()
                .map(|e| {
                    serde_json::json!({
                        "action": e.action.as_str(),
                        "total_efe": e.total_efe,
                        "pragmatic": e.pragmatic,
                        "epistemic": e.epistemic,
                        "immediate_cost": e.immediate_cost,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "ok": true,
                "action": trace.chosen.as_str(),
                "belief": trace.belief,
                "compute_us": trace.compute_ns as f64 / 1_000.0,
                "scores": scores,
            }))
        }
        "observe" => {
            let action = v
                .get("action")
                .and_then(|a| a.as_str())
                .ok_or("observe requires action")?;
            let obs = v
                .get("obs")
                .and_then(|o| o.as_str())
                .ok_or("observe requires obs")?;
            let action = Action::parse(action).ok_or_else(|| format!("unknown action {action}"))?;
            let obs = Observation::parse(obs).ok_or_else(|| format!("unknown obs {obs}"))?;
            let surprise = ctrl.observe(action, obs);
            Ok(serde_json::json!({
                "ok": true,
                "surprise": surprise,
                "belief": ctrl.belief,
            }))
        }
        other => Err(format!("unknown cmd '{other}'")),
    }
}

fn load_optional_model(args: &[String]) -> Result<(ModelParams, UtilityConfig), String> {
    match optional(args, "--model") {
        Some(path) => {
            let text = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
            load_json(&text)
        }
        None => Ok((
            ModelParams::structural_default(),
            UtilityConfig::default_coding(),
        )),
    }
}

fn required(args: &[String], flag: &str) -> Result<String, String> {
    optional(args, flag).ok_or_else(|| format!("missing {flag}"))
}

fn optional(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn optional_f64(args: &[String], flag: &str) -> Result<Option<f64>, String> {
    match optional(args, flag) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("{flag} expects a number, got {v}")),
    }
}

fn optional_usize(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    match optional(args, flag) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("{flag} expects an integer, got {v}")),
    }
}

fn optional_u64(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    match optional(args, flag) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("{flag} expects an integer, got {v}")),
    }
}

