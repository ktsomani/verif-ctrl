//! Self-contained dark HTML report. Inline SVG only; no network, no CDN.

#[derive(Clone, Debug)]
pub struct ParetoPoint {
    pub cost_weight: f64,
    pub pass_pct: f64,
    pub cost_per_pass: f64,
    pub seconds_per_pass: f64,
}

#[derive(Clone, Debug)]
pub struct FlakePoint {
    pub episode: u32,
    pub flake: f64,
}

#[derive(Clone, Debug)]
pub struct BeliefStep {
    pub step: usize,
    pub belief: [f64; 8],
    pub chosen: String,
    pub logged_action: String,
    pub obs: String,
    pub surprise: f64,
    pub pragmatic: f64,
    pub epistemic: f64,
    pub total_efe: f64,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub title: String,
    pub pareto: Vec<ParetoPoint>,
    pub flake: Vec<FlakePoint>,
    pub trace: Vec<BeliefStep>,
    pub notes: String,
}

const STATE_LABELS: [&str; 8] = [
    "C/fast",
    "C/front",
    "Syn/fast",
    "Syn/front",
    "Loc/fast",
    "Loc/front",
    "Sys/fast",
    "Sys/front",
];

pub fn render(report: &Report) -> String {
    let pareto_svg = pareto_chart(&report.pareto);
    let flake_svg = flake_chart(&report.flake);
    let trace_html = trace_view(&report.trace);
    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
:root {{
  color-scheme: dark;
  --bg: #0d1117;
  --panel: #161b22;
  --line: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --good: #3fb950;
  --warn: #d29922;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.45 ui-sans-serif, "Segoe UI", sans-serif;
}}
main {{ max-width: 1080px; margin: 0 auto; padding: 28px 20px 64px; }}
h1 {{ font-size: 22px; font-weight: 650; margin: 0 0 6px; }}
h2 {{ font-size: 16px; margin: 28px 0 8px; }}
p.lead, .notes {{ color: var(--muted); }}
section {{
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 10px; padding: 14px 16px; margin-top: 12px;
}}
svg {{ width: 100%; height: auto; display: block; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); }}
th {{ color: var(--muted); font-weight: 600; }}
.bars {{ display: grid; grid-template-columns: 72px 1fr; gap: 2px 8px; align-items: center; }}
.bars span.label {{ color: var(--muted); font-size: 12px; }}
.track {{ background: #0d1117; border-radius: 3px; height: 10px; }}
.fill {{ background: var(--accent); height: 10px; border-radius: 3px; }}
.step {{ border-top: 1px solid var(--line); padding-top: 10px; margin-top: 10px; }}
code {{ color: var(--good); }}
</style>
</head>
<body>
<main>
<h1>{title}</h1>
<p class="lead">Expected Free Energy operating curve, online flake estimate, and one filtered belief trace. No external assets.</p>
<section>
<h2>Pareto: pass rate vs amortized $/pass</h2>
<p class="notes">Standard regime. <code>cost_weight</code> sweeps eight operating points. Adaptation is off so the curve is the planner, not the Dirichlet update. Latency weight stays at the calibrated value.</p>
{pareto_svg}
</section>
<section>
<h2>FlakyCI: P(TargetedFail | Correct) across episodes</h2>
<p class="notes">Online Dirichlet update from CI passes. The structural prior starts near a few percent; a 25% hidden false-failure rate should pull the estimate up.</p>
{flake_svg}
</section>
<section>
<h2>Belief trace</h2>
<p class="notes">Cascade actions replayed through the filter. The plan column is what verif-ctrl would have done under the same belief; the logged column is what the trace actually did.</p>
{trace_html}
</section>
<section>
<h2>Notes</h2>
<pre class="notes">{notes}</pre>
</section>
</main>
</body>
</html>
"#,
        title = escape(&report.title),
        pareto_svg = pareto_svg,
        flake_svg = flake_svg,
        trace_html = trace_html,
        notes = escape(&report.notes),
    )
}

fn pareto_chart(points: &[ParetoPoint]) -> String {
    let finite: Vec<&ParetoPoint> = points.iter().filter(|p| p.cost_per_pass.is_finite()).collect();
    if finite.is_empty() {
        return "<p>No finite cost-per-pass points.</p>".into();
    }
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for p in &finite {
        min_x = min_x.min(p.cost_per_pass);
        max_x = max_x.max(p.cost_per_pass);
        min_y = min_y.min(p.pass_pct);
        max_y = max_y.max(p.pass_pct);
    }
    if (max_x - min_x).abs() < 1e-9 {
        max_x = min_x + 1.0;
    }
    if (max_y - min_y).abs() < 1e-9 {
        min_y = (min_y - 5.0).max(0.0);
        max_y = (max_y + 5.0).min(100.0);
    }
    let (w, h) = (760.0, 320.0);
    let (l, r, t, b) = (56.0, 16.0, 16.0, 36.0);
    let mapx = |x: f64| l + (x - min_x) / (max_x - min_x) * (w - l - r);
    let mapy = |y: f64| t + (1.0 - (y - min_y) / (max_y - min_y)) * (h - t - b);
    let mut d = String::new();
    for (i, p) in finite.iter().enumerate() {
        let cmd = if i == 0 { "M" } else { "L" };
        d.push_str(&format!(
            "{cmd} {:.1} {:.1} ",
            mapx(p.cost_per_pass),
            mapy(p.pass_pct)
        ));
    }
    let mut dots = String::new();
    let mut labels = String::new();
    for p in &finite {
        let x = mapx(p.cost_per_pass);
        let y = mapy(p.pass_pct);
        dots.push_str(&format!(
            r##"<circle cx="{x:.1}" cy="{y:.1}" r="4" fill="#58a6ff"/>"##
        ));
        labels.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" fill="#8b949e" font-size="11">w={:.0}</text>"##,
            x + 6.0,
            y - 6.0,
            p.cost_weight
        ));
    }
    format!(
        r##"<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img">
<rect width="{w}" height="{h}" fill="#0d1117"/>
<line x1="{l}" y1="{top}" x2="{l}" y2="{bot}" stroke="#30363d"/>
<line x1="{l}" y1="{bot}" x2="{right}" y2="{bot}" stroke="#30363d"/>
<text x="{l}" y="14" fill="#8b949e" font-size="11">pass % {max_y:.0}</text>
<text x="{l}" y="{hlabel}" fill="#8b949e" font-size="11">${min_x:.3} → ${max_x:.3} per pass</text>
<path d="{d}" fill="none" stroke="#58a6ff" stroke-width="2"/>
{dots}
{labels}
</svg>"##,
        top = t,
        bot = h - b,
        right = w - r,
        hlabel = h - 8.0,
        w = w,
        h = h,
    )
}

fn flake_chart(points: &[FlakePoint]) -> String {
    if points.is_empty() {
        return "<p>No adaptation samples.</p>".into();
    }
    let n = points.len() as f64;
    let max_y = points.iter().map(|p| p.flake).fold(0.05_f64, f64::max).max(0.3);
    let (w, h) = (760.0, 240.0);
    let (l, r, t, b) = (48.0, 12.0, 12.0, 28.0);
    let mapx = |i: f64| l + i / (n - 1.0).max(1.0) * (w - l - r);
    let mapy = |y: f64| t + (1.0 - y / max_y) * (h - t - b);
    // Downsample the polyline so the file stays small.
    let stride = (points.len() / 200).max(1);
    let mut d = String::new();
    let mut k = 0;
    for (i, p) in points.iter().enumerate() {
        if i % stride != 0 && i + 1 != points.len() {
            continue;
        }
        let cmd = if k == 0 { "M" } else { "L" };
        d.push_str(&format!("{cmd} {:.1} {:.1} ", mapx(i as f64), mapy(p.flake)));
        k += 1;
    }
    format!(
        r##"<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img">
<rect width="{w}" height="{h}" fill="#0d1117"/>
<line x1="{l}" y1="{bot}" x2="{right}" y2="{bot}" stroke="#30363d"/>
<line x1="{l}" y1="{t}" x2="{l}" y2="{bot}" stroke="#30363d"/>
<line x1="{l}" y1="{y25}" x2="{right}" y2="{y25}" stroke="#d29922" stroke-dasharray="4 4"/>
<text x="{tx}" y="{y25lab}" fill="#d29922" font-size="11">0.25 hidden flake</text>
<path d="{d}" fill="none" stroke="#3fb950" stroke-width="2"/>
<text x="{l}" y="{hlabel}" fill="#8b949e" font-size="11">episode 0 → {last}</text>
</svg>"##,
        bot = h - b,
        right = w - r,
        y25 = mapy(0.25_f64.min(max_y)),
        y25lab = mapy(0.25_f64.min(max_y)) - 4.0,
        tx = l + 8.0,
        hlabel = h - 6.0,
        last = points.len().saturating_sub(1),
    )
}

fn trace_view(steps: &[BeliefStep]) -> String {
    if steps.is_empty() {
        return "<p>No trace.</p>".into();
    }
    let mut html = String::new();
    for step in steps {
        html.push_str(&format!(
            r#"<div class="step"><strong>step {}</strong> plan <code>{}</code> · logged <code>{}</code> → <code>{}</code><br/>F = {:.3} · EFE {:.3} · pragmatic {:.3} · epistemic {:.3}<div class="bars">"#,
            step.step,
            escape(&step.chosen),
            escape(&step.logged_action),
            escape(&step.obs),
            step.surprise,
            step.total_efe,
            step.pragmatic,
            step.epistemic
        ));
        for (i, label) in STATE_LABELS.iter().enumerate() {
            let p = step.belief[i].clamp(0.0, 1.0);
            html.push_str(&format!(
                r#"<span class="label">{label}</span><div class="track"><div class="fill" style="width:{:.1}%"></div></div>"#,
                p * 100.0
            ));
        }
        html.push_str("</div></div>");
    }
    html
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
