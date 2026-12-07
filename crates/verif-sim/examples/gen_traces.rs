//! Write `traces/sample_agent_traces.jsonl` from the seeded simulator.
fn main() {
    let util = verif_core::UtilityConfig::default_coding();
    let episodes = verif_sim::generate_sample_episodes(60, 7, &util);
    let text = verif_sim::to_jsonl(&episodes);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../traces/sample_agent_traces.jsonl");
    std::fs::write(&path, text).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    eprintln!("wrote {} episodes to {}", episodes.len(), path.display());
}
