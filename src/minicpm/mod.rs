// MiniCPM-o 5.5: a mixture of experts built like Qwen3.5 35B-A3B. It runs on the engine of NemoChonk and Qwen4 (src/engine.rs). Its experts,
// its linear attention and all matrices have the sizes of Qwen4 35B-A3B, so nearly all their code is that of src/qwen4, on the processor and
// on the card (`qwen4a`, the kernels for any format). What it has not in common with Qwen4 is here and in kernels/minicpm.cpp: a plain
// residual stream, an attention that sees the whole chat, other gates in the linear one, no word table for the layers.
#![allow(dead_code)]
pub mod model;
// what is the same as in Qwen4 35B-A3B
use crate::qwen4::{eyes, maths};
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
/// Whether a file is this model, by its header.
pub fn known(g: &crate::gguf::Gguf) -> bool { matches!(g.meta.get("general.architecture"), Some(crate::gguf::Value::Str(s)) if s == b"qwen35moe") }
/// Whether the model is to think: only if someone asks for it. It knows no levels, so any effort but none means yes.
pub fn thinks(body: &crate::json::J) -> Result<bool, String> {
    use crate::json::J;
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k)).or(body.get(k));
    if let Some(J::Bool(b)) = kw("enable_thinking") { return Ok(*b); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    match set { None | Some("none" | "off") => Ok(false), Some("minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Ok(true), Some(e) => Err(format!("reasoning_effort '{e}' is unknown: this model thinks (low, medium, high) or does not (off)")) }
}
#[test] fn it_thinks_only_if_asked_to() {
    let of = |s: &str| thinks(&crate::json::J::parse(s).unwrap());
    for (s, want) in [("{}", false), (r#"{"reasoning_effort":"off"}"#, false), (r#"{"reasoning_effort":"high"}"#, true), (r#"{"enable_thinking":true}"#, true), (r#"{"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"}"#, false)] { assert_eq!(of(s), Ok(want), "{s}"); }
    assert!(of(r#"{"reasoning_effort":"loud"}"#).is_err());
}
