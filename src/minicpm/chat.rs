// What MiniCPM-o's messages have besides those of Qwen3.8-Flash-Next (src/flash/chat.rs), whose layout it shares: pictures with their numbers.
use crate::json::J;
use crate::prompt::{role, url, Out};
use crate::tok::mini::*;

/// Whether the model is to think: only if someone asks for it. It knows no levels, so any effort but none means yes.
pub fn thinks(body: &J) -> Result<bool, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k)).or(body.get(k));
    if let Some(J::Bool(b)) = kw("enable_thinking") { return Ok(*b); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    match set { None | Some("none" | "off") => Ok(false), Some("minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Ok(true), Some(e) => Err(format!("reasoning_effort '{e}' is unknown: this model thinks (low, medium, high) or does not (off)")) }
}
/// A message made of parts: each on a line of its own, no white space around all of them, and every picture with its number in the chat before it.
pub fn content(o: &mut Out, m: &J, parts: &[J]) -> Result<(), String> {
    let is_picture = |p: &J| p.str().is_none() && matches!(p.get("type").and_then(|t| t.str()), Some("image" | "image_url" | "input_image"));
    let own: Vec<Option<&str>> = parts.iter().filter(|p| !matches!(p.get("type").and_then(|t| t.str()), Some("thinking" | "reasoning"))).map(|p| if is_picture(p) { Ok(None) } else { crate::qwen4::chat::part(p).map(Some) }).collect::<Result<_, String>>()?;
    let mut pictures = parts.iter().filter(|p| is_picture(p));
    let last = own.len().saturating_sub(1);
    for (i, p) in own.iter().enumerate() {
        if i > 0 { o.text("\n"); }
        match p {
            Some(s) => { let s = if i == 0 { s.trim_start() } else { s }; o.text(if i == last { s.trim_end() } else { s }); }
            None => {
                if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                let pic = o.look.ok_or("no picture reader")?(url(pictures.next().unwrap()).ok_or("a picture part has no picture")?)?;
                o.special(IMAGE_ID);
                o.text(&o.pictures.len().to_string());
                o.special(IMAGE_ID_END);
                let at = o.ids.len();
                o.ids.extend(pic.ids());
                o.pictures.push((at, pic));
            }
        }
    }
    Ok(())
}
#[test] fn it_thinks_only_if_asked_to() {
    let of = |s: &str| thinks(&J::parse(s).unwrap());
    for (s, want) in [("{}", false), (r#"{"reasoning_effort":"off"}"#, false), (r#"{"reasoning_effort":"high"}"#, true), (r#"{"enable_thinking":true}"#, true), (r#"{"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"}"#, false)] { assert_eq!(of(s), Ok(want), "{s}"); }
    assert!(of(r#"{"reasoning_effort":"loud"}"#).is_err());
}
