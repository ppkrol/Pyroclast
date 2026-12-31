// What MiniCPM-o's messages have besides those of Qwen3.8-Flash-Next (src/flash/chat.rs), whose layout it shares: pictures with their numbers, and recordings.
use crate::json::J;
use crate::picture::Kind;
use crate::prompt::{role, url, Out};
use crate::tok::mini::*;

/// Whether the model is to think: only if someone asks for it. It knows no levels, so any effort but none means yes.
pub fn thinks(body: &J) -> Result<bool, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k)).or(body.get(k));
    if let Some(J::Bool(b)) = kw("enable_thinking") { return Ok(*b); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    match set { None | Some("none" | "off") => Ok(false), Some("minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Ok(true), Some(e) => Err(format!("reasoning_effort '{e}' is unknown: this model thinks (low, medium, high) or does not (off)")) }
}
/// The recording in a part: OpenAI's input_audio, or a data: URL as with pictures.
fn sound(p: &J) -> Option<Result<String, String>> {
    let of = |k: &str| p.get(k).and_then(|x| x.str().or_else(|| x.get("url").or(x.get("data"))?.str()));
    let kind = p.get("type").and_then(|t| t.str()).filter(|t| p.str().is_none() && matches!(*t, "input_audio" | "audio" | "audio_url"))?;
    let Some(d) = of(kind).or(of("audio_url")).or(of("input_audio")).or(of("audio")).or(of("url")) else { return Some(Err("an audio part has no recording".into())) };
    if let Some(f) = p.get(kind).and_then(|x| x.get("format")).and_then(|f| f.str()).filter(|f| !f.eq_ignore_ascii_case("wav")) { return Some(Err(format!("recordings of the format '{f}' are not supported: please send wav"))); }
    if ["http:", "https:", "file:"].iter().any(|s| d.starts_with(s)) { return Some(Err("recordings must come along in the request; this server does not fetch links".into())); }
    Some(Ok(if d.starts_with("data:audio/") { d.into() } else { format!("data:audio/wav;base64,{}", d.rsplit_once(',').map_or(d, |x| x.1)) }))
}
/// A message made of parts: each on a line of its own, no white space around all of them, and every picture with its number in the chat before it.
pub fn content(o: &mut Out, m: &J, parts: &[J]) -> Result<(), String> {
    let is_picture = |p: &J| p.str().is_none() && matches!(p.get("type").and_then(|t| t.str()), Some("image" | "image_url" | "input_image"));
    let own: Vec<Option<&str>> = parts.iter().filter(|p| !matches!(p.get("type").and_then(|t| t.str()), Some("thinking" | "reasoning"))).map(|p| if is_picture(p) || sound(p).is_some() { Ok(None) } else { crate::qwen4::chat::part(p).map(Some) }).collect::<Result<_, String>>()?;
    let mut others = parts.iter().filter(|p| is_picture(p) || sound(p).is_some());
    let mut number = o.pictures.iter().filter(|p| p.1.kind == Kind::MiniCpm).count();
    let last = own.len().saturating_sub(1);
    for (i, p) in own.iter().enumerate() {
        if i > 0 { o.text("\n"); }
        match p {
            Some(s) => { let s = if i == 0 { s.trim_start() } else { s }; o.text(if i == last { s.trim_end() } else { s }); }
            None => {
                if !matches!(role(m), "user" | "tool") { return Err(format!("a picture or a recording cannot stand in a message with the role '{}'", role(m))); }
                let (p, look) = (others.next().unwrap(), o.look.ok_or("no picture reader")?);
                if let Some(s) = sound(p) {
                    let heard = look(&s?)?;
                    o.special(SOUND);
                    let at = o.ids.len();
                    o.ids.extend(heard.ids());
                    o.pictures.push((at, heard));
                    o.special(SOUND_END);
                    continue;
                }
                let pic = look(url(p).ok_or("a picture part has no picture")?)?;
                o.special(IMAGE_ID);
                o.text(&number.to_string());
                number += 1;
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
#[test] fn recordings_in_all_spellings() {
    let of = |s: &str| sound(&J::parse(s).unwrap());
    let want = Some(Ok("data:audio/wav;base64,UklG".to_string()));
    for s in [r#"{"type":"input_audio","input_audio":{"data":"UklG","format":"wav"}}"#, r#"{"type":"input_audio","input_audio":{"data":"data:audio/wav;base64,UklG"}}"#,
        r#"{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklG"}}"#, r#"{"type":"audio","audio":"UklG"}"#, r#"{"type":"audio","url":"data:audio/wav;base64,UklG"}"#] { assert_eq!(of(s), want, "{s}"); }
    for s in [r#"{"type":"input_audio"}"#, r#"{"type":"input_audio","input_audio":{"data":"AAAA","format":"mp3"}}"#, r#"{"type":"audio_url","audio_url":{"url":"https://example.com/a.wav"}}"#] { assert!(matches!(of(s), Some(Err(_))), "{s}"); }
    for s in [r#"{"type":"text","text":"a"}"#, r#""input_audio""#, r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}"#] { assert_eq!(of(s), None, "{s}"); }
}
