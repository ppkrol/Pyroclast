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
/// How the sound of an answer is packed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sound { Wav, Pcm16 }
/// Whether the answer is to be spoken, too: OpenAI's `"modalities": ["text", "audio"]` and `"audio": {"format": ...}`.
pub fn speaks(body: &J) -> Result<Option<Sound>, String> {
    let Some(m) = body.get("modalities") else { return Ok(None) };
    let J::Arr(m) = m else { return Err("'modalities' must be a list".into()) };
    if let Some(x) = m.iter().find(|x| !matches!(x.str(), Some("text" | "audio"))) { return Err(format!("modalities: {} is neither \"text\" nor \"audio\"", x.python())); }
    if !m.iter().any(|x| x.str() == Some("audio")) { return Ok(None); }
    let streams = body.get("stream").is_some_and(|x| x.is_true());
    match (body.get("audio").and_then(|a| a.get("format")).and_then(|f| f.str()), streams) {
        (Some("pcm16"), _) | (None, true) => Ok(Some(Sound::Pcm16)),
        (Some("wav") | None, false) => Ok(Some(Sound::Wav)),
        (Some(f), true) => Err(format!("audio.format '{f}': a streamed answer comes as pcm16 (24000 samples a second, 16 bits, one channel)")),
        (Some(f), false) => Err(format!("audio.format '{f}': this server knows wav and pcm16")),
    }
}
/// The recording in a part: OpenAI's input_audio, or a data: URL as with pictures.
fn sound(p: &J) -> Option<Result<String, String>> {
    let of = |k: &str| p.get(k).and_then(|x| x.str().or_else(|| x.get("url").or(x.get("data"))?.str()));
    let kind = p.get("type").and_then(|t| t.str()).filter(|t| p.str().is_none() && matches!(*t, "input_audio" | "audio" | "audio_url"))?;
    let Some(d) = of(kind).or(of("audio_url")).or(of("input_audio")).or(of("audio")).or(of("url")) else { return Some(Err("an audio part has no recording".into())) };
    if ["http:", "https:", "file:"].iter().any(|s| d.starts_with(s)) { return Some(Err("recordings must come along in the request; this server does not fetch links".into())); }
    Some(Ok(if d.starts_with("data:audio/") { d.into() } else { format!("data:audio/any;base64,{}", d.rsplit_once(',').map_or(d, |x| x.1)) }))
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
#[test] fn who_wants_to_hear_it() {
    let of = |s: &str| speaks(&J::parse(s).unwrap());
    for (s, want) in [("{}", None), (r#"{"modalities":["text"]}"#, None), (r#"{"modalities":["text"],"audio":{"format":"wav"}}"#, None), (r#"{"modalities":["text","audio"]}"#, Some(Sound::Wav)), (r#"{"modalities":["audio"],"audio":{"voice":"alloy","format":"pcm16"}}"#, Some(Sound::Pcm16)),
        (r#"{"modalities":["text","audio"],"stream":true}"#, Some(Sound::Pcm16)), (r#"{"modalities":["text","audio"],"stream":true,"audio":{"format":"pcm16"}}"#, Some(Sound::Pcm16))] { assert_eq!(of(s), Ok(want), "{s}"); }
    for s in [r#"{"modalities":["text","audio"],"audio":{"format":"mp3"}}"#, r#"{"modalities":["text","audio"],"stream":true,"audio":{"format":"wav"}}"#, r#"{"modalities":["video"]}"#, r#"{"modalities":"audio"}"#] { assert!(of(s).is_err(), "{s}"); }
}
#[test] fn recordings_in_all_spellings() {
    let of = |s: &str| sound(&J::parse(s).unwrap());
    let of = |s: &str| of(s).map(|x| x.map(|u| u.rsplit_once(',').filter(|x| x.0.starts_with("data:audio/") && x.0.ends_with(";base64")).unwrap().1.to_string())); // its bytes say what it is
    let want = Some(Ok("UklG".to_string()));
    for s in [r#"{"type":"input_audio","input_audio":{"data":"UklG","format":"wav"}}"#, r#"{"type":"input_audio","input_audio":{"data":"data:audio/wav;base64,UklG"}}"#,
        r#"{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklG"}}"#, r#"{"type":"input_audio","input_audio":{"data":"UklG","format":"mp3"}}"#, r#"{"type":"audio","audio":"UklG"}"#, r#"{"type":"audio","url":"data:audio/wav;base64,UklG"}"#] { assert_eq!(of(s), want, "{s}"); }
    for s in [r#"{"type":"input_audio"}"#, r#"{"type":"audio_url","audio_url":{"url":"https://example.com/a.wav"}}"#] { assert!(matches!(of(s), Some(Err(_))), "{s}"); }
    for s in [r#"{"type":"text","text":"a"}"#, r#""input_audio""#, r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}"#] { assert_eq!(of(s), None, "{s}"); }
}
