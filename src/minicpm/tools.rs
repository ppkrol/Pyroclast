// Tools in a live conversation: what the model thinks and calls without saying it. Every second has a second slot for that, behind the spoken one:
//   <ai_non_spoken_slot> <|no_action|>, or <think> .. </think> and <tool_call> .. </tool_call>, then <|non_spoken_eos|> </ai_non_spoken_slot>
// It may take so many steps and no more, so that listening goes on: then the program writes <|non_spoken_budget_reached|>, and the thought or the call goes on in
// the next second. What became of a call stands before the next second's spoken slot, in <input_event_slot>. All this is the authors' protocol
// (fc_protocol.py and cap_fc_duplex.py); which token may follow which is their ProtocolFsm.
use crate::json::J;
use crate::tok::{mini::*, qwen, Tokenizer};
use std::collections::VecDeque;

/// Steps of the silent slot while it listens, and while it speaks.
pub const STEPS: [usize; 2] = [45, 25];
/// So many it gets even when time is short: with one in a second the model loses the thread ("get get get"), with two it did not.
pub const FEWEST: usize = 4;
/// What the authors' code says to the model at the beginning. The middle is left out if there are no pictures, the end without a recording of a voice.
pub const SYSTEM: [&str; 4] = [
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. ",
    "In the user_video_slot, you receive one frame of the user's video for the current unit. ",
    "In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results or other independent event information. Unless there are other special requirements, you must follow these interaction principles: you should not speak while the user is speaking. You should begin replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's request requires a tool call to fulfill, then in that same unit you should begin generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool call content in the ai_non_spoken_slot of that unit.",
    " Speak using the voice in the following audio.",
];
pub fn system(sees: bool, sample: bool) -> String { SYSTEM.iter().enumerate().filter(|(i, _)| match i { 1 => sees, 3 => sample, _ => true }).map(|x| *x.1).collect() }

struct Tool { name: String, parameters: J }
/// The tools of a conversation, and the text that tells the model of them.
pub struct Tools { list: Vec<Tool>, text: [String; 3] }
impl Tools {
    /// From OpenAI's list of functions.
    pub fn new(j: &J) -> Result<Tools, String> {
        let J::Arr(a) = j else { return Err("tools must be a list".into()) };
        if a.len() > 128 { return Err("more than 128 tools".into()); }
        let (mut list, mut told) = (vec![], vec![]);
        for t in a {
            if t.get("type").and_then(J::str).is_some_and(|x| x != "function") { return Err("only tools of the type 'function'".into()); }
            let f = t.get("function").ok_or("a tool has to be {\"type\":\"function\",\"function\":{..}}")?;
            let name = f.get("name").and_then(J::str).filter(|n| !n.is_empty() && !n.chars().any(|c| (c as u32) < 32)).ok_or("a tool needs a name")?;
            let parameters = match f.get("parameters") { None | Some(J::Null) => J::Obj(vec![]), Some(p @ J::Obj(_)) => p.clone(), _ => return Err(format!("the parameters of '{name}' must be an object")) };
            if parameters.get("type").is_some_and(|t| t.str() != Some("object")) { return Err(format!("the parameters of '{name}' must have the type 'object'")); }
            if list.iter().any(|t: &Tool| t.name == name) { return Err(format!("two tools with the name '{name}'")); }
            // the order of the authors' data classes; what is null is left out
            let mut of = vec![("name".to_string(), J::Str(name.into()))];
            if let Some(d @ J::Str(_)) = f.get("description") { of.push(("description".into(), d.clone())); }
            of.push(("parameters".into(), parameters.clone()));
            if let Some(s @ J::Bool(_)) = f.get("strict") { of.push(("strict".into(), s.clone())); }
            told.push(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(of))]));
            list.push(Tool { name: name.into(), parameters });
        }
        let text = if list.is_empty() { Default::default() } else { [
            "You are provided with function signatures within <tools></tools> XML tags:\n".into(),
            format!("<tools>\n{}\n</tools>\n", J::Arr(told).python()),
            "\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>".into(),
        ] };
        if text[1].len() > 1 << 17 { return Err("the tools are longer than 128 KB".into()); }
        Ok(Tools { list, text })
    }
    /// The three parts are read apart from each other, as the authors do it.
    pub fn ids(&self, tk: &Tokenizer) -> Vec<u32> { self.text.iter().flat_map(|t| tk.encode(t)).collect() }
    /// Name and arguments of a call as the model writes it.
    pub fn call(&self, wire: &str) -> Result<(String, J), String> {
        let (name, given) = xml(wire)?;
        let t = self.list.iter().find(|t| t.name == name).ok_or_else(|| format!("there is no tool '{name}'; there are: {}", self.list.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ")))?;
        let mut args: Vec<(String, J)> = vec![];
        for (k, v) in given {
            let s = t.parameters.get("properties").and_then(|p| p.get(&k)).ok_or_else(|| format!("'{name}' has no parameter '{k}'"))?;
            let v = cast(v.as_deref(), s, &t.parameters, 0).map_err(|e| format!("the parameter '{k}' of '{name}': {e}"))?;
            args.retain(|a| a.0 != k);
            args.push((k, v));
        }
        for r in t.parameters.get("required").map_or(&[][..], J::arr).iter().filter_map(J::str) {
            if !args.iter().any(|a| a.0 == r) { return Err(format!("'{name}' needs the parameter '{r}'")); }
        }
        Ok((name, J::Obj(args)))
    }
}
/// The schema itself, or what it points to within the same tool.
fn meant<'a>(s: &'a J, root: &'a J) -> Result<&'a J, String> {
    let Some(r) = s.get("$ref") else { return Ok(s) };
    let r = r.str().and_then(|r| r.strip_prefix("#/")).ok_or("its type points outside")?;
    r.split('/').try_fold(root, |n, p| n.get(&p.replace("~1", "/").replace("~0", "~"))).ok_or_else(|| format!("its type '{r}' is missing"))
}
/// A value as its schema wants it. None: an empty element.
fn cast(text: Option<&str>, schema: &J, root: &J, deep: usize) -> Result<J, String> {
    if deep > 16 { return Err("its type points to itself".into()); }
    if schema.get("$ref").is_some() { return cast(text, meant(schema, root)?, root, deep + 1); }
    let v = if let Some(any) = ["anyOf", "oneOf"].iter().find_map(|k| schema.get(k)) {
        let mut last = "nothing is allowed".to_string();
        any.arr().iter().find_map(|s| cast(text, s, root, deep + 1).map_err(|e| last = e).ok()).ok_or(last)?
    } else {
        let types: Vec<&str> = match schema.get("type") { Some(J::Str(t)) => vec![t], Some(J::Arr(a)) => a.iter().filter_map(J::str).collect(), _ => vec![] };
        let whole = |t: &str| J::parse(t.trim()).ok();
        match text {
            None if types.contains(&"null") => J::Null,
            None if types.contains(&"string") || types.is_empty() => J::Str(String::new()),
            None => return Err(format!("is empty, and should be {}", types.join(" or "))),
            Some("null") if types.contains(&"null") => J::Null,
            // nobody has said what it is: whatever it looks like
            Some(t) if types.is_empty() => whole(t).unwrap_or_else(|| J::Str(t.into())),
            Some(t) => types.iter().find_map(|k| match *k {
                "string" => Some(J::Str(t.into())),
                "boolean" => match t { "true" => Some(J::Bool(true)), "false" => Some(J::Bool(false)), _ => None },
                "integer" => t.trim().parse::<i128>().ok().map(|n| J::Num(n.to_string())),
                "number" => whole(t).filter(|v| matches!(v, J::Num(_))),
                "array" => whole(t).filter(|v| matches!(v, J::Arr(_))),
                "object" => whole(t).filter(|v| matches!(v, J::Obj(_))),
                _ => None,
            }).ok_or_else(|| format!("{t:?} is no {}", types.join(" or ")))?,
        }
    };
    let same = |a: &J| a.sorted() == v.sorted();
    if schema.get("enum").is_some_and(|e| !e.arr().iter().any(same)) { return Err(format!("{} is not one of {}", v.python(), schema.get("enum").unwrap().python())); }
    if schema.get("const").is_some_and(|c| !same(c)) { return Err(format!("{} should be {}", v.python(), schema.get("const").unwrap().python())); }
    Ok(v)
}

/// `<function name=".."><param name="..">..</param>..</function>`: the name, and the parameters with their texts.
fn xml(s: &str) -> Result<(String, Vec<(String, Option<String>)>), String> {
    let mut r = Xml { s, at: 0 };
    r.blank()?;
    let (tag, name, mut closed) = r.open()?;
    if tag != "function" { return Err(format!("a call begins with <function>, not with <{tag}>")); }
    let mut given = vec![];
    while !closed {
        r.blank()?;
        if r.end("function") { break; }
        let (tag, k, empty) = r.open()?;
        if tag != "param" { return Err(format!("only <param> may stand in <function>, not <{tag}>")); }
        let v = if empty { None } else { Some(r.text("param")?).filter(|t| !t.is_empty()) };
        given.push((k, v));
        closed = false;
    }
    r.blank()?;
    if r.at < s.len() { return Err("something follows </function>".into()); }
    Ok((name, given))
}
struct Xml<'a> { s: &'a str, at: usize }
impl<'a> Xml<'a> {
    fn left(&self) -> &'a str { &self.s[self.at..] }
    fn eat(&mut self, t: &str) -> bool { let y = self.left().starts_with(t); if y { self.at += t.len(); } y }
    fn spaces(&mut self) -> usize { let n = self.left().len() - self.left().trim_start_matches([' ', '\t', '\n', '\r']).len(); self.at += n; n }
    /// Spaces and comments.
    fn blank(&mut self) -> Result<(), String> {
        loop {
            self.spaces();
            if !self.eat("<!--") { return Ok(()); }
            self.at += self.left().find("-->").ok_or("a comment does not end")? + 3;
        }
    }
    fn end(&mut self, name: &str) -> bool {
        let Some(t) = self.left().strip_prefix("</").and_then(|t| t.strip_prefix(name)) else { return false };
        let Some(t) = t.trim_start_matches([' ', '\t', '\n', '\r']).strip_prefix('>') else { return false };
        self.at = self.s.len() - t.len();
        true
    }
    /// `<tag name="..">`: the tag, its name, and whether it is closed at once.
    fn open(&mut self) -> Result<(String, String, bool), String> {
        if !self.eat("<") { return Err(if self.left().is_empty() { "</function> is missing".into() } else { format!("a tag was expected at {:?}", self.left().chars().take(20).collect::<String>()) }); }
        let n = self.left().find([' ', '\t', '\n', '\r', '/', '>']).ok_or("a tag does not end")?;
        let tag = self.left()[..n].to_string();
        self.at += n;
        let mut name = None;
        loop {
            let gap = self.spaces();
            if self.eat(">") { return name.filter(|n: &String| !n.is_empty()).map(|n| (tag.clone(), n, false)).ok_or(format!("<{tag}> has no name")); }
            if self.eat("/>") { return name.filter(|n: &String| !n.is_empty()).map(|n| (tag.clone(), n, true)).ok_or(format!("<{tag}> has no name")); }
            if gap == 0 { return Err(format!("<{tag}> is damaged")); }
            let n = self.left().find(['=', ' ', '>', '<']).filter(|n| *n > 0).ok_or_else(|| format!("<{tag}> is damaged"))?;
            let key = &self.left()[..n];
            self.at += n;
            self.spaces();
            if !self.eat("=") { return Err(format!("<{tag}>: '{key}' has no value")); }
            self.spaces();
            let quote = if self.eat("\"") { '"' } else if self.eat("'") { '\'' } else { return Err(format!("<{tag}>: the value of '{key}' needs quotation marks")) };
            let n = self.left().find(quote).ok_or_else(|| format!("<{tag}>: the value of '{key}' does not end"))?;
            let v = letters(&self.left()[..n])?;
            self.at += n + 1;
            if key == "name" { if name.is_some() { return Err(format!("<{tag}> has two names")); } name = Some(v); }
        }
    }
    /// The text up to `</name>`.
    fn text(&mut self, name: &str) -> Result<String, String> {
        let mut o = String::new();
        loop {
            let n = self.left().find('<').ok_or_else(|| format!("</{name}> is missing"))?;
            if self.left()[..n].contains("]]>") { return Err("']]>' in a text".into()); }
            o += &letters(&self.left()[..n])?;
            self.at += n;
            if self.end(name) { return Ok(o.replace("\r\n", "\n")); }
            if self.eat("<![CDATA[") {
                let n = self.left().find("]]>").ok_or("a CDATA block does not end")?;
                o += &self.left()[..n];
                self.at += n + 3;
            } else if self.left().starts_with("<!--") { self.at += self.left().find("-->").ok_or("a comment does not end")? + 3; }
            else { return Err("'<' in a text that is no CDATA block".into()); }
        }
    }
}
/// A text with its entities resolved.
fn letters(s: &str) -> Result<String, String> {
    let mut o = String::with_capacity(s.len());
    let mut parts = s.split('&');
    o += parts.next().unwrap();
    for p in parts {
        let (e, rest) = p.split_once(';').ok_or("'&' in a text that is no CDATA block")?;
        o.push(match e {
            "lt" => '<', "gt" => '>', "amp" => '&', "quot" => '"', "apos" => '\'',
            _ => e.strip_prefix('#').and_then(|n| match n.strip_prefix(['x', 'X']) { Some(h) => u32::from_str_radix(h, 16).ok(), None => n.parse().ok() }).and_then(char::from_u32).filter(|c| *c >= ' ' || matches!(c, '\t' | '\n' | '\r')).ok_or_else(|| format!("unknown entity &{e};"))?,
        });
        o += rest;
    }
    if o.chars().any(|c| c < ' ' && !matches!(c, '\t' | '\n' | '\r')) { return Err("a control character".into()); }
    Ok(o)
}

/// What is to stand in the next second's event slot.
#[derive(Clone, Debug, PartialEq)]
enum Event { Started(String), Result(String, String), Alone(String) }
impl Event {
    fn ids(&self, tk: &Tokenizer) -> Vec<u32> {
        // what others wrote is ordinary text, even if it looks like a control token
        let mut v = vec![];
        let of = |v: &mut Vec<u32>, id: &str| { v.extend([RESULT, CALL_ID]); v.extend(tk.encode(id)); v.push(CALL_ID_END); };
        match self {
            Event::Started(id) => { of(&mut v, id); v.extend([STARTED, RESULT_END]); }
            Event::Result(id, t) => { of(&mut v, id); v.push(ANSWER); v.extend(tk.encode(t)); v.extend([ANSWER_END, RESULT_END]); }
            Event::Alone(t) => { v.push(EVENT); v.extend(tk.encode(t)); v.push(EVENT_END); }
        }
        v
    }
}
/// The calls of a conversation, and what there is to tell the model of them.
#[derive(Default)]
struct Calls { /// every call, and whether its result has come
    all: Vec<(String, bool)>, started: Vec<String>, wrong: Vec<Event>, told: VecDeque<Vec<u32>>, /// calls that have begun
    n: usize }
impl Calls {
    fn begin(&mut self) -> String { self.n += 1; format!("fc_call_{:06}", self.n) }
    fn done(&mut self, id: &str, call: &Result<(String, J), String>) {
        self.all.push((id.into(), call.is_err()));
        self.started.push(id.into());
        if let Err(e) = call { self.wrong.push(Event::Result(id.into(), format!("The tool call could not be read, so nothing was done. Error: {e}"))); }
    }
    /// The tokens of the next event slot, at most `most` if there is a choice; nothing if there is nothing to tell.
    fn events(&mut self, tk: &Tokenizer, most: usize) -> Vec<u32> {
        let mut v: Vec<u32> = self.started.drain(..).map(Event::Started).chain(self.wrong.drain(..)).flat_map(|e| e.ids(tk)).collect();
        while self.told.front().is_some_and(|t| v.is_empty() || v.len() + t.len() <= most) { v.extend(self.told.pop_front().unwrap()); }
        if !v.is_empty() { v.insert(0, EVENT_SLOT); v.push(EVENT_SLOT_END); }
        v
    }
}

/// What happens in the silent slot, for the client.
#[derive(Clone, Debug, PartialEq)]
pub enum Deed { Thinks, /// more of the thought
    Thought(String), /// the whole thought
    ThoughtOver(String), Calls(String), /// more of the call
    Calling(String, String), /// the call as the model wrote it, and its name and arguments, or what is wrong with it
    Called(String, String, Result<(String, J), String>) }
#[derive(Clone, Copy, PartialEq, Debug)]
enum Open { Thought, Call }
/// Why a silent slot ended.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Close { Nothing, Done, Later }

/// All that a conversation with tools keeps.
pub struct Silent {
    pub tools: Tools, pub steps: [usize; 2], calls: Calls,
    open: Option<Open>, /// the open call has a letter already
    some: bool, /// a second ended just behind a thought or call, before the slot could be closed
    owed: bool, first: bool, text: Vec<u8>, sent: usize, id: String,
}
impl Silent {
    pub fn new(tools: Tools) -> Silent { Silent { tools, steps: STEPS, calls: Calls::default(), open: None, some: false, owed: false, first: true, text: vec![], sent: 0, id: String::new() } }
    /// What a client has to say. At most `most` tokens.
    pub fn result(&mut self, id: &str, text: &str, tk: &Tokenizer, most: usize) -> Result<(), String> {
        let c = self.calls.all.iter_mut().find(|c| c.0 == id).ok_or_else(|| format!("there is no call '{id}' that waits for a result"))?;
        if c.1 { return Err(format!("the call '{id}' has its result already")); }
        let v = Event::Result(id.into(), text.into()).ids(tk);
        if v.len() > most { return Err(format!("the result of '{id}' has {} tokens, at most {most} fit into this conversation", v.len())); }
        c.1 = true;
        self.calls.told.push_back(v);
        Ok(())
    }
    pub fn event(&mut self, text: &str, tk: &Tokenizer, most: usize) -> Result<(), String> {
        let v = Event::Alone(text.into()).ids(tk);
        if v.len() > most { return Err(format!("the event has {} tokens, at most {most} fit into this conversation", v.len())); }
        self.calls.told.push_back(v);
        Ok(())
    }
    pub fn events(&mut self, tk: &Tokenizer, most: usize) -> Vec<u32> { self.calls.events(tk, most) }
    /// Calls whose result has not come yet.
    pub fn waiting(&self) -> usize { self.calls.all.iter().filter(|c| !c.1).count() }

    pub fn begin(&mut self) { self.first = true; }
    /// The control tokens that may come now, and whether ordinary words may.
    fn may(&self) -> (&'static [u32], bool) {
        match self.open {
            Some(Open::Call) if !self.some => (&[], true),
            Some(Open::Call) => (&[qwen::CALL_END], true),
            Some(Open::Thought) => (&[qwen::THINK_END], true),
            None if self.first && !self.owed => (&[NOTHING, qwen::THINK, qwen::CALL], false),
            None => (&[SILENT_END, qwen::THINK, qwen::CALL], false),
        }
    }
    /// The likeliest of the tokens that may come.
    pub fn choose(&self, l: &[f32]) -> u32 {
        let (control, words) = self.may();
        let words = if words { &l[..qwen::END_OF_TEXT as usize] } else { &[] };
        let top = words.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let best = control.iter().copied().max_by(|a, b| l[*a as usize].total_cmp(&l[*b as usize]));
        match best { Some(c) if words.is_empty() || l[c as usize] > top => c, _ => words.iter().position(|x| *x == top).unwrap_or(0) as u32 }
    }
    /// Takes the next token. Returns how the slot ends with it, if it does.
    pub fn take(&mut self, w: u32, tk: &Tokenizer, tell: &mut dyn FnMut(Deed)) -> Result<Option<Close>, String> {
        let (control, words) = self.may();
        if !control.contains(&w) && !(words && w < qwen::END_OF_TEXT) { return Err(format!("the token {w} may not stand here in the silent slot")); }
        self.first = false;
        match w {
            NOTHING | SILENT_END => { self.owed = false; return Ok(Some(if w == NOTHING { Close::Nothing } else { Close::Done })); }
            qwen::THINK => { (self.open, self.owed, self.sent) = (Some(Open::Thought), false, 0); self.text.clear(); tell(Deed::Thinks); }
            qwen::CALL => { (self.open, self.some, self.owed, self.sent) = (Some(Open::Call), false, false, 0); self.text.clear(); self.id = self.calls.begin(); tell(Deed::Calls(self.id.clone())); }
            qwen::THINK_END => { let t = self.over(tell); tell(Deed::ThoughtOver(t)); }
            qwen::CALL_END => {
                let wire = self.over(tell);
                let call = self.tools.call(&wire);
                self.calls.done(&self.id, &call);
                tell(Deed::Called(self.id.clone(), wire, call));
            }
            _ => { self.some = true; self.text.extend(tk.bytes(w)); }
        }
        Ok(None)
    }
    /// The steps are used up.
    pub fn pause(&mut self, tell: &mut dyn FnMut(Deed)) { self.owed = self.open.is_none(); self.more(false, tell); }
    /// The thought or call that was open, as a whole.
    fn over(&mut self, tell: &mut dyn FnMut(Deed)) -> String {
        self.more(true, tell);
        (self.open, self.sent) = (None, 0);
        String::from_utf8_lossy(&std::mem::take(&mut self.text)).into_owned()
    }
    /// Tells what was written since the last time; a letter that is not whole yet waits.
    fn more(&mut self, last: bool, tell: &mut dyn FnMut(Deed)) {
        let new = &self.text[self.sent..];
        let n = match std::str::from_utf8(new) { Err(e) if e.error_len().is_none() && !last => e.valid_up_to(), _ => new.len() };
        if n == 0 { return; }
        let t = String::from_utf8_lossy(&new[..n]).into_owned();
        self.sent += n;
        match self.open { Some(Open::Thought) => tell(Deed::Thought(t)), Some(Open::Call) => tell(Deed::Calling(self.id.clone(), t)), None => {} }
    }
}
/// What may be said at this place of a spoken slot, when there are tools. `going`: the answer began in an earlier second; `first`: nothing was said in this one yet.
pub fn spoken(l: &mut [f32], going: bool, first: bool) {
    let keep = [(TURN_END, true), (CHUNK_END, !first), (TTS_PAD, first && going)].map(|(t, y)| (t, if y { l[t as usize] } else { f32::NEG_INFINITY }));
    l[qwen::END_OF_TEXT as usize..].fill(f32::NEG_INFINITY);
    for (t, x) in keep { l[t as usize] = x; }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tools(t: &str) -> Tools { Tools::new(&J::parse(t).unwrap()).unwrap() }
    fn some() -> Tools {
        tools(r##"[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{
            "s":{"type":"string"},"n":{"type":"integer"},"x":{"type":["number","null"]},"b":{"type":"boolean"},"l":{"type":"array"},"o":{"type":"object"},
            "e":{"type":"string","enum":["up","down"]},"r":{"$ref":"#/$defs/k"},"u":{"anyOf":[{"type":"integer"},{"type":"string"}]},"w":{}},
            "required":["s"],"$defs":{"k":{"type":"integer"}}},"strict":null}},{"type":"function","function":{"name":"g"}}]"##)
    }
    fn called(w: &str) -> Result<String, String> { some().call(w).map(|(n, a)| format!("{n} {}", a.python())) }
    #[test] fn calls_are_read_as_their_tool_wants_it() {
        let p = |k: &str, v: &str| called(&format!("<function name=\"f\"><param name=\"s\">a</param><param name=\"{k}\">{v}</param></function>")).map(|s| s.replace("f {\"s\": \"a\", ", "").trim_end_matches('}').to_string());
        assert_eq!(called("<function name=\"g\"></function>").unwrap(), "g {}");
        assert_eq!(called("\n<function name='g'/> ").unwrap(), "g {}");
        assert_eq!(p("n", " 42 ").unwrap(), "\"n\": 42");
        assert_eq!(p("x", "1.5").unwrap(), "\"x\": 1.5");
        assert_eq!(p("x", "null").unwrap(), "\"x\": null");
        assert_eq!(p("x", "").unwrap(), "\"x\": null");
        assert_eq!(p("b", "true").unwrap(), "\"b\": true");
        assert_eq!(p("l", "[1, 2]").unwrap(), "\"l\": [1, 2]");
        assert_eq!(p("o", "{\"a\": 1").map(|_| ()).unwrap_err(), "the parameter 'o' of 'f': \"{\\\"a\\\": 1\" is no object");
        assert_eq!(p("e", "up").unwrap(), "\"e\": \"up\"");
        assert!(p("e", "left").unwrap_err().contains("not one of"));
        assert_eq!(p("r", "7").unwrap(), "\"r\": 7");
        assert_eq!((p("u", "7").unwrap(), p("u", "seven").unwrap()), ("\"u\": 7".into(), "\"u\": \"seven\"".into()));
        assert_eq!((p("w", "7").unwrap(), p("w", "seven").unwrap()), ("\"w\": 7".into(), "\"w\": \"seven\"".into()));
        for (k, v) in [("n", "4.5"), ("b", "True"), ("n", ""), ("nobody", "1"), ("x", "a"), ("s", "a<b"), ("s", "a & b"), ("s", "]]>")] { assert!(p(k, v).is_err(), "{k}={v}"); }
    }
    #[test] fn texts_keep_what_they_hold() {
        let t = |v: &str| called(&format!("<function name=\"f\"><param name=\"s\">{v}</param></function>")).unwrap();
        assert_eq!(t("a &lt;b&gt; &amp; &#x41;&#66; &quot;"), r#"f {"s": "a <b> & AB \""}"#);
        assert_eq!(t("<![CDATA[if a < b && c:\n\t</param>]]>"), r#"f {"s": "if a < b && c:\n\t</param>"}"#);
        assert_eq!(t("x<!-- no --><![CDATA[y]]>z"), r#"f {"s": "xyz"}"#);
        assert_eq!(t(""), r#"f {"s": ""}"#);
        assert_eq!(t(" two  words "), r#"f {"s": " two  words "}"#);
    }
    #[test] fn damaged_calls_say_what_is_wrong() {
        for (w, e) in [("", "missing"), ("count it", "a tag was expected"), ("<function>", "no name"), ("<function name=\"f\">", "missing"), ("<function name=f></function>", "quotation"), ("<function name=\"h\"></function>", "no tool 'h'"),
            ("<call name=\"f\"></call>", "begins with <function>"), ("<function name=\"f\"></function>", "needs the parameter 's'"), ("<function name=\"f\"><param name=\"s\">a</function>", "CDATA"), ("<function name=\"f\"><p name=\"s\">a</p></function>", "only <param>"),
            ("<function name=\"g\"></function> and more", "follows"), ("<function name=\"g\" name=\"f\"/>", "two names"), ("<function name=\"g", "does not end"), ("<function name=\"f\"><param name=\"s\">&nbsp;</param></function>", "unknown entity")] {
            let x = called(w).unwrap_err();
            assert!(x.contains(e), "{w}: {x}");
        }
        // whatever stands there: an answer, and no panic
        let whole = "<function name=\"f\"><param name=\"s\"><![CDATA[\u{17c}]]>&amp;</param><param name=\"n\">1</param></function>";
        for i in (0..whole.len()).filter(|i| whole.is_char_boundary(*i)) { let _ = called(&whole[..i]); let _ = called(&whole[i..]); }
    }
    #[test] fn wrong_tools_are_refused() {
        for t in ["{}", "[{}]", "[{\"function\":{}}]", "[{\"type\":\"web\",\"function\":{\"name\":\"a\"}}]", "[{\"function\":{\"name\":\"a\",\"parameters\":[]}}]", "[{\"function\":{\"name\":\"a\",\"parameters\":{\"type\":\"string\"}}}]", "[{\"function\":{\"name\":\"a\"}},{\"function\":{\"name\":\"a\"}}]"] { assert!(Tools::new(&J::parse(t).unwrap()).is_err(), "{t}"); }
        assert!(some().text[1].starts_with("<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", "), "{}", some().text[1]);
        assert!(!some().text[1].contains("strict"));
    }
    /// Every way through silent slots with up to seven tokens, and what may come at each place: as the authors' ProtocolFsm has it (raw/fsm.py in docs/bench-results).
    #[test] fn the_silent_slot_goes_the_ways_of_the_authors() {
        let t = Tokenizer::toy(crate::tok::Family::MiniCpm, &[]);
        const L: [(char, u32); 7] = [('C', qwen::CALL), ('E', SILENT_END), ('N', NOTHING), ('T', qwen::THINK), ('c', qwen::CALL_END), ('o', 5), ('t', qwen::THINK_END)];
        let (mut n, mut h, mut todo) = (0, 0xcbf29ce484222325u64, vec![String::new()]);
        while let Some(w) = todo.pop() {
            let mut q = Silent::new(some());
            let mut free = false;
            for c in w.chars() {
                free = true;
                if c == '|' { q.pause(&mut |_| {}); q.begin(); free = false; continue; }
                if q.take(L.iter().find(|x| x.0 == c).unwrap().1, &t, &mut |_| {}).unwrap().is_some() { q.begin(); free = false; }
            }
            let (control, words) = q.may();
            let may: String = L.iter().filter(|x| control.contains(&x.1) || x.0 == 'o' && words).map(|x| x.0).collect();
            n += 1;
            for b in format!("{w}:{may}\n").bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
            if w.len() < 7 { for c in may.chars().chain(free.then_some('|')) { todo.push(format!("{w}{c}")); } }
        }
        assert_eq!((n, h), (2132, 0xa78d90031b967aa1));
    }
    #[test] fn the_likeliest_of_what_may_come() {
        let mut q = Silent::new(some());
        let mut l = vec![-9.0f32; 248168];
        (l[7], l[NOTHING as usize], l[qwen::CALL as usize], l[SILENT_END as usize]) = (5.0, 1.0, 2.0, 9.0);
        assert_eq!(q.choose(&l), qwen::CALL, "neither a word nor the end");
        q.take(qwen::CALL, &Tokenizer::toy(crate::tok::Family::MiniCpm, &[]), &mut |_| {}).unwrap();
        l[qwen::CALL_END as usize] = 8.0;
        assert_eq!(q.choose(&l), 7, "a call is never empty");
        assert!(q.take(qwen::CALL_END, &Tokenizer::toy(crate::tok::Family::MiniCpm, &[]), &mut |_| {}).is_err());
        q.take(7, &Tokenizer::toy(crate::tok::Family::MiniCpm, &[]), &mut |_| {}).unwrap();
        assert_eq!(q.choose(&l), qwen::CALL_END);
    }
    /// The steps may run out anywhere: in the middle of a letter, and just behind the end of a call.
    #[test] fn a_call_goes_on_in_the_next_second() {
        let w = "<function name=\"f\"><param name=\"s\">\u{17c}!</param></function>";
        let (a, b) = w.as_bytes().split_at(w.find('\u{17c}').unwrap() + 1);
        let mut t = Tokenizer::toy(crate::tok::Family::MiniCpm, &["hm"]);
        t.put(1, a);
        t.put(2, b);
        let ids = [qwen::THINK, 0, 0, qwen::THINK_END, qwen::CALL, 1, 2, qwen::CALL_END, SILENT_END];
        for steps in 1..=ids.len() {
            let (mut q, mut got) = (Silent::new(some()), vec![]);
            for (i, id) in ids.iter().enumerate() {
                let end = q.take(*id, &t, &mut |d| got.push(d)).unwrap();
                assert_eq!(end.is_some(), i + 1 == ids.len());
                if (i + 1) % steps == 0 && end.is_none() { q.pause(&mut |d| got.push(d)); q.begin(); }
            }
            let all = |f: &dyn Fn(&Deed) -> Option<String>| got.iter().filter_map(f).collect::<String>();
            assert_eq!(all(&|d| if let Deed::Thought(t) = d { Some(t.clone()) } else { None }), "hmhm");
            assert_eq!(all(&|d| if let Deed::Calling(_, t) = d { Some(t.clone()) } else { None }), w, "every {steps} steps");
            assert!(got.contains(&Deed::ThoughtOver("hmhm".into())));
            assert_eq!(got.last(), Some(&Deed::Called("fc_call_000001".into(), w.into(), Ok(("f".into(), J::parse("{\"s\":\"\u{17c}!\"}").unwrap())))));
        }
    }
    #[test] fn a_spoken_slot_is_never_closed_empty() {
        let mut l = vec![0.0f32; 248168];
        let may = |going, first| { let mut l = l.clone(); spoken(&mut l, going, first); [5, TURN_END, CHUNK_END, TTS_PAD, LISTEN, TALK, qwen::CALL, UNIT_END].map(|t| l[t as usize] == 0.0) };
        assert_eq!(may(false, true), [true, true, false, false, false, false, false, false]);
        assert_eq!(may(true, true), [true, true, false, true, false, false, false, false]);
        assert_eq!(may(true, false), [true, true, true, false, false, false, false, false]);
        l.clear();
    }
    #[test] fn a_call_has_one_result() {
        let t = Tokenizer::toy(crate::tok::Family::MiniCpm, &[]);
        let mut q = Silent::new(some());
        assert!(q.result("fc_call_000001", "x", &t, 99).is_err());
        let id = q.calls.begin();
        q.calls.done(&id, &Ok(("g".into(), J::Obj(vec![]))));
        assert_eq!((id.as_str(), q.waiting()), ("fc_call_000001", 1));
        assert!(q.result(&id, "x", &t, 3).unwrap_err().contains("tokens"));
        q.result(&id, "x", &t, 99).unwrap();
        assert!(q.result(&id, "x", &t, 99).unwrap_err().contains("already"));
        // it has begun, then its result; a call that could not be read gets one from the program, and no other
        let id = q.calls.begin();
        q.calls.done(&id, &Err("why".into()));
        assert!(q.result(&id, "x", &t, 99).is_err());
        q.event("rain", &t, 99).unwrap();
        let v = q.events(&t, 999);
        let marks: Vec<u32> = v.iter().copied().filter(|t| *t >= qwen::END_OF_TEXT).collect();
        let head = [RESULT, CALL_ID, CALL_ID_END];
        let want = [&[EVENT_SLOT][..], &head, &[STARTED, RESULT_END], &head, &[STARTED, RESULT_END], &head, &[ANSWER, ANSWER_END, RESULT_END], &head, &[ANSWER, ANSWER_END, RESULT_END], &[EVENT, EVENT_END, EVENT_SLOT_END]].concat();
        assert_eq!(marks, want);
        assert!(q.events(&t, 999).is_empty());
    }
}
