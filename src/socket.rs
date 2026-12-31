// WebSocket (RFC 6455), as far as a server needs it: the handshake's answer, and messages in both directions. No extensions.
use std::io::{ErrorKind, Read, Result, Write};

/// What the server answers to a client's key.
pub fn accept(key: &str) -> String { crate::picture::to_base64(&sha1(format!("{key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11").as_bytes())) }
/// SHA-1, which the handshake asks for. It protects nothing here.
fn sha1(b: &[u8]) -> [u8; 20] {
    let mut h = [0x67452301u32, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut m = b.to_vec();
    m.push(0x80);
    while m.len() % 64 != 56 { m.push(0); }
    m.extend((b.len() as u64 * 8).to_be_bytes());
    for block in m.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (x, c) in w.iter_mut().zip(block.chunks_exact(4)) { *x = u32::from_be_bytes([c[0], c[1], c[2], c[3]]); }
        for i in 16..80 { w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1); }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, x) in w.iter().enumerate() {
            let (f, k) = match i / 20 { 0 => (b & c | !b & d, 0x5A827999), 1 => (b ^ c ^ d, 0x6ED9EBA1), 2 => (b & c | b & d | c & d, 0x8F1BBCDC), _ => (b ^ c ^ d, 0xCA62C1D6u32) };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*x);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) { *x = x.wrapping_add(y); }
    }
    let mut o = [0; 20];
    for (c, x) in o.chunks_exact_mut(4).zip(h) { c.copy_from_slice(&x.to_be_bytes()); }
    o
}

#[derive(PartialEq, Debug)]
pub enum Message { Text(String), Binary(Vec<u8>), Ping(Vec<u8>), Pong, /// with the reason's number, if there is one
    Close(Option<u16>) }
/// Reasons to close a connection.
pub const DONE: u16 = 1000;
pub const WRONG: u16 = 1002;
pub const NO_TEXT: u16 = 1007;
pub const TOO_LONG: u16 = 1009;

/// Reads what a client sends, message by message. `begun`: the parts so far of a message that comes in several.
pub struct Reader<R> { r: R, most: usize, begun: Option<(u8, Vec<u8>)> }
/// Why a client is not understood: the number that the connection is closed with.
#[derive(Debug)] pub struct Fault(pub u16);
impl<R: Read> Reader<R> {
    pub fn new(r: R, most: usize) -> Reader<R> { Reader { r, most, begun: None } }
    pub fn next(&mut self) -> Result<std::result::Result<Message, Fault>> {
        loop {
            let mut h = [0; 2];
            self.r.read_exact(&mut h)?;
            let (last, kind, masked, short) = (h[0] & 128 != 0, h[0] & 15, h[1] & 128 != 0, h[1] & 127);
            let control = kind >= 8;
            // clients have to mask what they send; nobody agreed on the bits between
            if !masked || h[0] & 0x70 != 0 || !matches!(kind, 0 | 1 | 2 | 8 | 9 | 10) || control && (!last || short > 125) { return Ok(Err(Fault(WRONG))); }
            let len = match short {
                126 => { let mut b = [0; 2]; self.r.read_exact(&mut b)?; u16::from_be_bytes(b) as u64 }
                127 => { let mut b = [0; 8]; self.r.read_exact(&mut b)?; u64::from_be_bytes(b) }
                n => n as u64,
            };
            if len > (self.most - self.begun.as_ref().map_or(0, |b| b.1.len())) as u64 { return Ok(Err(Fault(TOO_LONG))); }
            let mut mask = [0; 4];
            self.r.read_exact(&mut mask)?;
            // grows with what really comes: a length alone costs the client nothing
            let mut b = vec![];
            self.r.by_ref().take(len).read_to_end(&mut b)?;
            if b.len() as u64 != len { return Err(ErrorKind::UnexpectedEof.into()); }
            for (i, x) in b.iter_mut().enumerate() { *x ^= mask[i % 4]; }
            match (kind, self.begun.take()) {
                (9, begun) => { self.begun = begun; return Ok(Ok(Message::Ping(b))); }
                (10, begun) => { self.begun = begun; return Ok(Ok(Message::Pong)); }
                (8, _) => return Ok(match b.len() { 0 => Ok(Message::Close(None)), 1 => Err(Fault(WRONG)), _ => Ok(Message::Close(Some(u16::from_be_bytes([b[0], b[1]])))) }),
                (0, None) | (1 | 2, Some(_)) => return Ok(Err(Fault(WRONG))),
                (0, Some((k, mut all))) => { all.append(&mut b); self.begun = Some((k, all)); }
                (k, None) => self.begun = Some((k, b)),
                _ => return Ok(Err(Fault(WRONG))),
            }
            if last {
                let (k, all) = self.begun.take().unwrap();
                return Ok(if k == 2 { Ok(Message::Binary(all)) } else { String::from_utf8(all).map(Message::Text).map_err(|_| Fault(NO_TEXT)) });
            }
        }
    }
}
fn frame(w: &mut impl Write, kind: u8, b: &[u8]) -> Result<()> {
    let mut o = Vec::with_capacity(b.len() + 10);
    o.push(128 | kind);
    match b.len() { n @ 0..=125 => o.push(n as u8), n @ 126..=65535 => { o.push(126); o.extend((n as u16).to_be_bytes()); } n => { o.push(127); o.extend((n as u64).to_be_bytes()); } }
    o.extend(b);
    w.write_all(&o)
}
pub fn text(w: &mut impl Write, s: &str) -> Result<()> { frame(w, 1, s.as_bytes()) }
pub fn pong(w: &mut impl Write, b: &[u8]) -> Result<()> { frame(w, 10, b) }
pub fn close(w: &mut impl Write, why: u16) -> Result<()> { frame(w, 8, &why.to_be_bytes()) }
/// How a client says it: for tests.
#[cfg(test)] pub fn masked(first: u8, b: &[u8]) -> Vec<u8> {
    let m = [7u8, 99, 0, 201];
    let mut o = vec![first];
    match b.len() { n @ 0..=125 => o.push(128 | n as u8), n @ 126..=65535 => { o.push(254); o.extend((n as u16).to_be_bytes()); } n => { o.push(255); o.extend((n as u64).to_be_bytes()); } }
    o.extend(m);
    o.extend(b.iter().enumerate().map(|(i, x)| x ^ m[i % 4]));
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn the_handshake_of_the_standard() { assert_eq!(accept("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="); }
    #[test] fn sums_of_the_standard() {
        let hex = |b: &[u8]| sha1(b).iter().map(|x| format!("{x:02x}")).collect::<String>();
        assert_eq!(hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
        assert_eq!(hex(&[b'a'; 1000]), "291e9a6c66994949b57ba5e650361e98fc36b1ba");
    }
    fn all(b: &[u8], most: usize) -> Vec<std::result::Result<Message, u16>> {
        let mut r = Reader::new(b, most);
        let mut v = vec![];
        while let Ok(m) = r.next() { let over = m.is_err(); v.push(m.map_err(|f| f.0)); if over { break; } }
        v
    }
    #[test] fn messages_of_every_length() {
        // the standard's own example, "Hello" with a mask
        assert_eq!(all(&[0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58], 100), [Ok(Message::Text("Hello".into()))]);
        for n in [0usize, 1, 125, 126, 127, 65535, 65536, 200_000] { let b = vec![b'x'; n]; assert_eq!(all(&masked(0x82, &b), 1 << 20), [Ok(Message::Binary(b))], "{n}"); }
    }
    #[test] fn a_message_in_parts_with_a_ping_between() {
        let b = [masked(0x01, b"Hel"), masked(0x89, b"?"), masked(0x00, "lo \u{17c}".as_bytes().split_at(4).0), masked(0x80, "lo \u{17c}".as_bytes().split_at(4).1)].concat();
        assert_eq!(all(&b, 100), [Ok(Message::Ping(b"?".to_vec())), Ok(Message::Text("Hello \u{17c}".into()))]);
    }
    #[test] fn what_no_client_may_send() {
        for (b, why, n) in [(vec![0x81, 0x01, b'a'], "no mask", WRONG), (masked(0xC1, b"a"), "a bit nobody agreed on", WRONG), (masked(0x83, b"a"), "an unknown kind", WRONG), (masked(0x09, b"a"), "a ping in parts", WRONG), (masked(0x89, &[0; 126]), "a long ping", WRONG),
            (masked(0x80, b"a"), "the rest of nothing", WRONG), ([masked(0x01, b"a"), masked(0x81, b"b")].concat(), "a new one before the end", WRONG), (masked(0x81, &[0xff, 0xfe]), "no text", NO_TEXT), (masked(0x82, &[0; 101]), "too long", TOO_LONG),
            ([masked(0x02, &[0; 60]), masked(0x80, &[0; 60])].concat(), "too long in parts", TOO_LONG), (vec![0x82, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0], "an absurd length", TOO_LONG), (masked(0x88, b"a"), "half a reason", WRONG)] {
            assert_eq!(all(&b, 100).pop(), Some(Err(n)), "{why}");
        }
        assert!(all(&masked(0x81, b"Hello")[..8], 100).is_empty(), "cut off");
    }
    #[test] fn the_end() { assert_eq!(all(&[masked(0x88, &1000u16.to_be_bytes()), masked(0x88, b"")].concat(), 100), [Ok(Message::Close(Some(1000))), Ok(Message::Close(None))]); }
    #[test] fn what_the_server_sends_has_no_mask() {
        let of = |n: usize| { let mut o = vec![]; text(&mut o, &"x".repeat(n)).unwrap(); o[..o.len() - n].to_vec() };
        assert_eq!((of(5), of(126), of(65536)), (vec![0x81, 5], vec![0x81, 126, 0, 126], vec![0x81, 127, 0, 0, 0, 0, 0, 1, 0, 0]));
        let mut o = vec![]; close(&mut o, DONE).unwrap(); assert_eq!(o, [0x88, 2, 3, 0xE8]);
    }
}
