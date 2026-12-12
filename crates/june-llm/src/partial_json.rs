//! A parser for JSON cut at any byte, to show streamed tool arguments.
//!
//! Complete input parses exactly as serde_json does. Truncated input yields
//! the value so far: open containers close, an unterminated string closes, and
//! anything that cannot be a value yet (a bare `-`, `tr`, a key without a
//! value, a trailing comma) is dropped. Invalid input gives `None`.
//!
//! A number cut mid-digits shows the digits so far, so the value can change as
//! more arrive: `[1` is `[1]`, then `[12` is `[12]`.

use serde_json::{Map, Value};

const MAX_DEPTH: usize = 128;

/// Best-effort value of `input`, which may end anywhere.
pub fn parse_partial(input: &str) -> Option<Value> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    if parser.at_end() {
        return None;
    }
    match parser.value(0).ok()? {
        Out::Done(value) => {
            parser.skip_ws();
            parser.at_end().then_some(value)
        }
        Out::Cut(value) => value,
    }
}

/// A finished value, or the input ended inside it (with what survives of it).
enum Out {
    Done(Value),
    Cut(Option<Value>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn at_end(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<Out, ()> {
        match self.peek() {
            None => Ok(Out::Cut(None)),
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'"') => {
                let (text, complete) = self.string()?;
                let value = Value::String(text);
                Ok(if complete {
                    Out::Done(value)
                } else {
                    Out::Cut(Some(value))
                })
            }
            Some(b't') => self.literal(b"true", Value::Bool(true)),
            Some(b'f') => self.literal(b"false", Value::Bool(false)),
            Some(b'n') => self.literal(b"null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(()),
        }
    }

    fn literal(&mut self, word: &[u8], value: Value) -> Result<Out, ()> {
        let rest = &self.bytes[self.pos..];
        if rest.len() < word.len() {
            return if word.starts_with(rest) {
                self.pos = self.bytes.len();
                Ok(Out::Cut(None))
            } else {
                Err(())
            };
        }
        if &rest[..word.len()] == word {
            self.pos += word.len();
            Ok(Out::Done(value))
        } else {
            Err(())
        }
    }

    fn number(&mut self) -> Result<Out, ()> {
        let start = self.pos;
        let digits = |parser: &mut Self| {
            let from = parser.pos;
            while matches!(parser.peek(), Some(b'0'..=b'9')) {
                parser.pos += 1;
            }
            parser.pos - from
        };
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            None => return Ok(Out::Cut(None)),
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(());
                }
            }
            Some(b'1'..=b'9') => {
                digits(self);
            }
            Some(_) => return Err(()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if digits(self) == 0 {
                return if self.at_end() {
                    Ok(Out::Cut(None))
                } else {
                    Err(())
                };
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if digits(self) == 0 {
                return if self.at_end() {
                    Ok(Out::Cut(None))
                } else {
                    Err(())
                };
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
        serde_json::from_str::<Value>(text)
            .map(Out::Done)
            .map_err(|_| ())
    }

    /// Reads a string at the opening quote. `true` means it was terminated;
    /// otherwise the text so far, minus any incomplete escape.
    fn string(&mut self) -> Result<(String, bool), ()> {
        self.pos += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(byte) = self.peek() else {
                return Ok((into_string(out)?, false));
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok((into_string(out)?, true));
                }
                0..=0x1f => return Err(()),
                b'\\' => {
                    let Some(escape) = self.bytes.get(self.pos + 1).copied() else {
                        self.pos = self.bytes.len();
                        return Ok((into_string(out)?, false));
                    };
                    let simple = match escape {
                        b'"' => Some(b'"'),
                        b'\\' => Some(b'\\'),
                        b'/' => Some(b'/'),
                        b'b' => Some(0x08),
                        b'f' => Some(0x0c),
                        b'n' => Some(b'\n'),
                        b'r' => Some(b'\r'),
                        b't' => Some(b'\t'),
                        _ => None,
                    };
                    if let Some(simple) = simple {
                        out.push(simple);
                        self.pos += 2;
                    } else if escape == b'u' {
                        match self.unicode_escape()? {
                            Some(ch) => {
                                let mut buffer = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                            }
                            None => {
                                self.pos = self.bytes.len();
                                return Ok((into_string(out)?, false));
                            }
                        }
                    } else {
                        return Err(());
                    }
                }
                _ => {
                    out.push(byte);
                    self.pos += 1;
                }
            }
        }
    }

    /// Reads `\uXXXX` (and a following low surrogate when needed) at `pos`.
    /// `None` means the input ended inside the escape.
    fn unicode_escape(&mut self) -> Result<Option<char>, ()> {
        let Some(first) = self.hex4(self.pos + 2)? else {
            return Ok(None);
        };
        let after = self.pos + 6;
        match first {
            0xd800..=0xdbff => {
                let rest = &self.bytes[after.min(self.bytes.len())..];
                if rest.len() < 2 {
                    return if rest.is_empty() || rest[0] == b'\\' {
                        Ok(None)
                    } else {
                        Err(())
                    };
                }
                if rest[0] != b'\\' || rest[1] != b'u' {
                    return Err(());
                }
                let Some(second) = self.hex4(after + 2)? else {
                    return Ok(None);
                };
                if !(0xdc00..=0xdfff).contains(&second) {
                    return Err(());
                }
                let code = 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00);
                self.pos = after + 6;
                char::from_u32(code).map(Some).ok_or(())
            }
            0xdc00..=0xdfff => Err(()),
            _ => {
                self.pos = after;
                char::from_u32(first).map(Some).ok_or(())
            }
        }
    }

    /// Four hex digits at `at`; `None` if the input ends first.
    fn hex4(&self, at: usize) -> Result<Option<u32>, ()> {
        let mut value = 0u32;
        for offset in 0..4 {
            let Some(byte) = self.bytes.get(at + offset) else {
                return Ok(None);
            };
            let digit = (*byte as char).to_digit(16).ok_or(())?;
            value = value * 16 + digit;
        }
        Ok(Some(value))
    }

    fn array(&mut self, depth: usize) -> Result<Out, ()> {
        if depth > MAX_DEPTH {
            return Err(());
        }
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Out::Done(Value::Array(items)));
        }
        loop {
            self.skip_ws();
            if self.at_end() {
                return Ok(Out::Cut(Some(Value::Array(items))));
            }
            match self.value(depth)? {
                Out::Done(value) => items.push(value),
                Out::Cut(value) => {
                    items.extend(value);
                    return Ok(Out::Cut(Some(Value::Array(items))));
                }
            }
            self.skip_ws();
            match self.peek() {
                None => return Ok(Out::Cut(Some(Value::Array(items)))),
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Out::Done(Value::Array(items)));
                }
                Some(_) => return Err(()),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Out, ()> {
        if depth > MAX_DEPTH {
            return Err(());
        }
        self.pos += 1;
        let mut map = Map::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Out::Done(Value::Object(map)));
        }
        loop {
            self.skip_ws();
            match self.peek() {
                None => return Ok(Out::Cut(Some(Value::Object(map)))),
                Some(b'"') => {}
                Some(_) => return Err(()),
            }
            let (key, complete) = self.string()?;
            if !complete {
                return Ok(Out::Cut(Some(Value::Object(map))));
            }
            self.skip_ws();
            match self.peek() {
                None => return Ok(Out::Cut(Some(Value::Object(map)))),
                Some(b':') => self.pos += 1,
                Some(_) => return Err(()),
            }
            self.skip_ws();
            if self.at_end() {
                return Ok(Out::Cut(Some(Value::Object(map))));
            }
            match self.value(depth)? {
                Out::Done(value) => {
                    map.insert(key, value);
                }
                Out::Cut(value) => {
                    if let Some(value) = value {
                        map.insert(key, value);
                    }
                    return Ok(Out::Cut(Some(Value::Object(map))));
                }
            }
            self.skip_ws();
            match self.peek() {
                None => return Ok(Out::Cut(Some(Value::Object(map)))),
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Out::Done(Value::Object(map)));
                }
                Some(_) => return Err(()),
            }
        }
    }
}

fn into_string(bytes: Vec<u8>) -> Result<String, ()> {
    String::from_utf8(bytes).map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn table() {
        let cases: Vec<(&str, Option<Value>)> = vec![
            ("", None),
            ("   \n", None),
            ("x", None),
            ("{]", None),
            ("[}", None),
            ("{\"a\":1}x", None),
            ("[1,]", None),
            ("{\"a\":1,}", None),
            ("01", None),
            ("{\"a\"", Some(json!({}))),
            ("{\"a\" ", Some(json!({}))),
            ("{\"a\":", Some(json!({}))),
            ("{\"a\": ", Some(json!({}))),
            ("{\"a\":1,", Some(json!({"a": 1}))),
            ("{\"a\":1, \"b", Some(json!({"a": 1}))),
            ("{\"ml\":30", Some(json!({"ml": 30}))),
            ("{\"a\":-", Some(json!({}))),
            ("{\"a\":1.", Some(json!({}))),
            ("{\"a\":1e", Some(json!({}))),
            ("{\"a\":1e+", Some(json!({}))),
            ("{\"a\":tr", Some(json!({}))),
            ("{\"a\":nul", Some(json!({}))),
            ("{\"a\":fals", Some(json!({}))),
            ("{\"a\":tru}", None),
            ("{\"a\":\"he", Some(json!({"a": "he"}))),
            ("{\"a\":\"he\\", Some(json!({"a": "he"}))),
            ("{\"a\":\"he\\u00", Some(json!({"a": "he"}))),
            ("{\"a\":\"he\\u00e9", Some(json!({"a": "he\u{e9}"}))),
            ("{\"a\":\"\\ud83d", Some(json!({"a": ""}))),
            ("{\"a\":\"\\ud83d\\ude0", Some(json!({"a": ""}))),
            ("{\"a\":\"\\ud83d\\ude00", Some(json!({"a": "\u{1f600}"}))),
            ("{\"a\":\"\\ud83dx\"}", None),
            ("{\"a\":\"\\ude00\"}", None),
            ("{\"a\":\"\\q\"}", None),
            ("\"a\nb\"", None),
            ("[1,2", Some(json!([1, 2]))),
            ("[1,2,", Some(json!([1, 2]))),
            ("[1,[2,", Some(json!([1, [2]]))),
            ("[{\"a\":[tr", Some(json!([{"a": []}]))),
            ("[", Some(json!([]))),
            ("{", Some(json!({}))),
            ("\"abc", Some(json!("abc"))),
            ("tr", None),
            ("-", None),
            ("12", Some(json!(12))),
            ("-1.5e2", Some(json!(-150.0))),
            ("true", Some(json!(true))),
            ("null ", Some(json!(null))),
            ("{\"a\":1,\"a\":2}", Some(json!({"a": 2}))),
        ];
        for (input, expected) in cases {
            assert_eq!(parse_partial(input), expected, "input: {input:?}");
        }
    }

    #[test]
    fn depth_limit_gives_none_not_a_crash() {
        let ok = "[".repeat(128);
        assert!(parse_partial(&ok).is_some());
        let deep = "[".repeat(129);
        assert_eq!(parse_partial(&deep), None);
        let huge = "{\"a\":".repeat(200_000);
        assert_eq!(parse_partial(&huge), None);
    }

    struct Xorshift(u64);

    impl Xorshift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn random_string(rng: &mut Xorshift) -> String {
        const PIECES: [&str; 12] = [
            "a",
            "b",
            " ",
            "\"",
            "\\",
            "\n",
            "\t",
            "\u{e9}",
            "\u{4e2d}",
            "\u{1f600}",
            "\u{1}",
            "/",
        ];
        (0..rng.below(8))
            .map(|_| PIECES[rng.below(PIECES.len() as u64) as usize])
            .collect()
    }

    fn random_value(rng: &mut Xorshift, depth: usize) -> Value {
        let kinds = if depth >= 6 { 6 } else { 8 };
        match rng.below(kinds) {
            0 => Value::Null,
            1 => Value::Bool(rng.below(2) == 0),
            2 => json!(rng.next() as i64),
            3 => json!(rng.below(1000) as f64 / 8.0 - 20.0),
            4 => json!((rng.next() as i64 as f64) * 1e-3),
            5 => Value::String(random_string(rng)),
            6 => Value::Array(
                (0..rng.below(5))
                    .map(|_| random_value(rng, depth + 1))
                    .collect(),
            ),
            _ => Value::Object(
                (0..rng.below(5))
                    .map(|_| (random_string(rng), random_value(rng, depth + 1)))
                    .collect(),
            ),
        }
    }

    #[test]
    fn deep_mixed_nesting_past_the_limit_is_none() {
        let deep = "[{\"a\":".repeat(100);
        assert_eq!(parse_partial(&deep), None);
        let closed = format!("{}1{}", "[".repeat(300), "]".repeat(300));
        assert_eq!(parse_partial(&closed), None);
    }

    #[test]
    fn random_byte_mutations_do_not_panic() {
        let mut rng = Xorshift(0xdead_beef_cafe);
        for _ in 0..300 {
            let value = random_value(&mut rng, 0);
            let mut bytes = serde_json::to_string(&value).unwrap().into_bytes();
            for _ in 0..1 + rng.below(4) {
                if bytes.is_empty() {
                    break;
                }
                let at = rng.below(bytes.len() as u64) as usize;
                match rng.below(3) {
                    0 => bytes[at] = rng.next() as u8,
                    1 => {
                        bytes.remove(at);
                    }
                    _ => {
                        const JUNK: &[u8] = b"{}[],:\"\\-0e.tn";
                        bytes.insert(at, JUNK[rng.below(JUNK.len() as u64) as usize]);
                    }
                }
            }
            let text = String::from_utf8_lossy(&bytes).into_owned();
            for end in 0..=text.len() {
                if text.is_char_boundary(end) {
                    let _ = parse_partial(&text[..end]);
                }
            }
        }
    }

    #[test]
    fn every_prefix_is_safe_and_the_whole_matches_serde() {
        for seed in [1u64, 7, 42, 0x9e37_79b9_7f4a_7c15, 12_345_678_901] {
            let mut rng = Xorshift(seed);
            for _ in 0..60 {
                let value = random_value(&mut rng, 0);
                let text = serde_json::to_string(&value).unwrap();
                for end in 0..=text.len() {
                    if text.is_char_boundary(end) {
                        let _ = parse_partial(&text[..end]);
                    }
                }
                let expected: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(parse_partial(&text), Some(expected), "{text}");
            }
        }
    }
}
