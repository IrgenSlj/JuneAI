//! Server-sent events: bytes in, each event's data out.
//!
//! Follows the WHATWG event-stream rules that matter for model APIs: lines end
//! in LF, CRLF or CR; `data:` lines are joined with `\n`; one space after the
//! colon is dropped; comments and other fields are ignored; a blank line ends an
//! event. A final event without a closing blank line is still delivered,
//! because some providers end the stream that way.

#[derive(Default)]
pub struct SseDecoder {
    buffer: Vec<u8>,
    data: Vec<String>,
    first_line: bool,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            data: Vec::new(),
            first_line: true,
        }
    }

    /// Feed bytes as they arrive; returns whole events completed by this chunk.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buffer.extend_from_slice(chunk);
        self.feed(false)
    }

    /// Finish the stream, delivering a final event even without a blank line.
    pub fn finish(&mut self) -> Vec<String> {
        self.feed(true)
    }

    fn feed(&mut self, final_chunk: bool) -> Vec<String> {
        let mut lines = Vec::new();
        let mut cursor = 0;
        while cursor < self.buffer.len() {
            let Some(offset) = self.buffer[cursor..]
                .iter()
                .position(|byte| *byte == b'\r' || *byte == b'\n')
            else {
                break;
            };
            let index = cursor + offset;
            // A trailing CR may be the first half of CRLF; wait for more input.
            if !final_chunk && self.buffer[index] == b'\r' && index + 1 == self.buffer.len() {
                break;
            }
            let line = self.buffer[cursor..index].to_vec();
            let advance = if self.buffer[index] == b'\r'
                && index + 1 < self.buffer.len()
                && self.buffer[index + 1] == b'\n'
            {
                2
            } else {
                1
            };
            lines.push(line);
            cursor = index + advance;
        }
        if final_chunk && cursor < self.buffer.len() {
            lines.push(self.buffer[cursor..].to_vec());
            cursor = self.buffer.len();
        }
        self.buffer.drain(..cursor);

        let mut events = Vec::new();
        for bytes in lines {
            let mut line = String::from_utf8_lossy(&bytes).into_owned();
            if self.first_line {
                self.first_line = false;
                if let Some(rest) = line.strip_prefix('\u{feff}') {
                    line = rest.to_owned();
                }
            }
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(self.data.join("\n"));
                    self.data.clear();
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                self.data
                    .push(value.strip_prefix(' ').unwrap_or(value).to_owned());
            }
        }
        if final_chunk && !self.data.is_empty() {
            events.push(self.data.join("\n"));
            self.data.clear();
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(chunks: &[&[u8]]) -> Vec<String> {
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(decoder.push(chunk));
        }
        events.extend(decoder.finish());
        events
    }

    #[test]
    fn reads_one_event_and_many() {
        assert_eq!(collect(&[b"data: a\n\n"]), ["a"]);
        assert_eq!(collect(&[b"data: a\n\ndata: b\n\n"]), ["a", "b"]);
    }

    #[test]
    fn accepts_crlf_and_cr_and_split_terminators() {
        assert_eq!(collect(&[b"data: a\r\n\r\n"]), ["a"]);
        assert_eq!(collect(&[b"data: a\r\r"]), ["a"]);
        assert_eq!(collect(&[b"data: a\r", b"\n\r", b"\n"]), ["a"]);
        assert_eq!(collect(&[b"data: a\r", b"\ndata: b\r", b"\n"]), ["a\nb"]);
    }

    #[test]
    fn joins_multiline_data_and_drops_comments_and_other_fields() {
        assert_eq!(
            collect(&[b": keepalive\nevent: x\ndata: one\ndata: two\n\n"]),
            ["one\ntwo"]
        );
        assert_eq!(collect(&[b"data:one\ndata:  two\n\n"]), ["one\n two"]);
    }

    #[test]
    fn strips_a_leading_bom_only_once() {
        assert_eq!(collect(&[b"\xEF\xBB\xBFdata: a\n\n"]), ["a"]);
        assert_eq!(collect(&[b"\xEF\xBB", b"\xBFdata: a\n\n"]), ["a"]);
        assert_eq!(
            collect(&["data: a\n\ndata: \u{feff}b\n\n".as_bytes()]),
            ["a", "\u{feff}b"]
        );
    }

    #[test]
    fn delivers_a_final_event_without_a_blank_line() {
        assert_eq!(collect(&[b"data: a"]), ["a"]);
        assert_eq!(collect(&[b"data: a\n"]), ["a"]);
        assert_eq!(collect(&[b"data: a\n\ndata: b"]), ["a", "b"]);
        assert_eq!(collect(&[b"data: a\r"]), ["a"]);
    }

    #[test]
    fn decodes_utf8_split_across_chunks() {
        let bytes = "data: héllo\n\n".as_bytes();
        assert_eq!(collect(&[&bytes[..8], &bytes[8..]]), ["héllo"]);
    }

    #[test]
    fn tolerates_invalid_utf8_like_the_browser_decoder() {
        assert_eq!(collect(&[b"data: a\xFFb\n\n"]), ["a\u{fffd}b"]);
    }
}
