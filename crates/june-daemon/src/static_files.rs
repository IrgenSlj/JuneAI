//! Serving the built UI. Paths are resolved and then checked to still be inside
//! the static folder, so no encoding trick reaches a file outside it. Unknown
//! paths get index.html, because the UI routes on the client.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use percent_encoding::percent_decode_str;
use sha2::{Digest, Sha256};

#[derive(Debug)]
pub struct StaticFile {
    pub body: Bytes,
    pub content_type: &'static str,
    pub script_hashes: Vec<String>,
}

type Cache = Mutex<HashMap<PathBuf, Arc<StaticFile>>>;

fn held(cache: &Cache) -> MutexGuard<'_, HashMap<PathBuf, Arc<StaticFile>>> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

pub async fn serve(root: &Path, url_path: &str, cache: &Cache) -> Option<Arc<StaticFile>> {
    if !valid_percent_encoding(url_path) {
        return None;
    }
    let decoded = percent_decode_str(url_path)
        .decode_utf8()
        .ok()?
        .into_owned();
    if decoded.contains('\0') {
        return None;
    }
    let candidate = resolve_in_root(root, &decoded);
    if candidate != root && !candidate.starts_with(root) {
        return None;
    }
    if let Some(hit) = held(cache).get(&candidate).cloned() {
        return Some(hit);
    }
    if let Some(file) = load(&candidate).await {
        held(cache).insert(candidate, file.clone());
        return Some(file);
    }
    if Path::new(&decoded).extension().is_none() {
        let index = root.join("index.html");
        if let Some(hit) = held(cache).get(&index).cloned() {
            return Some(hit);
        }
        if let Some(file) = load(&index).await {
            held(cache).insert(index, file.clone());
            return Some(file);
        }
    }
    None
}

fn valid_percent_encoding(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len()
                || !bytes[index + 1].is_ascii_hexdigit()
                || !bytes[index + 2].is_ascii_hexdigit()
            {
                return false;
            }
            index += 3;
        } else {
            index += 1;
        }
    }
    true
}

fn resolve_in_root(root: &Path, decoded: &str) -> PathBuf {
    let mut resolved = root.to_path_buf();
    for segment in decoded.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                resolved.pop();
            }
            other => resolved.push(other),
        }
    }
    resolved
}

async fn load(path: &Path) -> Option<Arc<StaticFile>> {
    let metadata = tokio::fs::metadata(path).await.ok()?;
    if !metadata.is_file() {
        return None;
    }
    let body = tokio::fs::read(path).await.ok()?;
    let content_type = content_type(path);
    let script_hashes = if content_type.starts_with("text/html") {
        inline_script_hashes(&String::from_utf8_lossy(&body))
    } else {
        Vec::new()
    };
    Some(Arc::new(StaticFile {
        body: Bytes::from(body),
        content_type,
        script_hashes,
    }))
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// CSP hashes of inline scripts, for HTML files.
pub fn inline_script_hashes(html: &str) -> Vec<String> {
    let mut hashes = Vec::new();
    let mut cursor = 0;
    while let Some(relative) = find_ci(&html[cursor..], "<script") {
        let open = cursor + relative + "<script".len();
        let Some(tag_relative) = html[open..].find('>') else {
            cursor = open;
            continue;
        };
        let tag_end = open + tag_relative;
        let tag = &html[open..tag_end];
        let body_start = tag_end + 1;
        let Some(close_relative) = find_ci(&html[body_start..], "</script>") else {
            cursor = body_start;
            continue;
        };
        let close = body_start + close_relative;
        let code = &html[body_start..close];
        if !has_src_attribute(tag) && !code.trim().is_empty() {
            hashes.push(format!(
                "'sha256-{}'",
                base64(Sha256::digest(code.as_bytes()).as_slice())
            ));
        }
        cursor = close + "</script>".len();
    }
    hashes
}

fn has_src_attribute(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    let mut start = 0;
    while let Some(relative) = find_ci(&tag[start..], "src=") {
        let index = start + relative;
        if index == 0 || !is_word_byte(bytes[index - 1]) {
            return true;
        }
        start = index + 1;
    }
    false
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    let haystack = haystack.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return Some(0);
    }
    if haystack.len() < needle.len() {
        return None;
    }
    (0..=haystack.len() - needle.len())
        .find(|index| haystack[*index..*index + needle.len()].eq_ignore_ascii_case(needle))
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = u32::from(chunk[0]);
        let second = u32::from(chunk.get(1).copied().unwrap_or(0));
        let third = u32::from(chunk.get(2).copied().unwrap_or(0));
        encoded.push(ALPHABET[(first >> 2) as usize] as char);
        encoded.push(ALPHABET[(((first & 0b11) << 4) | (second >> 4)) as usize] as char);
        encoded.push(if chunk.len() > 1 {
            ALPHABET[(((second & 0b1111) << 2) | (third >> 6)) as usize] as char
        } else {
            '='
        });
        encoded.push(if chunk.len() > 2 {
            ALPHABET[(third & 0b11_1111) as usize] as char
        } else {
            '='
        });
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_inline_scripts_and_skips_src_scripts() {
        let html = concat!(
            "<script>window.boot=1</script>",
            "<script src=\"app.js\"></script>",
            "<script>   </script>"
        );
        assert_eq!(
            inline_script_hashes(html),
            vec!["'sha256-jajxeYVIwRnpYeIdQAnrCVaykHVFfL+sKIgsbVjP93M='".to_string()]
        );
    }

    #[test]
    fn tag_matching_is_case_insensitive() {
        assert_eq!(
            inline_script_hashes("<SCRIPT>window.boot=1</SCRIPT>").len(),
            1
        );
    }

    #[test]
    fn rejects_malformed_percent_escapes() {
        assert!(valid_percent_encoding("/chat"));
        assert!(valid_percent_encoding("/%2e%2e/secret"));
        assert!(valid_percent_encoding("/caf%C3%A9"));
        assert!(!valid_percent_encoding("/%zz"));
        assert!(!valid_percent_encoding("/%2"));
        assert!(!valid_percent_encoding("/%"));
    }

    #[test]
    fn base64_pads_short_inputs() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
    }
}
