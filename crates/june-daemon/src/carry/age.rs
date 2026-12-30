//! The lock of a `.june` file: [age, version 1](https://c2sp.org/age), with a
//! pass phrase and nothing else. Other programs open what June locks, and
//! June what they lock. A header says how to make the file's key from the
//! phrase, and is sealed with it; the content follows in chunks, each sealed.

use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use ring::{hkdf, hmac};

use super::scrypt::scrypt;

const VERSION: &str = "age-encryption.org/v1";
const LABEL: &[u8] = b"age-encryption.org/v1/scrypt";
/// How hard June makes a phrase to guess: 2^18 steps, 256 MB for a moment.
pub(super) const WORK: u8 = if cfg!(test) { 4 } else { 18 };
/// The most a file may ask for, 1 GB: it is not trusted yet.
const MOST_WORK: u8 = 20;
const CHUNK: usize = 64 * 1024;
const TAG: usize = 16;
const SALT: usize = 16;
const KEY: usize = 16;

/// Why a locked file stays shut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shut {
    /// It is damaged, cut short, or not what the format allows.
    Odd,
    /// The phrase is another one, or it is locked in another way.
    Phrase,
    /// It asks for more memory than June gives an unknown file.
    Work,
}

/// Whether `bytes` begin as a locked file does, of any version.
pub(super) fn is_locked(bytes: &[u8]) -> bool {
    bytes.starts_with(b"age-encryption.org/")
}

/// Locks `content` with `phrase`, at 2^`work` steps for each guess. None
/// where the memory for that is missing.
pub(super) fn seal(content: &[u8], phrase: &str, work: u8) -> Option<Vec<u8>> {
    let salt = crate::random::bytes::<SALT>();
    let file_key = crate::random::bytes::<KEY>();
    let mut wrapped = file_key.to_vec();
    wrap_key(phrase, &salt, work)?
        .seal_in_place_append_tag(nonce(0, false), Aad::empty(), &mut wrapped)
        .ok()?;
    let (salt, wrapped) = (encode(&salt), encode(&wrapped));
    let mut out = format!("{VERSION}\n-> scrypt {salt} {work}\n{wrapped}\n---").into_bytes();
    let mac = hmac::sign(&mac_key(&file_key), &out);
    out.extend(format!(" {}\n", encode(mac.as_ref())).into_bytes());
    let start = crate::random::bytes::<16>();
    out.extend(start);
    let key = payload_key(&file_key, &start);
    // An empty content is one empty chunk.
    let count = content.len().div_ceil(CHUNK).max(1);
    for at in 0..count {
        let end = content.len().min((at + 1) * CHUNK);
        let mut chunk = content[at * CHUNK..end].to_vec();
        let nonce = nonce(at as u64, at + 1 == count);
        key.seal_in_place_append_tag(nonce, Aad::empty(), &mut chunk)
            .ok()?;
        out.append(&mut chunk);
    }
    Some(out)
}

/// Opens the locked file `bytes` with `phrase`.
pub(super) fn open(bytes: &[u8], phrase: &str) -> Result<Vec<u8>, Shut> {
    let header = read_header(bytes).ok_or(Shut::Odd)?;
    let file_key = header.unlock(phrase)?;
    hmac::verify(&mac_key(&file_key), header.sealed, &header.mac).map_err(|_| Shut::Odd)?;
    open_content(&file_key, header.rest)
}

/// Opens the content, `rest`: what random bytes its key was made with, and
/// the chunks.
fn open_content(file_key: &[u8; KEY], rest: &[u8]) -> Result<Vec<u8>, Shut> {
    let (start, chunks) = rest.split_first_chunk::<16>().ok_or(Shut::Odd)?;
    let key = payload_key(file_key, start);
    let count = chunks.len().div_ceil(CHUNK + TAG);
    let mut content = Vec::with_capacity(chunks.len());
    for (at, chunk) in chunks.chunks(CHUNK + TAG).enumerate() {
        let mut chunk = chunk.to_vec();
        let nonce = nonce(at as u64, at + 1 == count);
        let open = key.open_in_place(nonce, Aad::empty(), &mut chunk);
        let open = open.map_err(|_| Shut::Odd)?;
        // Only an empty content ends with an empty chunk.
        if open.is_empty() && at > 0 {
            return Err(Shut::Odd);
        }
        content.extend_from_slice(open);
    }
    if count == 0 {
        return Err(Shut::Odd);
    }
    Ok(content)
}

/// One way to the file's key: its kind, what it says, and what it holds.
struct Stanza<'a> {
    kind: &'a str,
    said: Vec<&'a str>,
    body: Vec<u8>,
}

struct Header<'a> {
    stanzas: Vec<Stanza<'a>>,
    /// What the header's own seal covers.
    sealed: &'a [u8],
    mac: Vec<u8>,
    rest: &'a [u8],
}

impl Header<'_> {
    fn unlock(&self, phrase: &str) -> Result<[u8; KEY], Shut> {
        let Some(stanza) = self.stanzas.iter().find(|one| one.kind == "scrypt") else {
            return Err(Shut::Phrase);
        };
        // A phrase stands alone, or someone who knows it could be deceived.
        let ([_], [salt, work]) = (&self.stanzas[..], &stanza.said[..]) else {
            return Err(Shut::Odd);
        };
        let salt = decode(salt).filter(|salt| salt.len() == SALT);
        let salt = salt.ok_or(Shut::Odd)?;
        let plain = work.bytes().all(|c| c.is_ascii_digit()) && !work.starts_with('0');
        let work = work.parse::<u8>().ok().filter(|_| plain).ok_or(Shut::Odd)?;
        let mut body = stanza.body.clone();
        if body.len() != KEY + TAG {
            return Err(Shut::Odd);
        }
        if work > MOST_WORK {
            return Err(Shut::Work);
        }
        let key = wrap_key(phrase, &salt, work).ok_or(Shut::Work)?;
        let open = key.open_in_place(nonce(0, false), Aad::empty(), &mut body);
        let open = open.map_err(|_| Shut::Phrase)?;
        <[u8; KEY]>::try_from(&*open).map_err(|_| Shut::Odd)
    }
}

/// Reads the header exactly as the format has it, and none otherwise.
fn read_header(bytes: &[u8]) -> Option<Header<'_>> {
    let mut at = 0;
    let mut line = || {
        let from = at;
        let end = from + bytes[from..].iter().position(|byte| *byte == b'\n')?;
        at = end + 1;
        let line = std::str::from_utf8(&bytes[from..end]).ok()?;
        let plain = line.bytes().all(|c| (b' '..=b'~').contains(&c));
        plain.then_some((from, line))
    };
    if line()?.1 != VERSION {
        return None;
    }
    let mut stanzas = Vec::new();
    loop {
        let (from, words) = line()?;
        if let Some(mac) = words.strip_prefix("--- ") {
            let mac = decode(mac).filter(|mac| mac.len() == 32)?;
            let rest = &bytes[at..];
            if stanzas.is_empty() || rest.len() < 16 {
                return None;
            }
            let sealed = &bytes[..from + 3];
            return Some(Header {
                stanzas,
                sealed,
                mac,
                rest,
            });
        }
        let mut said = words.strip_prefix("-> ")?.split(' ');
        let kind = said.next()?;
        let said: Vec<&str> = said.collect();
        if kind.is_empty() || said.contains(&"") {
            return None;
        }
        // Lines of 64 characters, and a shorter one, or an empty one, last.
        let mut body = Vec::new();
        loop {
            let (_, part) = line()?;
            if part.len() > 64 {
                return None;
            }
            body.append(&mut decode(part)?);
            if part.len() < 64 {
                break;
            }
        }
        stanzas.push(Stanza { kind, said, body });
    }
}

fn wrap_key(phrase: &str, salt: &[u8], work: u8) -> Option<LessSafeKey> {
    let mut key = [0; 32];
    scrypt(
        phrase.as_bytes(),
        &[LABEL, salt].concat(),
        work,
        (8, 1),
        &mut key,
    )?;
    Some(sealing(&key))
}

fn sealing(key: &[u8; 32]) -> LessSafeKey {
    let key = UnboundKey::new(&CHACHA20_POLY1305, key);
    LessSafeKey::new(key.expect("the key has the length that the cipher takes"))
}

fn mac_key(file_key: &[u8; KEY]) -> hmac::Key {
    hmac::Key::new(hmac::HMAC_SHA256, &expand(file_key, &[], b"header"))
}

fn payload_key(file_key: &[u8; KEY], start: &[u8]) -> LessSafeKey {
    sealing(&expand(file_key, start, b"payload"))
}

/// HKDF with SHA-256.
fn expand(key: &[u8], salt: &[u8], what: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    let made = hkdf::Salt::new(hkdf::HKDF_SHA256, salt).extract(key);
    made.expand(&[what], hkdf::HKDF_SHA256)
        .and_then(|made| made.fill(&mut out))
        .expect("the length asked for is the one that SHA-256 gives");
    out
}

/// The number of the chunk at `at`, and whether it is the last.
fn nonce(at: u64, last: bool) -> Nonce {
    let mut nonce = [0; NONCE_LEN];
    nonce[3..11].copy_from_slice(&at.to_be_bytes());
    nonce[11] = last.into();
    Nonce::assume_unique_for_key(nonce)
}

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Base64 without padding.
fn encode(bytes: &[u8]) -> String {
    let mut out = String::new();
    for part in bytes.chunks(3) {
        let mut held = [0; 4];
        held[1..=part.len()].copy_from_slice(part);
        let held = u32::from_be_bytes(held);
        for at in 0..=part.len() {
            let letter = held >> (18 - 6 * at) & 63;
            out.push(LETTERS[letter as usize].into());
        }
    }
    out
}

/// Reads base64 without padding; none if [`encode`] would write it otherwise.
fn decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for part in text.as_bytes().chunks(4) {
        let mut held = 0;
        for (at, letter) in part.iter().enumerate() {
            let value = LETTERS.iter().position(|one| one == letter)?;
            held |= (value as u32) << (18 - 6 * at);
        }
        out.extend_from_slice(&held.to_be_bytes()[1..part.len()]);
    }
    (encode(&out) == text).then_some(out)
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    /// Quick to guess and quick to test.
    const LIGHT: u8 = 4;
    const PHRASE: &str = "four plain words here";

    #[test]
    fn what_is_locked_opens_with_its_phrase_and_no_other() {
        for size in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK, 3 * CHUNK + 5] {
            let content: Vec<u8> = (0..size).map(|at| (at % 251) as u8).collect();
            let locked = seal(&content, PHRASE, LIGHT).unwrap();
            assert!(is_locked(&locked));
            assert_eq!(open(&locked, PHRASE), Ok(content), "{size}");
            assert_eq!(open(&locked, "four plain words"), Err(Shut::Phrase));
        }
    }

    #[test]
    fn nothing_of_the_content_shows_and_no_two_files_are_alike() {
        let content = b"me/about.md The person plays chess.";
        let [one, two] = [(); 2].map(|()| seal(content, PHRASE, LIGHT).unwrap());
        assert_ne!(one, two);
        assert!(!one.windows(5).any(|bytes| bytes == b"chess"));
    }

    #[test]
    fn a_changed_or_cut_file_opens_nowhere() {
        let locked = seal(&vec![7; CHUNK + 9], PHRASE, LIGHT).unwrap();
        let header = locked
            .windows(4)
            .position(|bytes| bytes == b"--- ")
            .unwrap()
            + 48;
        let places = (0..header + 40).chain([header + CHUNK + 20, locked.len() - 1]);
        for at in places {
            let mut changed = locked.clone();
            changed[at] ^= 1;
            assert!(open(&changed, PHRASE).is_err(), "a byte changed at {at}");
        }
        for end in [
            0,
            21,
            header,
            header + 16,
            header + 16 + CHUNK + TAG,
            locked.len() - 1,
        ] {
            assert!(open(&locked[..end], PHRASE).is_err(), "cut at {end}");
        }
        assert!(open(&[&locked[..], b"x"].concat(), PHRASE).is_err());
    }

    #[test]
    fn a_file_may_not_ask_for_all_the_memory() {
        let locked = seal(b"x", PHRASE, LIGHT).unwrap();
        let locked = String::from_utf8_lossy(&locked[..80]).replacen(" 4\n", " 21\n", 1);
        let whole = [locked.as_bytes(), &[0; 200]].concat();
        assert!(open(&whole, PHRASE).is_err());
        let mut stanza = read_header(&seal(b"x", PHRASE, LIGHT).unwrap()).map(|header| {
            let one = &header.stanzas[0];
            (one.said[0].to_owned(), one.body.clone())
        });
        let (salt, body) = stanza.take().unwrap();
        let header = Header {
            stanzas: vec![Stanza {
                kind: "scrypt",
                said: vec![&salt, "21"],
                body,
            }],
            sealed: &[],
            mac: Vec::new(),
            rest: &[],
        };
        assert_eq!(header.unlock(PHRASE), Err(Shut::Work));
    }

    /// The public test files (`tests/fixtures/age/README.md`). June has no
    /// key but a phrase: a file for another key ends where that is asked for,
    /// and its content is opened with the file key that the test names.
    #[test]
    fn it_opens_and_refuses_the_public_test_files_as_they_say() {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/age");
        let mut count = 0;
        for file in std::fs::read_dir(folder).unwrap() {
            let path = file.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if name == "README.md" {
                continue;
            }
            count += 1;
            let bytes = std::fs::read(&path).unwrap();
            let end = bytes.windows(2).position(|two| two == b"\n\n").unwrap();
            let told = std::str::from_utf8(&bytes[..end]).unwrap();
            let file = &bytes[end + 2..];
            let said = |key: &str| {
                let mut lines = told.lines();
                lines.find_map(|line| line.strip_prefix(key)?.strip_prefix(": "))
            };
            let digest = |content: &[u8]| june_core::hex(&Sha256::digest(content));
            let expect = said("expect").unwrap();
            let Some(phrase) = said("passphrase") else {
                let shut = match expect {
                    "header failure" => Shut::Odd,
                    _ => Shut::Phrase,
                };
                assert_eq!(open(file, "x"), Err(shut), "{name}");
                if name.starts_with("stream") && expect != "header failure" {
                    let key = said("file key").unwrap();
                    let key: Vec<u8> = (0..KEY)
                        .map(|at| u8::from_str_radix(&key[2 * at..2 * at + 2], 16).unwrap())
                        .collect();
                    let rest = read_header(file).unwrap().rest;
                    let content = open_content(&key.try_into().unwrap(), rest).ok();
                    let hash = (expect == "success").then(|| said("payload").unwrap().to_owned());
                    assert_eq!(content.map(|content| digest(&content)), hash, "{name}");
                }
                continue;
            };
            let opened = open(file, phrase);
            match expect {
                "success" => {
                    assert_eq!(digest(&opened.unwrap()), said("payload").unwrap(), "{name}");
                }
                "no match" => assert_eq!(opened, Err(Shut::Phrase), "{name}"),
                "header failure" => {
                    assert!(matches!(opened, Err(Shut::Odd | Shut::Work)), "{name}");
                }
                other => panic!("{name} expects {other}"),
            }
        }
        assert_eq!(count, 59, "each file is there");
    }
}
