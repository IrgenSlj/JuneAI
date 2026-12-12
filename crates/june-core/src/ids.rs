//! Vault ids: a type prefix plus a ULID, e.g. `th_01JD3K9V2Q8XN4M6P0R7S5T1WB`.
//!
//! The behaviour matches the retired TypeScript reference (tag
//! `workspace-final`, `packages/core/src/ids.ts`). The generator keeps order within
//! one millisecond by incrementing the random part, and steps it back if the
//! clock does. Randomness is supplied by the caller, so the core stays portable.

use std::fmt;

const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const TIME_LEN: usize = 10;
const RANDOM_LEN: usize = 16;
const MAX_TIME: i64 = (1_i64 << 48) - 1;
const MAX_RANDOM: u128 = (1_u128 << 80) - 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IdKind {
    Thread,
    Note,
    Plan,
}

impl IdKind {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Thread => "th",
            Self::Note => "nt",
            Self::Plan => "pl",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IdError {
    TimeOutOfRange(i64),
    RandomOverflow,
}

impl fmt::Display for IdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TimeOutOfRange(time) => write!(formatter, "time out of ULID range: {time}"),
            Self::RandomOverflow => formatter.write_str("ULID random overflow"),
        }
    }
}

impl std::error::Error for IdError {}

/// The monotonic state behind an id generator. Callers hold it behind their
/// own lock when several requests can generate ids at once.
#[derive(Clone, Debug)]
pub struct IdState {
    last_time: i64,
    last_random: u128,
}

impl Default for IdState {
    fn default() -> Self {
        Self {
            last_time: -1,
            last_random: 0,
        }
    }
}

impl IdState {
    pub fn new() -> Self {
        Self::default()
    }

    /// The next id. `random80` is used only when time moves forward; within the
    /// same millisecond (or after a clock step back) the previous random part
    /// is incremented so ids stay ordered.
    pub fn next(&mut self, kind: IdKind, now_ms: i64, random80: u128) -> Result<String, IdError> {
        if !(0..=MAX_TIME).contains(&now_ms) {
            return Err(IdError::TimeOutOfRange(now_ms));
        }
        if now_ms <= self.last_time {
            if self.last_random == MAX_RANDOM {
                return Err(IdError::RandomOverflow);
            }
            self.last_random += 1;
        } else {
            self.last_time = now_ms;
            self.last_random = random80 & MAX_RANDOM;
        }
        Ok(format_id(kind, self.last_time, self.last_random))
    }
}

/// Render an id from its parts. `random80` is masked to 80 bits.
pub fn format_id(kind: IdKind, time_ms: i64, random80: u128) -> String {
    format!(
        "{}_{}{}",
        kind.prefix(),
        encode(time_ms as u64 as u128, TIME_LEN),
        encode(random80 & MAX_RANDOM, RANDOM_LEN)
    )
}

fn encode(value: u128, length: usize) -> String {
    let mut out = vec![b'0'; length];
    let mut value = value;
    for index in (0..length).rev() {
        out[index] = ALPHABET[(value & 31) as usize];
        value >>= 5;
    }
    String::from_utf8(out).expect("the ULID alphabet is ASCII")
}

/// Whether `value` is any vault id in the reference's format.
pub fn is_id(value: &str) -> bool {
    [IdKind::Thread, IdKind::Note, IdKind::Plan]
        .into_iter()
        .any(|kind| is_id_kind(value, kind))
}

pub fn is_id_kind(value: &str, kind: IdKind) -> bool {
    let Some(rest) = value
        .strip_prefix(kind.prefix())
        .and_then(|s| s.strip_prefix('_'))
    else {
        return false;
    };
    rest.len() == TIME_LEN + RANDOM_LEN && rest.bytes().all(is_crockford)
}

pub fn is_thread_id(value: &str) -> bool {
    is_id_kind(value, IdKind::Thread)
}

fn is_crockford(byte: u8) -> bool {
    byte.is_ascii_digit()
        || (byte.is_ascii_uppercase() && !matches!(byte, b'I' | b'L' | b'O' | b'U'))
}

/// The creation time embedded in an id, when the id is well formed.
pub fn id_time(id: &str) -> Option<i64> {
    if !is_id(id) {
        return None;
    }
    let mut value: i64 = 0;
    for byte in id.as_bytes()[3..3 + TIME_LEN].iter() {
        value = value * 32 + decode(*byte)?;
    }
    Some(value)
}

fn decode(byte: u8) -> Option<i64> {
    ALPHABET
        .iter()
        .position(|candidate| *candidate == byte)
        .map(|index| index as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_zeroes_and_counts() {
        assert_eq!(
            format_id(IdKind::Thread, 0, 0),
            "th_00000000000000000000000000"
        );
        assert_eq!(
            format_id(IdKind::Thread, 1, 0),
            "th_00000000010000000000000000"
        );
        let all = format_id(IdKind::Thread, MAX_TIME, MAX_RANDOM);
        assert_eq!(all.len(), 29);
        assert!(is_thread_id(&all));
        assert_eq!(id_time(&all), Some(MAX_TIME));
    }

    #[test]
    fn keeps_order_within_a_millisecond_and_across_a_step_back() {
        let mut state = IdState::new();
        let first = state.next(IdKind::Thread, 5, 7).unwrap();
        let second = state.next(IdKind::Thread, 5, 999).unwrap();
        let third = state.next(IdKind::Thread, 4, 999).unwrap();
        assert!(first < second);
        assert!(second < third);
        assert_eq!(id_time(&first), Some(5));
    }

    #[test]
    fn rejects_times_outside_the_ulid_range_and_random_overflow() {
        let mut state = IdState::new();
        assert_eq!(
            state.next(IdKind::Thread, -1, 0),
            Err(IdError::TimeOutOfRange(-1))
        );
        assert_eq!(
            state.next(IdKind::Thread, MAX_TIME + 1, 0),
            Err(IdError::TimeOutOfRange(MAX_TIME + 1))
        );
        let mut full = IdState::new();
        full.next(IdKind::Thread, 1, MAX_RANDOM).unwrap();
        assert_eq!(
            full.next(IdKind::Thread, 1, 0),
            Err(IdError::RandomOverflow)
        );
    }

    #[test]
    fn validates_prefix_and_crockford_alphabet() {
        assert!(is_id("th_01JD3K9V2Q8XN4M6P0R7S5T1WB"));
        assert!(is_id("nt_01JD3K9V2Q8XN4M6P0R7S5T1WB"));
        assert!(!is_id("th_01JD3K9V2Q8XN4M6P0R7S5T1WI"));
        assert!(!is_id("th_01JD3K9V2Q8XN4M6P0R7S5T1W"));
        assert!(!is_thread_id("nt_01JD3K9V2Q8XN4M6P0R7S5T1WB"));
        assert!(!is_id("xx_01JD3K9V2Q8XN4M6P0R7S5T1WB"));
        assert_eq!(id_time("nope"), None);
    }
}
