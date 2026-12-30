//! scrypt ([RFC 7914](https://www.rfc-editor.org/rfc/rfc7914)): makes a key
//! from a pass phrase, slowly and with much memory, so that guessing costs.

use std::num::NonZeroU32;

use ring::pbkdf2;

/// Sixteen words: what the core mixes at once.
type Lane = [u32; 16];

/// Fills `key` from `phrase` and `salt` with 2^`log_n` steps of `r` double
/// lanes, `p` times over. It takes 128 · `r` · 2^`log_n` bytes of memory and
/// returns none where the computer has not that much.
pub(super) fn scrypt(
    phrase: &[u8],
    salt: &[u8],
    log_n: u8,
    (r, p): (usize, usize),
    key: &mut [u8],
) -> Option<()> {
    let steps = 1_usize.checked_shl(log_n.into())?;
    let wide = 2 * r;
    let mut table: Vec<Lane> = Vec::new();
    table.try_reserve_exact(steps.checked_mul(wide)?).ok()?;
    let mut bytes = vec![0; p * wide * 64];
    derive(phrase, salt, &mut bytes);
    for part in bytes.chunks_exact_mut(wide * 64) {
        let mut block = lanes(part);
        mix(&mut block, &mut table, steps);
        for (to, word) in part.chunks_exact_mut(4).zip(block.as_flattened()) {
            to.copy_from_slice(&word.to_le_bytes());
        }
    }
    derive(phrase, &bytes, key);
    Some(())
}

/// PBKDF2 with HMAC-SHA-256 and one round.
fn derive(phrase: &[u8], salt: &[u8], out: &mut [u8]) {
    pbkdf2::derive(
        pbkdf2::PBKDF2_HMAC_SHA256,
        NonZeroU32::MIN,
        salt,
        phrase,
        out,
    );
}

fn lanes(bytes: &[u8]) -> Vec<Lane> {
    let lane = |bytes: &[u8]| {
        let mut lane = [0; 16];
        for (word, bytes) in lane.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        lane
    };
    bytes.chunks_exact(64).map(lane).collect()
}

/// scryptROMix: writes each step of `block` into `table`, then goes as many
/// steps on, each with a line of the table that the step before chose.
fn mix(block: &mut Vec<Lane>, table: &mut Vec<Lane>, steps: usize) {
    let wide = block.len();
    let mut next = vec![[0; 16]; wide];
    table.clear();
    for _ in 0..steps {
        table.extend_from_slice(block);
        mix_block(block, &mut next);
        std::mem::swap(block, &mut next);
    }
    for _ in 0..steps {
        // `steps` is a power of two of at most 32 bits: the low word tells.
        let line = block[wide - 1][0] as usize & (steps - 1);
        for (lane, held) in block.iter_mut().zip(&table[line * wide..]) {
            add(lane, held);
        }
        mix_block(block, &mut next);
        std::mem::swap(block, &mut next);
    }
}

/// scryptBlockMix: `block` into `next`, the even lanes before the odd ones.
fn mix_block(block: &[Lane], next: &mut [Lane]) {
    let mut last = block[block.len() - 1];
    for (at, lane) in block.iter().enumerate() {
        add(&mut last, lane);
        salsa(&mut last);
        next[at / 2 + at % 2 * (block.len() / 2)] = last;
    }
}

fn add(lane: &mut Lane, other: &Lane) {
    for (word, other) in lane.iter_mut().zip(other) {
        *word ^= other;
    }
}

/// Salsa20/8, the core.
fn salsa(lane: &mut Lane) {
    let mut x = *lane;
    let mut quarter = |a: usize, b: usize, c: usize, d: usize| {
        x[b] ^= x[a].wrapping_add(x[d]).rotate_left(7);
        x[c] ^= x[b].wrapping_add(x[a]).rotate_left(9);
        x[d] ^= x[c].wrapping_add(x[b]).rotate_left(13);
        x[a] ^= x[d].wrapping_add(x[c]).rotate_left(18);
    };
    for _ in 0..4 {
        quarter(0, 4, 8, 12);
        quarter(5, 9, 13, 1);
        quarter(10, 14, 2, 6);
        quarter(15, 3, 7, 11);
        quarter(0, 1, 2, 3);
        quarter(5, 6, 7, 4);
        quarter(10, 11, 8, 9);
        quarter(15, 12, 13, 14);
    }
    for (word, mixed) in lane.iter_mut().zip(x) {
        *word = word.wrapping_add(mixed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values that RFC 7914 publishes, but the one that needs 1 GB.
    #[test]
    fn it_gives_the_published_values() {
        for (phrase, salt, log_n, cost, key) in [
            (
                "",
                "",
                4,
                (1, 1),
                "77d6576238657b203b19ca42c18a0497f16b4844e3074ae8dfdffa3fede21442\
                 fcd0069ded0948f8326a753a0fc81f17e8d3e0fb2e0d3628cf35e20c38d18906",
            ),
            (
                "password",
                "NaCl",
                10,
                (8, 16),
                "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b373162\
                 2eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640",
            ),
            (
                "pleaseletmein",
                "SodiumChloride",
                14,
                (8, 1),
                "7023bdcb3afd7348461c06cd81fd38ebfda8fbba904f8e3ea9b543f6545da1f2\
                 d5432955613f0fcf62d49705242a9af9e61e85dc0d651e40dfcf017b45575887",
            ),
        ] {
            let mut made = [0; 64];
            scrypt(phrase.as_bytes(), salt.as_bytes(), log_n, cost, &mut made).unwrap();
            assert_eq!(june_core::hex(&made), key, "{phrase}");
        }
    }

    #[test]
    fn more_memory_than_there_is_is_refused_and_does_not_end_june() {
        assert_eq!(scrypt(b"", b"", 55, (8, 1), &mut [0; 32]), None);
        assert_eq!(scrypt(b"", b"", 64, (8, 1), &mut [0; 32]), None);
    }
}
