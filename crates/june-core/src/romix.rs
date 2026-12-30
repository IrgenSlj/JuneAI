//! The slow part of scrypt ([RFC 7914](https://www.rfc-editor.org/rfc/rfc7914)),
//! which is numbers alone. It lives here because this crate is optimised in
//! each build: unoptimised, one pass phrase takes some seconds.

/// Sixteen words: what the core mixes at once.
pub type Lane = [u32; 16];

/// scryptROMix: writes each step of `block` into `table`, then goes as many
/// steps on, each with a line of the table that the step before chose. `steps`
/// is a power of two of at most 32 bits.
pub fn mix(block: &mut Vec<Lane>, table: &mut Vec<Lane>, steps: usize) {
    let wide = block.len();
    let mut next = vec![[0; 16]; wide];
    table.clear();
    for _ in 0..steps {
        table.extend_from_slice(block);
        mix_block(block, &mut next);
        std::mem::swap(block, &mut next);
    }
    for _ in 0..steps {
        // So the low word tells.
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
