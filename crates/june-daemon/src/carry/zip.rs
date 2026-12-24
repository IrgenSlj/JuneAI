//! A zip of stored entries with nothing optional in it: no dates, no
//! compression, no comments. So the same content gives the same bytes, and a
//! reader can tell a whole file from any other by writing it again.

const LOCAL: [u8; 4] = *b"PK\x03\x04";
const CENTRAL: [u8; 4] = *b"PK\x01\x02";
const END: [u8; 4] = *b"PK\x05\x06";
/// The bytes of a local header after its signature, up to the name.
const HEAD: usize = 26;

/// A name and its content.
pub(super) type Entry = (String, Vec<u8>);

pub(super) fn write(entries: &[Entry]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for (name, body) in entries {
        let mut head = Vec::with_capacity(HEAD);
        // Version 2.0, names in UTF-8, stored, 1980-01-01 at 00:00.
        for field in [20, 0x0800, 0, 0, 0x21] {
            head.extend(two(field));
        }
        head.extend(crc32(body).to_le_bytes());
        head.extend(four(body.len()));
        head.extend(four(body.len()));
        head.extend(two(name.len()));
        head.extend(two(0));

        central.extend(CENTRAL);
        central.extend(two(20));
        central.extend(&head);
        // No comment, the first disk, no attributes.
        central.extend([0; 10]);
        central.extend(four(out.len()));
        central.extend(name.as_bytes());

        out.extend(LOCAL);
        out.extend(head);
        out.extend(name.as_bytes());
        out.extend(body);
    }
    let start = out.len();
    out.extend(&central);
    out.extend(END);
    out.extend([0; 4]);
    out.extend(two(entries.len()));
    out.extend(two(entries.len()));
    out.extend(four(central.len()));
    out.extend(four(start));
    out.extend(two(0));
    out
}

/// The entries of `bytes`, if [`write`] would give those very bytes for them:
/// what is torn, doubled, damaged or added to is no such file.
pub(super) fn read(bytes: &[u8]) -> Option<Vec<Entry>> {
    let mut entries = Vec::new();
    let mut rest = bytes;
    while let Some(head) = rest.strip_prefix(&LOCAL) {
        let size = u32::from_le_bytes(head.get(14..18)?.try_into().ok()?);
        let name = u16::from_le_bytes(head.get(22..24)?.try_into().ok()?);
        let (_, after) = head.split_at_checked(HEAD)?;
        let (name, after) = after.split_at_checked(name.into())?;
        let (body, after) = after.split_at_checked(size.try_into().ok()?)?;
        entries.push((String::from_utf8(name.to_vec()).ok()?, body.to_vec()));
        rest = after;
    }
    (write(&entries) == bytes).then_some(entries)
}

/// A number the format keeps in two bytes. One too large for them comes out
/// wrong, and the file then does not read back.
fn two(number: usize) -> [u8; 2] {
    u16::try_from(number).unwrap_or(u16::MAX).to_le_bytes()
}

fn four(number: usize) -> [u8; 4] {
    u32::try_from(number).unwrap_or(u32::MAX).to_le_bytes()
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 * (crc & 1))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checksum_is_the_published_one() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn only_the_very_bytes_that_were_written_are_read() {
        let entries = vec![
            ("mimetype".to_owned(), b"x".to_vec()),
            ("a/ü.md".to_owned(), b"one\ntwo\n".to_vec()),
            ("empty".to_owned(), Vec::new()),
        ];
        let whole = write(&entries);
        assert_eq!(read(&whole), Some(entries));
        for length in 0..whole.len() {
            assert_eq!(read(&whole[..length]), None, "cut to {length}");
        }
        for at in 0..whole.len() {
            let mut odd = whole.clone();
            odd[at] ^= 1;
            assert_ne!(read(&odd), read(&whole), "byte {at}");
        }
        assert_eq!(read(&[&whole[..], b"more"].concat()), None);
        // It says four gigabytes and holds none.
        let mut large = write(&[("a".to_owned(), Vec::new())]);
        large[18..22].fill(0xFF);
        assert_eq!(read(&large), None);
    }
}
