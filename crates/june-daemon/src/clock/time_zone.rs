//! Named system TZif zones for the scheduler's Unix clock.

use std::io;

use june_harness::schedule::LocalClock;

mod footer;
use footer::Footer;
#[cfg(any(windows, test))]
mod windows;

const MAX_FILE: usize = 1 << 20;
const HEADER: usize = 44;
const SECOND_MS: i64 = 1_000;
const MINUTE_MS: i64 = 60 * SECOND_MS;

#[derive(Clone, Debug)]
pub struct TimeZone {
    first: Option<i32>,
    transitions: Vec<(i64, Option<i32>)>,
    offsets: Vec<i32>,
    footer: Option<Footer>,
}

impl TimeZone {
    /// Loads a named zone from the operating system's zoneinfo directory.
    #[cfg(unix)]
    pub fn load_system(name: &str) -> io::Result<Self> {
        if !valid_name(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid time zone name",
            ));
        }
        Self::read(&std::path::Path::new("/usr/share/zoneinfo").join(name))
    }

    /// Loads the zone this computer is set to.
    #[cfg(unix)]
    pub fn load_local() -> io::Result<Self> {
        Self::read("/etc/localtime".as_ref())
    }

    #[cfg(unix)]
    fn read(path: &std::path::Path) -> io::Result<Self> {
        use std::fs::File;
        use std::io::Read;

        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_FILE as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::from_tzif(&bytes)
    }

    /// Loads the zone this computer is set to.
    #[cfg(windows)]
    pub fn load_local() -> io::Result<Self> {
        windows::local()
    }

    /// The zone that always follows one rule.
    #[cfg(any(windows, test))]
    fn ruled(rule: Footer) -> Self {
        let mut offsets: Vec<i32> = rule.offsets().collect();
        offsets.sort_unstable();
        offsets.dedup();
        Self {
            first: None,
            transitions: Vec::new(),
            offsets,
            footer: Some(rule),
        }
    }

    #[cfg(not(unix))]
    pub fn load_system(_name: &str) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "system TZif database unavailable",
        ))
    }

    /// Reads TZif on the Unix time scale used by the daemon's clock.
    /// Leap-second tables describe a different time scale.
    pub fn from_tzif(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() <= MAX_FILE
            && let Some(zone) = Self::parse(bytes)
        {
            return Ok(zone);
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid or unsupported TZif zone",
        ))
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let (header, block) = Header::read(bytes)?;
        let (header, block, width) = if header.version == 0 {
            (header, block, 4)
        } else {
            let (wide, block) = Header::read(block.get(header.len(4)?..)?)?;
            if wide.version != header.version {
                return None;
            }
            (wide, block, 8)
        };
        if header.leaps != 0 {
            return None;
        }
        let (block, tail) = block.split_at_checked(header.len(width)?)?;
        let footer = if width == 8 {
            let rule = tail.strip_prefix(b"\n")?.strip_suffix(b"\n")?;
            if rule.is_empty() {
                None
            } else {
                Some(Footer::parse(rule, header.version)?)
            }
        } else {
            if !tail.is_empty() {
                return None;
            }
            None
        };
        let (times, block) = block.split_at(header.times * width);
        let (indices, block) = block.split_at(header.times);
        let (types, block) = block.split_at(header.types * 6);
        let (names, flags) = block.split_at(header.names);
        if names.last() != Some(&0) || flags.iter().any(|&value| value > 1) {
            return None;
        }
        let offsets = types
            .chunks_exact(6)
            .map(|record| {
                let offset = i32::from_be_bytes(record[..4].try_into().ok()?);
                if record[4] > 1 || !(-89_999..=93_599).contains(&offset) {
                    return None;
                }
                let name = names
                    .get(usize::from(record[5])..)?
                    .split(|&b| b == 0)
                    .next()?;
                Some((name != b"-00").then_some(offset))
            })
            .collect::<Option<Vec<_>>>()?;
        let transitions = times
            .chunks_exact(width)
            .zip(indices)
            .map(|(time, &index)| {
                let time = if width == 8 {
                    i64::from_be_bytes(time.try_into().ok()?)
                } else {
                    i64::from(i32::from_be_bytes(time.try_into().ok()?))
                };
                Some((time, *offsets.get(usize::from(index))?))
            })
            .collect::<Option<Vec<_>>>()?;
        if transitions.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return None;
        }
        if let (Some(rule), Some(&(last, offset))) = (&footer, transitions.last())
            && offset != Some(rule.offset(last))
        {
            return None;
        }
        let first = offsets[0];
        let mut offsets: Vec<_> = offsets.into_iter().flatten().collect();
        if let Some(rule) = &footer {
            offsets.extend(rule.offsets());
        }
        offsets.sort_unstable();
        offsets.dedup();
        Some(Self {
            first,
            transitions,
            offsets,
            footer,
        })
    }

    /// The local clock reading at a Unix epoch millisecond. If a transition
    /// leaves only a fragment of the current minute, cron cannot start there.
    pub fn clock(&self, utc_ms: i64) -> Option<LocalClock> {
        let offset = self.offset(utc_ms.div_euclid(SECOND_MS))?;
        let local_ms = utc_ms.checked_add(i64::from(offset) * SECOND_MS)?;
        let minute_ms = local_ms.checked_sub(local_ms.rem_euclid(MINUTE_MS))?;
        let candidate = |offset| minute_ms.checked_sub(i64::from(offset) * SECOND_MS);
        let start = candidate(offset)?;
        if self.offset(start.div_euclid(SECOND_MS)) != Some(offset) {
            return None;
        }
        // A larger offset maps the same local minute to an earlier UTC time.
        let repeated = self
            .offsets
            .iter()
            .rev()
            .take_while(|&&other| other > offset)
            .any(|&other| {
                candidate(other).is_some_and(|earlier| {
                    self.offset(earlier.div_euclid(SECOND_MS)) == Some(other)
                })
            });
        Some(LocalClock {
            utc_ms,
            local_ms,
            repeated,
        })
    }

    fn offset(&self, second: i64) -> Option<i32> {
        if let Some(&(last, _)) = self.transitions.last() {
            if second >= last {
                return self.footer.as_ref().map(|rule| rule.offset(second));
            }
        } else {
            return self
                .footer
                .as_ref()
                .map(|rule| rule.offset(second))
                .or(self.first);
        }
        let after = self
            .transitions
            .partition_point(|&(time, _)| time <= second);
        match after {
            0 => self.first,
            index => self.transitions[index - 1].1,
        }
    }
}

#[cfg(unix)]
fn valid_name(name: &str) -> bool {
    name.split('/').all(|part| {
        !matches!(part, "" | "." | "..")
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+'))
    })
}

struct Header {
    version: u8,
    ut: usize,
    standard: usize,
    leaps: usize,
    times: usize,
    types: usize,
    names: usize,
}

impl Header {
    fn read(bytes: &[u8]) -> Option<(Self, &[u8])> {
        let (header, rest) = bytes.split_at_checked(HEADER)?;
        if &header[..4] != b"TZif" || !matches!(header[4], 0 | b'2' | b'3' | b'4') {
            return None;
        }
        let count = |offset| {
            let bytes = header.get(offset..offset + 4)?.try_into().ok()?;
            let value = u32::from_be_bytes(bytes) as usize;
            (value <= MAX_FILE).then_some(value)
        };
        let header = Self {
            version: header[4],
            ut: count(20)?,
            standard: count(24)?,
            leaps: count(28)?,
            times: count(32)?,
            types: count(36)?,
            names: count(40)?,
        };
        ((1..=256).contains(&header.types)
            && header.names > 0
            && [header.ut, header.standard]
                .into_iter()
                .all(|count| count == 0 || count == header.types))
        .then_some((header, rest))
    }

    fn len(&self, width: usize) -> Option<usize> {
        let len = self.times * (width + 1)
            + self.types * 6
            + self.names
            + self.leaps * (width + 4)
            + self.standard
            + self.ut;
        (len <= MAX_FILE).then_some(len)
    }
}

#[cfg(test)]
mod tests;
