use june_harness::schedule::Cron;

use super::*;

fn tzif(version: u8, times: &[(i64, u8)], offsets: &[i32], footer: &str) -> Vec<u8> {
    fn header(bytes: &mut Vec<u8>, version: u8, times: usize, types: usize) {
        bytes.extend(b"TZif");
        bytes.push(version);
        bytes.extend([0; 15]);
        for count in [0, 0, 0, times, types, 8] {
            bytes.extend((count as u32).to_be_bytes());
        }
    }

    fn types(bytes: &mut Vec<u8>, offsets: &[i32]) {
        for &offset in offsets {
            bytes.extend(offset.to_be_bytes());
            bytes.extend([0, 0]);
        }
        bytes.extend(b"STD\0-00\0");
    }

    let mut bytes = Vec::new();
    if version != 0 {
        header(&mut bytes, version, 0, 1);
        types(&mut bytes, &[0]);
    }
    header(&mut bytes, version, times.len(), offsets.len());
    for &(time, _) in times {
        if version == 0 {
            bytes.extend((time as i32).to_be_bytes());
        } else {
            bytes.extend(time.to_be_bytes());
        }
    }
    bytes.extend(times.iter().map(|&(_, index)| index));
    types(&mut bytes, offsets);
    if version != 0 {
        bytes.push(b'\n');
        bytes.extend(footer.as_bytes());
        bytes.push(b'\n');
    }
    bytes
}

#[test]
fn explicit_transitions_feed_cron_and_skip_the_second_occurrence() {
    // At 02:00 UTC advance 30 minutes. At 04:00 UTC roll back 30 minutes.
    let bytes = tzif(b'2', &[(7_200, 1), (14_400, 0)], &[0, 1_800], "UTC0");
    let zone = TimeZone::from_tzif(&bytes).unwrap();
    let clock = |second: i64| zone.clock(second * SECOND_MS).unwrap();
    let spring = Cron::parse("15 2 * * *", 1_000, 0, None).unwrap();
    assert!(spring.due("test", clock(7_140)).is_none());
    assert!(spring.due("test", clock(7_200)).is_none());

    let autumn = Cron::parse("15 4 * * *", 1_000, 0, None).unwrap();
    let first = clock(13_500);
    let second = clock(15_300);
    assert_eq!(first.local_ms, second.local_ms);
    assert_eq!(autumn.due("test", first).unwrap().at_ms(), 13_500_000);
    assert!(second.repeated);
    assert!(autumn.due("test", second).is_none());
    assert!(!clock(16_200).repeated);
}

#[test]
fn a_transition_into_a_partial_minute_does_not_create_a_cron_slot() {
    let bytes = tzif(b'2', &[(120, 1), (300, 0)], &[0, 30], "UTC0");
    let zone = TimeZone::from_tzif(&bytes).unwrap();
    assert!(zone.clock(120_000).is_none());
    let clock = zone.clock(150_000).unwrap();
    assert_eq!(clock.local_ms, 180_000);
    assert!(!clock.repeated);
}

#[test]
fn wide_table_and_expiry_are_respected() {
    let second = 3_155_760_000; // After the 32-bit time range.
    let bytes = tzif(b'4', &[(second, 1), (second + 3_600, 0)], &[0, 900], "");
    let zone = TimeZone::from_tzif(&bytes).unwrap();
    assert_eq!(zone.offset(second - 1), Some(0));
    assert_eq!(zone.offset(second), Some(900));
    assert_eq!(zone.offset(second + 3_599), Some(900));
    assert!(zone.clock((second + 3_600) * SECOND_MS).is_none());

    let unknown = tzif(0, &[], &[0], "");
    let mut unknown = unknown;
    unknown[HEADER + 5] = 4;
    assert!(TimeZone::from_tzif(&unknown).unwrap().clock(0).is_none());
}

#[test]
fn footer_handles_northern_and_southern_seasons_beyond_the_table() {
    let cases = [
        ("CET-1CEST,M3.5.0,M10.5.0/3", 7_200, 3_600),
        ("<+1030>-10:30<+11>-11,M10.1.0,M4.1.0", 37_800, 39_600),
        ("XXX3EDT4,0/0,J365/23", -14_400, -14_400),
        ("UTC0", 0, 0),
    ];
    for (rule, june, december) in cases {
        let bytes = tzif(b'3', &[], &[0], rule);
        let zone = TimeZone::from_tzif(&bytes).unwrap();
        assert_eq!(zone.offset(2_537_697_600), Some(june), "{rule}");
        assert_eq!(zone.offset(2_553_508_800), Some(december), "{rule}");
    }
}

#[test]
fn footer_respects_leap_day_rules_and_extended_transition_times() {
    let julian = Footer::parse(b"STD0DST,J60/0,J300/0", b'2').unwrap();
    let ordinal = Footer::parse(b"STD0DST,59/0,299/0", b'2').unwrap();
    let feb29 = 951_782_400; // 2000-02-29 00:00 UTC
    assert_eq!(julian.offset(feb29), 0);
    assert_eq!(ordinal.offset(feb29), 3_600);
    assert_eq!(julian.offset(feb29 + 86_400), 3_600);

    let rule = b"STD0DST,M3.1.0/-2,M10.1.0/26";
    assert!(Footer::parse(rule, b'2').is_none());
    let extended = Footer::parse(rule, b'3').unwrap();
    let starts = 1_709_416_800; // 2024-03-02 22:00 UTC
    assert_eq!(extended.offset(starts - 1), 0);
    assert_eq!(extended.offset(starts), 3_600);
}

#[test]
fn malformed_tables_fail_closed() {
    let bytes = tzif(b'3', &[(3_600, 0)], &[0], "UTC0");
    for length in 0..bytes.len() {
        assert!(
            TimeZone::from_tzif(&bytes[..length]).is_err(),
            "cut at {length}"
        );
    }
    for bad in [
        tzif(b'3', &[(3_600, 2)], &[0], "UTC0"),
        tzif(b'3', &[(3_600, 0), (3_600, 0)], &[0], "UTC0"),
        tzif(b'3', &[(3_600, 0)], &[0], "UTC1"),
        tzif(b'3', &[], &[0], "STD0DST"),
        tzif(b'3', &[], &[0], "STD0DST,M3.0.0,M10.1.0"),
        tzif(b'3', &[], &[], "UTC0"),
        vec![0; MAX_FILE + 1],
    ] {
        assert_eq!(
            TimeZone::from_tzif(&bad).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}

#[cfg(unix)]
#[test]
fn reads_installed_zoneinfo_when_the_database_is_available() {
    let cases = [
        ("Europe/Amsterdam", 1_774_745_940, 3_600, false),
        ("Europe/Amsterdam", 1_774_746_000, 7_200, false),
        ("Europe/Amsterdam", 1_792_888_200, 7_200, false),
        ("Europe/Amsterdam", 1_792_891_800, 3_600, true),
        ("Europe/Amsterdam", 2_537_697_600, 7_200, false),
        ("Australia/Lord_Howe", 1_775_313_900, 39_600, false),
        ("Australia/Lord_Howe", 1_775_315_700, 37_800, true),
    ];
    for (name, time, offset, repeated) in cases {
        let zone = match TimeZone::load_system(name) {
            Ok(zone) => zone,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => panic!("{name}: {error}"),
        };
        let clock = zone.clock(time * SECOND_MS).unwrap();
        assert_eq!(clock.local_ms - clock.utc_ms, offset * SECOND_MS, "{name}");
        assert_eq!(clock.repeated, repeated, "{name}");
    }
    for name in [
        "",
        "/Etc/UTC",
        "../zoneinfo/Etc/UTC",
        "Etc/../UTC",
        "Etc//UTC",
    ] {
        assert_eq!(
            TimeZone::load_system(name).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
