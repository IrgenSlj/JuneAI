use super::{ActiveHours, DAY_MS, LocalClock};

/// How often June may speak first, by the person's clock. Work is not held,
/// only the telling: what June has to say gathers until it may speak again,
/// and one telling covers all of it.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    /// Tellings a day.
    pub daily: u32,
    /// Hours in which June says nothing first.
    pub quiet: Option<ActiveHours>,
}

/// The tellings used on one local day, counted from the epoch's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spent {
    pub day: i64,
    pub count: u32,
}

impl Attention {
    /// The count once June has spoken at `clock`; none while quiet hours or
    /// a used-up day hold it. A local date one day back is still the day
    /// counted, so a flight west gives no second allowance; a date further
    /// back means the count was made by a wrong clock.
    pub fn spend(&self, spent: Option<Spent>, clock: LocalClock) -> Option<Spent> {
        let minute = clock.local_ms.rem_euclid(DAY_MS) / 60_000;
        let minute = u16::try_from(minute).expect("a day has 1,440 minutes");
        if self.quiet.is_some_and(|quiet| quiet.contains(minute)) {
            return None;
        }
        let today = clock.local_ms.div_euclid(DAY_MS);
        let mut spent = spent
            .filter(|spent| (0..=1).contains(&spent.day.saturating_sub(today)))
            .unwrap_or(Spent {
                day: today,
                count: 0,
            });
        spent.count = spent.count.checked_add(1)?;
        (spent.count <= self.daily).then_some(spent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR_MS: i64 = 3_600_000;

    fn at(day: i64, hour: i64) -> LocalClock {
        LocalClock {
            utc_ms: 0,
            local_ms: day * DAY_MS + hour * HOUR_MS,
            repeated: false,
        }
    }

    #[test]
    fn a_days_allowance_runs_out_and_returns_at_local_midnight() {
        let two = Attention {
            daily: 2,
            quiet: None,
        };
        let first = two.spend(None, at(10, 8)).unwrap();
        assert_eq!(first, Spent { day: 10, count: 1 });
        let second = two.spend(Some(first), at(10, 9)).unwrap();
        assert_eq!(second, Spent { day: 10, count: 2 });
        assert_eq!(two.spend(Some(second), at(10, 23)), None);
        let next = Some(Spent { day: 11, count: 1 });
        assert_eq!(two.spend(Some(second), at(11, 0)), next);
        let none = Attention {
            daily: 0,
            quiet: None,
        };
        assert_eq!(none.spend(None, at(10, 8)), None);
    }

    #[test]
    fn a_flight_west_gives_no_second_allowance_and_a_wrong_clock_does_not_silence() {
        let one = Attention {
            daily: 1,
            quiet: None,
        };
        let spent = one.spend(None, at(10, 1));
        assert_eq!(one.spend(spent, at(9, 20)), None);
        assert_eq!(one.spend(spent, at(10, 20)), None);
        let wrong = Some(Spent { day: 900, count: 1 });
        assert_eq!(one.spend(wrong, at(10, 8)), spent);
    }

    #[test]
    fn quiet_hours_hold_across_midnight() {
        let night = Attention {
            daily: 9,
            quiet: ActiveHours::new(22 * 60, 7 * 60),
        };
        for hour in [22, 23, 0, 6] {
            assert_eq!(night.spend(None, at(10, hour)), None);
        }
        for hour in [7, 21] {
            assert!(night.spend(None, at(10, hour)).is_some());
        }
    }
}
