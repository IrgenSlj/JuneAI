//! Which colours the window wears: as the computer is, one family always, or
//! the families by the hour.

use crate::palette::Family;

/// Minutes in a day.
const DAY: u32 = 24 * 60;
/// When each family begins, by the hour. The last one runs into the morning.
const HOURS: [(u32, Family); 3] = [
    (6, Family::Ceramic),
    (18, Family::SmokedAmber),
    (22, Family::Observatory),
];

/// What the person chose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Colours {
    /// White or charcoal, as the computer is.
    #[default]
    Computer,
    Always(Family),
    Hours,
}

impl Colours {
    pub const EACH: [Colours; 7] = [
        Colours::Computer,
        Colours::Always(Family::White),
        Colours::Always(Family::Charcoal),
        Colours::Always(Family::Ceramic),
        Colours::Always(Family::SmokedAmber),
        Colours::Always(Family::Observatory),
        Colours::Hours,
    ];

    /// The name it is saved under.
    pub fn name(self) -> &'static str {
        match self {
            Colours::Computer => "computer",
            Colours::Always(Family::White) => "white",
            Colours::Always(Family::Charcoal) => "charcoal",
            Colours::Always(Family::Ceramic) => "ceramic",
            Colours::Always(Family::SmokedAmber) => "amber",
            Colours::Always(Family::Observatory) => "observatory",
            Colours::Hours => "hours",
        }
    }

    pub fn read(name: &str) -> Self {
        let named = Self::EACH.into_iter().find(|one| one.name() == name);
        named.unwrap_or_default()
    }

    /// The family to wear at `minute` of the day, on a computer that is
    /// `dark` or bright.
    pub fn family(self, dark: bool, minute: u32) -> Family {
        match self {
            Colours::Computer => Family::plain(dark),
            Colours::Always(family) => family,
            Colours::Hours => {
                let hour = minute % DAY / 60;
                let begun = HOURS.iter().rfind(|(from, _)| *from <= hour);
                begun.unwrap_or(&HOURS[HOURS.len() - 1]).1
            }
        }
    }

    /// The minutes from `minute` of the day until the clock changes the
    /// family. None when it never does.
    pub fn changes_in(self, minute: u32) -> Option<u32> {
        if self != Colours::Hours {
            return None;
        }
        let minute = minute % DAY;
        let left = |(from, _): &(u32, Family)| (from * 60 + DAY - minute - 1) % DAY + 1;
        HOURS.iter().map(left).min()
    }
}
