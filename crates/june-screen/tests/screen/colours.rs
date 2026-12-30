//! Which colours the window wears at what time.

use june_screen::colours::Colours;
use june_screen::palette::Family;

#[test]
fn the_families_change_by_the_hour_and_the_rest_do_not() {
    let hours = |hour: u32, minute: u32| Colours::Hours.family(true, hour * 60 + minute);
    for (hour, minute, family) in [
        (0, 0, Family::Observatory),
        (5, 59, Family::Observatory),
        (6, 0, Family::Ceramic),
        (17, 59, Family::Ceramic),
        (18, 0, Family::SmokedAmber),
        (21, 59, Family::SmokedAmber),
        (22, 0, Family::Observatory),
        (23, 59, Family::Observatory),
    ] {
        assert_eq!(hours(hour, minute), family, "{hour}:{minute}");
    }
    // The wait ends in the minute in which the family changes, never before.
    for minute in 0..24 * 60 {
        let wait = Colours::Hours.changes_in(minute).unwrap();
        let family = |after| Colours::Hours.family(false, minute + after);
        assert!(wait > 0 && family(wait) != family(0), "{minute}");
        assert_eq!(family(wait - 1), family(0), "{minute}");
    }
    for dark in [false, true] {
        assert_eq!(Colours::Computer.family(dark, 700), Family::plain(dark));
        let always = Colours::Always(Family::Charcoal);
        assert_eq!(always.family(dark, 700), Family::Charcoal);
        assert_eq!(always.changes_in(700), None);
    }
}

#[test]
fn a_name_reads_back_and_an_unknown_one_is_as_the_computer_is() {
    for colours in Colours::EACH {
        assert_eq!(Colours::read(colours.name()), colours);
    }
    assert_eq!(Colours::read("tartan"), Colours::Computer);
}
