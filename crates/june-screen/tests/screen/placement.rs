use june_screen::Placement::{self, Corner, Rail};
use june_screen::motion::Spring3;
use june_screen::placement::{DWELL, KEY_HOLD, Placer, SETTLE};

#[test]
fn the_eye_moves_at_once_then_stays_three_seconds() {
    let mut p = Placer::new(Rail);
    assert_eq!(p.place(Corner, 10.0), Corner);
    assert_eq!(p.place(Rail, 10.0 + DWELL - 0.01), Corner);
    assert_eq!(p.place(Rail, 10.0 + DWELL), Rail);
}

#[test]
fn a_key_holds_the_eye_until_a_pause_after_it() {
    let mut p = Placer::new(Rail);
    p.key(5.0);
    assert_eq!(p.place(Corner, 5.0 + KEY_HOLD - 0.01), Rail);
    assert_eq!(p.place(Corner, 5.0 + KEY_HOLD), Corner);
}

#[test]
fn the_box_eases_on_the_placement_spring_and_reduce_motion_cuts() {
    let mut glide = Spring3::new([0.0, 0.0, 54.0], SETTLE, false);
    glide.set_target([100.0, 50.0, 144.0]);
    glide.step(SETTLE);
    let [x, _, side] = glide.value();
    assert!(
        (x - 98.0).abs() < 0.5 && (side - 142.2).abs() < 0.5,
        "{x} {side}"
    );
    let mut cut = Spring3::new([0.0, 0.0, 54.0], SETTLE, true);
    cut.set_target([100.0, 50.0, 144.0]);
    assert_eq!(cut.value(), [100.0, 50.0, 144.0]);
}

#[test]
fn no_state_puts_the_eye_over_the_words() {
    let wants = [Placement::Rail, Placement::Corner, Placement::Centre];
    let beside = wants.map(|want| want.beside_words(true));
    assert_eq!(
        beside,
        [Placement::Rail, Placement::Corner, Placement::Rail]
    );
    let narrow = wants.map(|want| want.beside_words(false));
    assert_eq!(narrow, [Placement::Rail; 3]);
}
