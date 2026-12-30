//! What a tool's declared effects say of it: whether its calls may run
//! together, and whether one may reach outside June.

use june_agent::ToolEffect::{Read, Send, Write};

use crate::support::def;

#[test]
fn one_effect_outside_is_enough_and_a_reader_does_nothing_but_read() {
    // Effects, whether it only reads, whether it acts outside.
    let cases = [
        (vec![Read], true, false),
        (vec![Write], false, false),
        (vec![Read, Write], false, false),
        (vec![Read, Send], false, true),
        (vec![Send], false, true),
        // A tool that does not say what it does is trusted with nothing.
        (vec![], false, true),
    ];
    for (effects, reads, outside) in cases {
        let tool = def("t", effects.clone());
        assert_eq!(tool.read_only(), reads, "{effects:?}");
        assert_eq!(tool.acts_outside(), outside, "{effects:?}");
    }
}
