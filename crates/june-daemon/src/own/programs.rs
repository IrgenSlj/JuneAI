//! The look into a program that the person added, before the model reads their
//! question: only with a tool that changes nothing and needs no arguments.

use std::collections::BTreeSet;

use june_agent::{Call, ToolDef};
use serde_json::json;

use super::claims::is_in;
use super::notes::{ASKING, is_same, plain, telling};
use super::{about, answers, skills, tools};

/// The call among those `offered` that may answer `message`, if it is a
/// question: the tool whose name and description share the most telling words
/// with it. None between two that share as many.
pub(super) fn first_look(message: &str, offered: &[ToolDef]) -> Option<Call> {
    let start = plain(message.split_whitespace().next()?);
    if !message.contains(['?', '？', '؟']) && !is_in(&start, ASKING) {
        return None;
    }
    let asked = telling(message);
    let shipped = tools().into_iter().map(|(def, _)| def);
    let shipped = shipped.chain([about::def(), answers::def(), skills::def()]);
    let shipped: BTreeSet<String> = shipped.map(|def| def.spec().name.clone()).collect();
    let (mut best, mut most, mut even) = (None, 0, false);
    for def in offered {
        let spec = def.spec();
        let needs = spec.parameters["required"].as_array();
        if shipped.contains(&spec.name) || !def.read_only() || needs.is_some_and(|n| !n.is_empty())
        {
            continue;
        }
        let told = plain(&format!(
            "{} {}",
            spec.name.replace('_', " "),
            spec.description
        ));
        let fits = |word: &&String| told.split(' ').any(|told| is_same(word, told));
        let shared = asked.iter().filter(fits).count();
        even = shared == most || (even && shared < most);
        if shared > most {
            (best, most) = (Some(&spec.name), shared);
        }
    }
    let name = best.filter(|_| !even)?;
    Some(Call {
        id: String::new(),
        name: name.clone(),
        arguments: json!({}),
    })
}

#[cfg(test)]
mod tests {
    use june_agent::ToolEffect;
    use june_llm::ToolSpec;
    use serde_json::Value;

    use super::*;

    fn def(name: &str, about: &str, effect: ToolEffect, required: Value) -> ToolDef {
        let spec = ToolSpec {
            name: name.into(),
            description: about.into(),
            parameters: json!({ "type": "object", "properties": { "of": { "type": "string" } },
                "required": required, "additionalProperties": false }),
        };
        ToolDef::new(spec, vec![effect]).unwrap()
    }

    #[test]
    fn only_a_tool_that_reads_and_fits_the_question_is_called() {
        let (read, write) = (ToolEffect::Read, ToolEffect::Write);
        let about = "Lists the plants, and when each was watered.";
        let mut offered = vec![
            def("plants_list", about, read, json!([])),
            def(
                "plants_water",
                "Notes a plant as watered.",
                write,
                json!([]),
            ),
            def(
                "plants_one",
                "Tells of plants watered.",
                read,
                json!(["of"]),
            ),
            def("weather_now", "Tells the weather outside.", read, json!([])),
        ];
        let look = |message: &str, offered: &[ToolDef]| {
            first_look(message, offered).map(|call| (call.name, call.arguments))
        };
        for message in ["which plans i watered today?", "What plants do I have"] {
            let call = Some(("plants_list".to_owned(), json!({})));
            assert_eq!(look(message, &offered), call, "{message}");
        }
        for message in [
            "",
            "I watered the fern today, please note that.",
            "What is the capital of Portugal, and why?",
            "How much did I run today?",
        ] {
            assert_eq!(look(message, &offered), None, "{message}");
        }
        offered.push(def("trees_list", about, read, json!([])));
        assert_eq!(look("Which plants are watered?", &offered), None, "two fit");
        let own: Vec<ToolDef> = tools().into_iter().map(|(def, _)| def).collect();
        assert_eq!(look("Which reminders and habits do I have?", &own), None);
    }
}
