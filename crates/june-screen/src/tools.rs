//! The programs a person adds to June, in words: what one can do, reads and
//! may change, before it is added and after.

use serde_json::{Value, json};

/// A program that is added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: String,
    pub words: String,
}

impl Program {
    /// Every program in `list`, as the daemon tells it.
    pub fn read(list: &Value) -> Vec<Self> {
        let programs = list["programs"].as_array().into_iter().flatten();
        programs
            .map(|told| Self {
                name: text(&told["name"]),
                words: format!("{}\n{}", tools(told).join(", "), walls(told)),
            })
            .collect()
    }
}

/// What June saw in a program that waits for the person's word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Review {
    pub name: String,
    /// All of it, as the person reads it.
    pub words: String,
    /// What adds exactly this.
    pub adds: Value,
}

impl Review {
    /// The review of what the person `asked` June to look at.
    pub fn read(asked: &Value, told: &Value) -> Self {
        let most = told["most"].as_u64().unwrap_or(0) as usize;
        let all = told["tools"].as_array().map_or(&[][..], Vec::as_slice);
        let first = &all[..all.len().min(most)];
        let mut words: Vec<String> = first.iter().map(tool).collect();
        if all.len() > most {
            let rest: Vec<_> = all[most..].iter().map(|tool| text(&tool["name"])).collect();
            words.push(format!(
                "June takes the first {most} tools of a program. It leaves out {}.",
                rest.join(", ")
            ));
        }
        let unfit = told["unfit"].as_array().into_iter().flatten();
        words.extend(unfit.map(|tool| {
            let (name, why) = (text(&tool["name"]), text(&tool["why"]));
            format!("June leaves out {name}: it {why}.")
        }));
        let starts = told["starts"].as_array().into_iter().flatten();
        let starts: Vec<_> = starts.filter_map(Value::as_str).collect();
        words.push(format!("It starts {}", starts.join(" ")));
        words.push(walls(told));
        let names: Vec<_> = first.iter().map(|tool| &tool["name"]).collect();
        let mut adds = asked.clone();
        adds["seal"] = told["seal"].clone();
        adds["tools"] = json!(names);
        Self {
            name: text(&told["name"]),
            words: words.join("\n\n"),
            adds,
        }
    }
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}

/// The names, each that waits for the person with that said.
fn tools(told: &Value) -> Vec<String> {
    let tools = told["tools"].as_array().into_iter().flatten();
    let named = |tool: &Value| match asks(tool) {
        true => format!("{} (asks you first)", text(&tool["name"])),
        false => text(&tool["name"]),
    };
    tools.map(named).collect()
}

fn asks(tool: &Value) -> bool {
    tool["asks"] != false
}

/// One tool: when it runs, its own words, and what it takes.
fn tool(told: &Value) -> String {
    let when = match asks(told) {
        true => "asks you each time",
        false => "only looks something up, so June uses it by itself",
    };
    let mut lines = vec![format!("{}: {when}", text(&told["name"]))];
    lines.extend(Some(text(&told["words"])).filter(|words| !words.is_empty()));
    for input in told["inputs"].as_array().into_iter().flatten() {
        let mut line = format!("· {}", text(&input["name"]));
        if input["needed"] != true {
            line.push_str(" (can be left out)");
        }
        if let Some(words) = input["words"].as_str().filter(|words| !words.is_empty()) {
            line.push_str(&format!(": {words}"));
        }
        if let Some(choices) = input["choices"].as_array() {
            let each: Vec<_> = choices
                .iter()
                .map(|one| one.as_str().map_or_else(|| one.to_string(), str::to_owned))
                .collect();
            line.push_str(&format!(". One of {}", each.join(", ")));
        }
        lines.push(line);
    }
    lines.join("\n")
}

/// What the program can reach.
fn walls(told: &Value) -> String {
    let folder = told["folder"].as_str();
    let reads = told["reads"].as_array().into_iter().flatten();
    let reads: Vec<_> = reads.filter_map(Value::as_str).chain(folder).collect();
    let reads = match reads.is_empty() {
        true => "It reads no folder of yours".to_owned(),
        false => format!("It reads {}", reads.join(", ")),
    };
    let changes = match folder {
        Some(folder) => format!("changes only {folder}, and only when you approve it"),
        None => "changes nothing".to_owned(),
    };
    format!("{reads}, and {changes}. It has no network and starts no other program.")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(most: usize) -> Value {
        json!({
            "name": "plants", "starts": ["/bin/perl", "/p/x"], "reads": ["/p"], "folder": "/p/data", "seal": "s", "most": most,
            "tools": [
                {"name": "list", "words": "Lists the plants.", "asks": false, "inputs": []},
                {"name": "water", "words": "", "asks": true, "inputs": [
                    {"name": "plant", "words": "Which", "needed": true, "choices": null},
                    {"name": "how", "words": null, "needed": false, "choices": ["much", 2]},
                ]},
            ],
            "unfit": [{"name": "odd", "why": "takes something that June cannot check"}],
        })
    }

    #[test]
    fn a_review_holds_all_that_the_model_would_read_and_what_it_can_reach() {
        let asked = json!({"line": "perl x", "folder": "/p/data"});
        let review = Review::read(&asked, &told(8));
        assert_eq!(
            review.words,
            "list: only looks something up, so June uses it by itself\nLists the plants.\n\n\
             water: asks you each time\n· plant: Which\n· how (can be left out). One of much, 2\n\n\
             June leaves out odd: it takes something that June cannot check.\n\n\
             It starts /bin/perl /p/x\n\n\
             It reads /p, /p/data, and changes only /p/data, and only when you approve it. \
             It has no network and starts no other program."
        );
        let adds = json!({"line": "perl x", "folder": "/p/data", "seal": "s",
            "tools": ["list", "water"]});
        assert_eq!(review.adds, adds);
    }

    #[test]
    fn of_too_many_tools_june_takes_the_first_and_names_the_rest() {
        let review = Review::read(&json!({"line": "x"}), &told(1));
        assert!(
            review.words.contains("It leaves out water."),
            "{}",
            review.words
        );
        assert_eq!(review.adds["tools"], json!(["list"]));
    }

    #[test]
    fn an_added_program_is_told_in_two_lines() {
        let list = json!({"programs": [{"name": "clock", "reads": [], "folder": null,
            "tools": [{"name": "now", "asks": false}, {"name": "set", "asks": true}]}]});
        let programs = Program::read(&list);
        assert_eq!(programs[0].name, "clock");
        assert_eq!(
            programs[0].words,
            "now, set (asks you first)\nIt reads no folder of yours, and changes nothing. \
             It has no network and starts no other program."
        );
        assert!(Program::read(&json!({})).is_empty());
    }
}
