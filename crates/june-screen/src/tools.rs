//! The programs a person adds to June, in words: what one can do, reads and
//! may change, before it is added and after.

use serde_json::{Value, json};

/// A program that is added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub name: String,
    pub words: String,
    /// The person let it ask an address, which they can take back.
    pub asks_out: bool,
}

impl Program {
    /// Every program in `list`, as the daemon tells it.
    pub fn read(list: &Value) -> Vec<Self> {
        let programs = list["programs"].as_array().into_iter().flatten();
        programs
            .map(|told| Self {
                name: text(&told["name"]),
                words: format!("{}\n{}", tools(told).join(", "), walls(told)),
                asks_out: !list_of(&told["allowed"]).is_empty(),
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
    let mut reads = list_of(&told["reads"]);
    reads.extend(folder);
    let reads = match reads.is_empty() {
        true => "It reads no folder of yours".to_owned(),
        false => format!("It reads {}", reads.join(", ")),
    };
    let changes = match folder {
        Some(folder) => format!("changes only {folder}, and only when you approve it"),
        None => "changes nothing".to_owned(),
    };
    let (asks, allowed) = (list_of(&told["addresses"]), list_of(&told["allowed"]));
    if asks.is_empty() {
        return format!("{reads}, and {changes}. It has no network and starts no other program.");
    }
    let yes = match allowed.is_empty() {
        true => "June asks you before the first time at each.".to_owned(),
        false => format!("You said yes to {}.", allowed.join(" and ")),
    };
    format!(
        "{reads}, and {changes}. It starts no other program. June asks {} on the internet for it, \
         and nowhere else: what it reads may go there. {yes}",
        asks.join(" and ")
    )
}

/// The words in `list`.
fn list_of(list: &Value) -> Vec<&str> {
    let all = list.as_array().into_iter().flatten();
    all.filter_map(Value::as_str).collect()
}
