//! Checking values and writing the problem messages.

use serde_json::{Map, Number, Value};

use super::*;

const MAX_SHOWN: usize = 40;
const MAX_LISTED: usize = 10;
pub(super) const MAX_SEARCHES: usize = 8;

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => cmp_numbers(x, y) == Ordering::Equal,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, p)| y.get(k).is_some_and(|q| json_eq(p, q)))
        }
        _ => a == b,
    }
}

/// An enum or const member for a message; a string keeps its closing quote.
fn shown(value: &Value) -> String {
    match value {
        Value::String(s) => format!("\"{}\"", clean(s, MAX_SHOWN)),
        other => cut(&other.to_string(), MAX_SHOWN),
    }
}

fn quote(text: &str) -> String {
    Value::String(text.to_owned()).to_string()
}

fn describe(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => format!("boolean {b}"),
        Value::Number(n) => format!("number {n}"),
        Value::String(s) => format!("string \"{}\"", clean(s, MAX_SHOWN)),
        Value::Array(_) => "array".to_owned(),
        Value::Object(_) => "object".to_owned(),
    }
}

fn problem(out: &mut Vec<Problem>, path: &str, message: String) {
    out.push(Problem {
        path: path.to_owned(),
        message,
    });
}

pub(super) fn check_node(
    node: &Node,
    value: &Value,
    path: &str,
    out: &mut Vec<Problem>,
    budget: &mut usize,
) {
    match node {
        Node::Always => {}
        Node::Never => problem(out, path, "not allowed here".to_owned()),
        Node::Rules(rules) => check_rules(rules, value, path, out, budget),
    }
}

fn check_rules(r: &Rules, value: &Value, path: &str, out: &mut Vec<Problem>, budget: &mut usize) {
    if !r.types.is_empty() && !r.types.iter().any(|ty| ty.accepts(value)) {
        let wanted: Vec<&str> = r.types.iter().map(|ty| ty.name()).collect();
        let message = format!("expected {}, got {}", wanted.join(" or "), describe(value));
        problem(out, path, message);
    }
    match value {
        Value::Object(map) => check_object(r, map, path, out, budget),
        Value::Array(items) => check_array(r, items, path, out, budget),
        Value::String(s) => check_string(r, s, path, out),
        Value::Number(n) => check_number(r, n, path, out),
        _ => {}
    }
    if let Some(values) = &r.enumeration {
        if !values.iter().any(|v| json_eq(v, value)) {
            let mut shown: Vec<String> = values.iter().take(MAX_LISTED).map(shown).collect();
            if values.len() > MAX_LISTED {
                shown.push("...".to_owned());
            }
            let message = format!(
                "expected one of {}, got {}",
                shown.join(", "),
                describe(value)
            );
            problem(out, path, message);
        }
    }
    if let Some(expected) = &r.constant {
        if !json_eq(expected, value) {
            let message = format!("expected {}, got {}", shown(expected), describe(value));
            problem(out, path, message);
        }
    }
    for branch in &r.all_of {
        check_node(branch, value, path, out, budget);
    }
    if let Some(inner) = &r.not {
        let mut scratch = Vec::new();
        check_node(inner, value, path, &mut scratch, budget);
        if scratch.is_empty() {
            problem(out, path, "matches a forbidden shape".to_owned());
        }
    }
    check_union(&r.any_of, false, value, path, out, budget);
    check_union(&r.one_of, true, value, path, out, budget);
}

fn check_object(
    r: &Rules,
    map: &Map<String, Value>,
    path: &str,
    out: &mut Vec<Problem>,
    budget: &mut usize,
) {
    for (name, node) in &r.properties {
        if let Some(v) = map.get(name) {
            check_node(node, v, &child(path, name), out, budget);
        }
    }
    for name in &r.required {
        if !map.contains_key(name) {
            problem(
                out,
                &child(path, name),
                "missing required property".to_owned(),
            );
        }
    }
    let Some(additional) = &r.additional else {
        return;
    };
    let mut hints: Option<Hints> = None;
    for (key, v) in map {
        if r.properties.iter().any(|(name, _)| name == key) {
            continue;
        }
        let at = child(path, key);
        match &**additional {
            Node::Never => {
                let hints = hints.get_or_insert_with(|| Hints::new(&r.properties));
                problem(out, &at, hints.message(key, budget));
            }
            other => check_node(other, v, &at, out, budget),
        }
    }
}

fn check_array(r: &Rules, items: &[Value], path: &str, out: &mut Vec<Problem>, budget: &mut usize) {
    let len = items.len() as u64;
    if let Some(min) = r.min_items {
        if len < min {
            problem(
                out,
                path,
                format!("expected at least {min} items, got {len}"),
            );
        }
    }
    if let Some(max) = r.max_items {
        if len > max {
            problem(
                out,
                path,
                format!("expected at most {max} items, got {len}"),
            );
        }
    }
    if let Some(node) = &r.items {
        for (index, item) in items.iter().enumerate() {
            check_node(node, item, &format!("{path}/{index}"), out, budget);
        }
    }
}

fn check_string(r: &Rules, text: &str, path: &str, out: &mut Vec<Problem>) {
    if r.min_length.is_none() && r.max_length.is_none() {
        return;
    }
    let len = text.chars().count() as u64;
    if let Some(min) = r.min_length {
        if len < min {
            problem(
                out,
                path,
                format!("expected at least {min} characters, got {len}"),
            );
        }
    }
    if let Some(max) = r.max_length {
        if len > max {
            problem(
                out,
                path,
                format!("expected at most {max} characters, got {len}"),
            );
        }
    }
}

fn check_number(r: &Rules, n: &Number, path: &str, out: &mut Vec<Problem>) {
    if let Some(min) = &r.minimum {
        if cmp_numbers(n, min) == Ordering::Less {
            problem(out, path, format!("expected at least {min}, got {n}"));
        }
    }
    if let Some(min) = &r.exclusive_minimum {
        if cmp_numbers(n, min) != Ordering::Greater {
            problem(out, path, format!("expected more than {min}, got {n}"));
        }
    }
    if let Some(max) = &r.maximum {
        if cmp_numbers(n, max) == Ordering::Greater {
            problem(out, path, format!("expected at most {max}, got {n}"));
        }
    }
    if let Some(max) = &r.exclusive_maximum {
        if cmp_numbers(n, max) != Ordering::Less {
            problem(out, path, format!("expected less than {max}, got {n}"));
        }
    }
}

fn check_union(
    branches: &[Node],
    exactly_one: bool,
    value: &Value,
    path: &str,
    out: &mut Vec<Problem>,
    budget: &mut usize,
) {
    if branches.is_empty() {
        return;
    }
    let results: Vec<Vec<Problem>> = branches
        .iter()
        .map(|branch| {
            let mut found = Vec::new();
            check_node(branch, value, path, &mut found, budget);
            found
        })
        .collect();
    let passing = results.iter().filter(|found| found.is_empty()).count();
    if passing == 1 || (passing > 1 && !exactly_one) {
        return;
    }
    if passing > 1 {
        problem(out, path, "matches more than one allowed shape".to_owned());
        return;
    }
    let closest = branches
        .iter()
        .position(|branch| discriminates(branch, value))
        .or_else(|| {
            results
                .iter()
                .enumerate()
                .min_by_key(|(_, found)| found.len())
                .map(|(index, _)| index)
        });
    let total = branches.len();
    if let Some(found) = closest.and_then(|index| results.into_iter().nth(index)) {
        out.extend(found);
    }
    problem(
        out,
        path,
        format!("matches none of the {total} allowed shapes; errors are for the closest"),
    );
}

fn discriminates(branch: &Node, value: &Value) -> bool {
    let (Node::Rules(rules), Value::Object(map)) = (branch, value) else {
        return false;
    };
    rules.properties.iter().any(|(name, node)| {
        let Node::Rules(inner) = node else {
            return false;
        };
        match (&inner.constant, map.get(name)) {
            (Some(expected), Some(actual)) => json_eq(expected, actual),
            _ => false,
        }
    })
}

/// What an object needs to word unknown-property problems, built once.
struct Hints<'a> {
    names: Vec<&'a str>,
    lowered: Vec<Vec<char>>,
    allowed: String,
}

impl<'a> Hints<'a> {
    fn new(allowed: &'a [(String, Node)]) -> Self {
        let names: Vec<&str> = allowed.iter().map(|(name, _)| name.as_str()).collect();
        let lowered = names
            .iter()
            .map(|name| name.to_lowercase().chars().collect())
            .collect();
        let mut listed: Vec<String> = names.iter().take(MAX_LISTED).map(|n| quote(n)).collect();
        if names.len() > MAX_LISTED {
            listed.push("...".to_owned());
        }
        Hints {
            names,
            lowered,
            allowed: format!("unknown property; allowed: {}", listed.join(", ")),
        }
    }

    fn message(&self, key: &str, budget: &mut usize) -> String {
        if self.names.is_empty() {
            return "unknown property; this object takes no properties".to_owned();
        }
        if *budget > 0 {
            *budget -= 1;
            if let Some(name) = self.nearest(key) {
                return format!("unknown property; did you mean {}?", quote(name));
            }
        }
        self.allowed.clone()
    }

    fn nearest(&self, key: &str) -> Option<&'a str> {
        let wanted: Vec<char> = key.to_lowercase().chars().collect();
        let mut best: Option<(usize, &str)> = None;
        let mut ties = 0;
        for (name, other) in self.names.iter().zip(&self.lowered) {
            let Some(distance) = levenshtein(&wanted, other) else {
                continue;
            };
            match best {
                Some((d, _)) if distance > d => {}
                Some((d, _)) if distance == d => ties += 1,
                _ => {
                    best = Some((distance, name));
                    ties = 1;
                }
            }
        }
        best.filter(|(distance, _)| ties == 1 && *distance <= 2)
            .map(|(_, name)| name)
    }
}

fn levenshtein(a: &[char], b: &[char]) -> Option<usize> {
    if a.len().abs_diff(b.len()) > 2 || a.len() > 256 || b.len() > 256 {
        return None;
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let substitution = previous[j] + usize::from(ca != cb);
            let deletion = previous[j + 1] + 1;
            let insertion = current[j] + 1;
            current.push(substitution.min(deletion).min(insertion));
        }
        previous = current;
    }
    previous.last().copied()
}
