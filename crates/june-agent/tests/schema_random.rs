use june_agent::schema::Schema;
use serde_json::{json, Map, Value};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

const KEYS: [&str; 5] = ["a/b", "m~n", "k2", "k3", "name"];

fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// A schema inside the subset and a value that satisfies it.
fn generate(rng: &mut SplitMix64, depth: usize) -> (Value, Value) {
    let pick = if depth == 0 {
        rng.below(6)
    } else {
        rng.below(9)
    };
    match pick {
        0 => {
            let min = rng.below(3);
            let max = min + rng.below(3);
            let len = (min + rng.below(max - min + 1)) as usize;
            let text: String = (0..len)
                .map(|_| ["a", "é", "\u{1F600}", "z"][rng.below(4) as usize])
                .collect();
            (
                json!({"type": "string", "minLength": min, "maxLength": max}),
                json!(text),
            )
        }
        1 => {
            let lo = rng.below(50) as i64 - 25;
            let hi = lo + rng.below(50) as i64;
            let v = lo + rng.below((hi - lo + 1) as u64) as i64;
            (
                json!({"type": "integer", "minimum": lo, "maximum": hi}),
                json!(v),
            )
        }
        2 => (
            json!({"type": "number", "exclusiveMinimum": -1.5}),
            json!(0.25),
        ),
        3 => (json!({"type": "boolean"}), json!(rng.chance(50))),
        4 => (json!({"type": ["string", "null"]}), json!(null)),
        5 => {
            let values = vec![json!("x"), json!("y"), json!(3), json!(true)];
            let chosen = values[rng.below(4) as usize].clone();
            (json!({"enum": values}), chosen)
        }
        6 => {
            let (schema, first) = generate(rng, depth - 1);
            let count = rng.below(4) as usize;
            let items: Vec<Value> = (0..count)
                .map(|n| {
                    if n == 0 {
                        first.clone()
                    } else {
                        generate_exact(&schema)
                    }
                })
                .collect();
            let min = rng.below(count as u64 + 1);
            (
                json!({"type": "array", "items": schema, "minItems": min, "maxItems": count}),
                Value::Array(items),
            )
        }
        7 => {
            let mut properties = Map::new();
            let mut required = Vec::new();
            let mut instance = Map::new();
            for key in KEYS {
                if rng.chance(50) {
                    let (schema, value) = generate(rng, depth - 1);
                    properties.insert(key.to_owned(), schema);
                    let needed = rng.chance(50);
                    if needed {
                        required.push(json!(key));
                    }
                    if needed || rng.chance(50) {
                        instance.insert(key.to_owned(), value);
                    }
                }
            }
            (
                json!({
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": false
                }),
                Value::Object(instance),
            )
        }
        _ => {
            let schema =
                json!({"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]});
            let value = [json!("s"), json!(4), json!(false)][rng.below(3) as usize].clone();
            (schema, value)
        }
    }
}

/// A minimal value that satisfies a schema made by `generate`.
fn generate_exact(schema: &Value) -> Value {
    match schema.get("type") {
        Some(Value::String(t)) if t == "string" => {
            json!("a".repeat(schema["minLength"].as_u64().unwrap_or(0) as usize))
        }
        Some(Value::String(t)) if t == "integer" => schema["minimum"].clone(),
        Some(Value::String(t)) if t == "number" => json!(0.25),
        Some(Value::String(t)) if t == "boolean" => json!(true),
        Some(Value::String(t)) if t == "array" => {
            let min = schema["minItems"].as_u64().unwrap_or(0) as usize;
            Value::Array((0..min).map(|_| generate_exact(&schema["items"])).collect())
        }
        Some(Value::String(t)) if t == "object" => {
            let mut out = Map::new();
            for name in schema["required"].as_array().into_iter().flatten() {
                let key = name.as_str().unwrap_or("").to_owned();
                out.insert(key.clone(), generate_exact(&schema["properties"][&key]));
            }
            Value::Object(out)
        }
        Some(Value::Array(_)) => json!(null),
        _ => {
            if let Some(values) = schema.get("enum").and_then(Value::as_array) {
                values[0].clone()
            } else {
                json!("s")
            }
        }
    }
}

/// Breaks `value` in one way `schema` forbids; returns the location.
fn mutate(rng: &mut SplitMix64, schema: &Value, value: &mut Value, path: &str) -> String {
    if schema.get("type") == Some(&json!("object")) && schema.get("properties").is_some() {
        let Value::Object(map) = value else {
            return path.to_owned();
        };
        let required: Vec<String> = schema["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let present: Vec<String> = map
            .keys()
            .filter(|k| schema["properties"].get(k.as_str()).is_some())
            .cloned()
            .collect();
        match rng.below(3) {
            0 if !required.is_empty() => {
                let key = &required[rng.below(required.len() as u64) as usize];
                map.remove(key);
                return format!("{path}/{}", escape(key));
            }
            1 if !present.is_empty() => {
                let key = present[rng.below(present.len() as u64) as usize].clone();
                let sub = schema["properties"][&key].clone();
                if let Some(inner) = map.get_mut(&key) {
                    return mutate(rng, &sub, inner, &format!("{path}/{}", escape(&key)));
                }
            }
            _ => {}
        }
        map.insert("zz_unknown".to_owned(), json!(1));
        return format!("{path}/zz_unknown");
    }
    if schema.get("type") == Some(&json!("array")) {
        if let Value::Array(items) = value {
            if !items.is_empty() && rng.chance(60) {
                let index = rng.below(items.len() as u64) as usize;
                let sub = schema["items"].clone();
                return mutate(rng, &sub, &mut items[index], &format!("{path}/{index}"));
            }
        }
    }
    *value = if schema.get("anyOf").is_some() {
        json!([])
    } else {
        json!({})
    };
    path.to_owned()
}

fn random_json(rng: &mut SplitMix64, depth: usize) -> Value {
    match rng.below(if depth == 0 { 6 } else { 8 }) {
        0 => json!(null),
        1 => json!(rng.chance(50)),
        2 => json!(rng.below(100) as i64 - 50),
        3 => json!((rng.below(1000) as f64) / 8.0 - 20.0),
        4 => json!(["", "x", "é", "k2"][rng.below(4) as usize]),
        5 => json!(u64::MAX - rng.below(3)),
        6 => Value::Array(
            (0..rng.below(3))
                .map(|_| random_json(rng, depth - 1))
                .collect(),
        ),
        _ => Value::Object(
            (0..rng.below(4))
                .map(|_| {
                    (
                        KEYS[rng.below(5) as usize].to_owned(),
                        random_json(rng, depth - 1),
                    )
                })
                .collect(),
        ),
    }
}

fn root(schema: Value) -> Value {
    let mut properties = Map::new();
    properties.insert("v".to_owned(), schema);
    json!({"type": "object", "properties": properties, "required": ["v"], "additionalProperties": false})
}

#[test]
fn generated_values_pass_and_mutations_fail_at_the_right_place() {
    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    for case in 0..1500 {
        let (inner, value) = generate(&mut rng, 4);
        let schema_json = root(inner);
        let schema = Schema::compile(&schema_json)
            .unwrap_or_else(|e| panic!("case {case}: {e}\n{schema_json}"));
        let mut instance = json!({ "v": value });
        let problems = schema.check(&instance);
        assert!(
            problems.is_empty(),
            "case {case}: {problems:?}\n{schema_json}\n{instance}"
        );

        let location = mutate(&mut rng, &schema_json, &mut instance, "");
        let problems = schema.check(&instance);
        assert!(
            !problems.is_empty(),
            "case {case}: mutation at {location} went unnoticed\n{schema_json}\n{instance}"
        );
        for problem in &problems {
            assert!(
                location == problem.path || location.starts_with(&format!("{}/", problem.path)),
                "case {case}: {} is not a prefix of {location}\n{schema_json}\n{instance}",
                problem.path
            );
        }
    }
}

#[test]
fn random_values_against_random_schemas_never_panic_and_stay_sorted() {
    let mut rng = SplitMix64(0xDEAD_BEEF_0000_0001);
    for _ in 0..1500 {
        let (inner, _) = generate(&mut rng, 4);
        let schema = Schema::compile(&root(inner)).expect("compiles");
        let value = random_json(&mut rng, 3);
        let wrapped = if rng.chance(50) {
            json!({ "v": value })
        } else {
            value
        };
        let problems = schema.check(&wrapped);
        let mut sorted = problems.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(problems, sorted);
    }
}
