use june_agent::schema::{Problem, Schema, SchemaError};
use serde_json::{Value, json};

fn compile(schema: Value) -> Schema {
    Schema::compile(&schema).expect("the schema compiles")
}

fn rejects(schema: Value) -> SchemaError {
    Schema::compile(&schema).expect_err("the schema is refused")
}

/// A closed root with one property `x` holding `sub`.
fn with_x(sub: Value) -> Schema {
    compile(json!({
        "type": "object",
        "properties": {"x": sub},
        "additionalProperties": false
    }))
}

fn lines(problems: &[Problem]) -> Vec<String> {
    problems
        .iter()
        .map(|p| format!("{}: {}", p.path, p.message))
        .collect()
}

fn x_lines(sub: Value, x: Value) -> Vec<String> {
    lines(&with_x(sub).check(&json!({"x": x})))
}

fn ok(sub: Value, x: Value) {
    assert_eq!(x_lines(sub, x.clone()), Vec::<String>::new(), "{x}");
}

#[test]
fn types() {
    ok(json!({"type": "string"}), json!("a"));
    ok(json!({"type": "boolean"}), json!(true));
    ok(json!({"type": "null"}), json!(null));
    ok(json!({"type": "array"}), json!([]));
    ok(
        json!({"type": "object", "additionalProperties": {}}),
        json!({}),
    );
    ok(json!({"type": "number"}), json!(3));
    ok(json!({"type": "number"}), json!(3.5));
    ok(json!({"type": "integer"}), json!(3.0));
    ok(json!({"type": "integer"}), json!(-7));
    ok(json!({"type": ["string", "null"]}), json!(null));
    assert_eq!(
        x_lines(json!({"type": "integer"}), json!("ten")),
        vec!["/x: expected integer, got string \"ten\""]
    );
    assert_eq!(
        x_lines(json!({"type": "integer"}), json!(3.5)),
        vec!["/x: expected integer, got number 3.5"]
    );
    assert_eq!(
        x_lines(json!({"type": ["string", "null"]}), json!(3)),
        vec!["/x: expected string or null, got number 3"]
    );
    assert_eq!(
        x_lines(json!({"type": "string"}), json!(true)),
        vec!["/x: expected string, got boolean true"]
    );
    assert_eq!(
        x_lines(json!({"type": "string"}), json!(null)),
        vec!["/x: expected string, got null"]
    );
    assert_eq!(
        x_lines(json!({"type": "string"}), json!([1])),
        vec!["/x: expected string, got array"]
    );
    assert_eq!(
        x_lines(json!({"type": "string"}), json!({})),
        vec!["/x: expected string, got object"]
    );
}

#[test]
fn long_strings_are_cut_in_messages() {
    let long = "a".repeat(60);
    let got = x_lines(json!({"type": "integer"}), json!(long));
    assert_eq!(
        got,
        vec![format!(
            "/x: expected integer, got string \"{}...\"",
            "a".repeat(40)
        )]
    );
}

#[test]
fn root_must_be_an_object_value() {
    let schema = compile(json!({"type": "object", "additionalProperties": false}));
    assert_eq!(
        lines(&schema.check(&json!([1]))),
        vec![": expected object, got array"]
    );
}

#[test]
fn enum_and_const() {
    ok(json!({"enum": ["a", "b"]}), json!("b"));
    ok(json!({"enum": [1, 2]}), json!(1.0));
    ok(
        json!({"enum": [{"a": 1, "b": 2}]}),
        json!({"b": 2.0, "a": 1}),
    );
    ok(json!({"const": null}), json!(null));
    ok(json!({"const": [1, {"k": "v"}]}), json!([1.0, {"k": "v"}]));
    assert_eq!(
        x_lines(json!({"enum": ["a", "b", "c"]}), json!("d")),
        vec!["/x: expected one of \"a\", \"b\", \"c\", got string \"d\""]
    );
    let many: Vec<Value> = (0..12).map(|n| json!(n)).collect();
    assert_eq!(
        x_lines(json!({"enum": many}), json!(99)),
        vec!["/x: expected one of 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ..., got number 99"]
    );
    assert_eq!(
        x_lines(json!({"const": "x"}), json!("y")),
        vec!["/x: expected \"x\", got string \"y\""]
    );
    assert_eq!(
        x_lines(json!({"const": {"a": 1}}), json!({"a": 2})).len(),
        1
    );
}

#[test]
fn a_list_or_an_object_is_the_same_only_when_all_of_it_is() {
    let list = || json!({"const": [1, 2]});
    ok(list(), json!([1, 2]));
    for other in [
        json!([1, 3]),
        json!([3, 2]),
        json!([3, 4]),
        json!([1]),
        json!([]),
    ] {
        assert_eq!(x_lines(list(), other.clone()).len(), 1, "{other}");
    }
    let object = || json!({"const": {"a": 1, "b": 2}});
    ok(object(), json!({"b": 2, "a": 1}));
    for other in [
        json!({"a": 1, "b": 3}),
        json!({"a": 1, "c": 2}),
        json!({"a": 1}),
    ] {
        assert_eq!(x_lines(object(), other.clone()).len(), 1, "{other}");
    }
}

#[test]
fn a_list_of_ten_choices_is_shown_whole() {
    let line = |count: i64| {
        let choices: Vec<i64> = (0..count).collect();
        x_lines(json!({ "enum": choices }), json!(99)).remove(0)
    };
    assert!(line(10).contains("8, 9, got number 99"), "{}", line(10));
    assert!(
        line(11).contains("8, 9, ..., got number 99"),
        "{}",
        line(11)
    );
}

#[test]
fn numeric_bounds() {
    ok(json!({"minimum": 1}), json!(1));
    ok(json!({"maximum": 5}), json!(5));
    ok(json!({"exclusiveMinimum": 0}), json!(0.5));
    ok(json!({"exclusiveMaximum": 5}), json!(4.9));
    ok(json!({"minimum": 1}), json!("not a number"));
    assert_eq!(
        x_lines(json!({"minimum": 1}), json!(0)),
        vec!["/x: expected at least 1, got 0"]
    );
    assert_eq!(
        x_lines(json!({"exclusiveMinimum": 0}), json!(0)),
        vec!["/x: expected more than 0, got 0"]
    );
    assert_eq!(
        x_lines(json!({"maximum": 5}), json!(9)),
        vec!["/x: expected at most 5, got 9"]
    );
    assert_eq!(
        x_lines(json!({"exclusiveMaximum": 5}), json!(5)),
        vec!["/x: expected less than 5, got 5"]
    );
}

#[test]
fn numbers_compare_exactly_at_the_edges() {
    let two53: u64 = 1 << 53;
    // 2^53 + 1 is not representable as f64; compare exactly.
    ok(json!({"minimum": two53}), json!(two53 + 1));
    assert_eq!(
        x_lines(json!({"maximum": two53}), json!(two53 + 1)).len(),
        1
    );
    ok(json!({"maximum": 9_007_199_254_740_992.0}), json!(two53));
    assert_eq!(
        x_lines(
            json!({"maximum": 9_007_199_254_740_992.0}),
            json!(two53 + 1)
        )
        .len(),
        1
    );
    ok(json!({"const": two53}), json!(9_007_199_254_740_992.0));
    assert_eq!(
        x_lines(json!({"const": two53 + 1}), json!(9_007_199_254_740_992.0)).len(),
        1
    );
    // u64::MAX against 2^64 as a float.
    ok(
        json!({"exclusiveMaximum": 18_446_744_073_709_551_616.0}),
        json!(u64::MAX),
    );
    assert_eq!(
        x_lines(
            json!({"minimum": 18_446_744_073_709_551_616.0}),
            json!(u64::MAX)
        )
        .len(),
        1
    );
    ok(json!({"minimum": u64::MAX}), json!(u64::MAX));
    assert_eq!(
        x_lines(json!({"minimum": u64::MAX}), json!(u64::MAX - 1)).len(),
        1
    );
    ok(json!({"minimum": i64::MIN}), json!(i64::MIN));
    ok(json!({"minimum": -1.0e30}), json!(i64::MIN));
    ok(json!({"maximum": 1.0e30}), json!(u64::MAX));
    assert_eq!(
        x_lines(json!({"minimum": 1.0e30}), json!(u64::MAX)).len(),
        1
    );
    ok(json!({"exclusiveMinimum": 0.5}), json!(1));
    assert_eq!(x_lines(json!({"minimum": 0.5}), json!(0)).len(), 1);
    ok(json!({"type": "integer"}), json!(1.0e18));
}

#[test]
fn string_lengths_count_scalar_values() {
    ok(json!({"minLength": 1, "maxLength": 1}), json!("é"));
    ok(json!({"minLength": 1, "maxLength": 1}), json!("\u{1F600}"));
    ok(json!({"minLength": 3.0}), json!("abc"));
    assert_eq!(
        x_lines(json!({"minLength": 3}), json!("ab")),
        vec!["/x: expected at least 3 characters, got 2"]
    );
    assert_eq!(
        x_lines(json!({"maxLength": 3}), json!("abcd")),
        vec!["/x: expected at most 3 characters, got 4"]
    );
    ok(json!({"minLength": 3}), json!(5));
}

#[test]
fn arrays() {
    ok(json!({"items": {"type": "integer"}}), json!([1, 2, 3]));
    assert_eq!(
        x_lines(
            json!({"items": {"type": "integer"}}),
            json!([1, "a", 3, "b"])
        ),
        vec![
            "/x/1: expected integer, got string \"a\"",
            "/x/3: expected integer, got string \"b\""
        ]
    );
    assert_eq!(
        x_lines(json!({"minItems": 1}), json!([])),
        vec!["/x: expected at least 1 items, got 0"]
    );
    assert_eq!(
        x_lines(json!({"maxItems": 3}), json!([1, 2, 3, 4])),
        vec!["/x: expected at most 3 items, got 4"]
    );
    ok(json!({"minItems": 1}), json!("str"));
}

#[test]
fn objects() {
    let schema = compile(json!({
        "type": "object",
        "properties": {"path": {"type": "string"}, "mode": {"enum": ["text", "bytes"]}},
        "required": ["path", "mode"],
        "additionalProperties": false
    }));
    assert!(
        schema
            .check(&json!({"path": "a", "mode": "text"}))
            .is_empty()
    );
    assert_eq!(
        lines(&schema.check(&json!({"pathh": "a", "mode": "x"}))),
        vec![
            "/mode: expected one of \"text\", \"bytes\", got string \"x\"",
            "/path: missing required property",
            "/pathh: unknown property; did you mean \"path\"?",
        ]
    );
}

#[test]
fn unknown_property_hints() {
    let schema = compile(json!({
        "type": "object",
        "properties": {"alpha": {}, "omega": {}, "Path": {}},
        "additionalProperties": false
    }));
    let got = |key: &str| lines(&schema.check(&json!({ key: 1 })))[0].clone();
    assert_eq!(
        got("path"),
        "/path: unknown property; did you mean \"Path\"?"
    );
    assert_eq!(
        got("alpa"),
        "/alpa: unknown property; did you mean \"alpha\"?"
    );
    assert_eq!(
        got("zzzzzz"),
        "/zzzzzz: unknown property; allowed: \"Path\", \"alpha\", \"omega\""
    );
    let tie = compile(json!({
        "type": "object",
        "properties": {"ab": {}, "ac": {}},
        "additionalProperties": false
    }));
    assert_eq!(
        lines(&tie.check(&json!({"ad": 1})))[0],
        "/ad: unknown property; allowed: \"ab\", \"ac\""
    );
    let none = compile(json!({"type": "object", "additionalProperties": false}));
    assert_eq!(
        lines(&none.check(&json!({"a": 1}))),
        vec!["/a: unknown property; this object takes no properties"]
    );
    let props: serde_json::Map<String, Value> = (0..12)
        .map(|n| (format!("name{n:02}"), json!({})))
        .collect();
    let many = compile(json!({
        "type": "object",
        "properties": props,
        "additionalProperties": false
    }));
    let text = lines(&many.check(&json!({"qqqqqqqqqqqq": 1})))[0].clone();
    assert!(text.ends_with("\"name09\", ..."), "{text}");
}

#[test]
fn additional_properties_schema_checks_extra_keys() {
    let schema = compile(json!({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "additionalProperties": {"type": "integer"}
    }));
    assert!(schema.check(&json!({"a": "s", "b": 1})).is_empty());
    assert_eq!(
        lines(&schema.check(&json!({"a": "s", "b": "no"}))),
        vec!["/b: expected integer, got string \"no\""]
    );
}

#[test]
fn pointers_are_escaped() {
    let schema = compile(json!({
        "type": "object",
        "properties": {"a/b": {"type": "integer"}, "m~n": {"type": "integer"}},
        "required": ["a/b", "m~n"],
        "additionalProperties": false
    }));
    assert_eq!(
        lines(&schema.check(&json!({"a/b": "x", "qqq/rrr": 1}))),
        vec![
            "/a~1b: expected integer, got string \"x\"",
            "/m~0n: missing required property",
            "/qqq~1rrr: unknown property; allowed: \"a/b\", \"m~n\"",
        ]
    );
}

#[test]
fn problems_are_sorted_and_unique() {
    let schema = compile(json!({
        "type": "object",
        "properties": {"z": {"type": "integer"}, "a": {"type": "integer"}},
        "required": ["z", "a"],
        "additionalProperties": false,
        "allOf": [{"required": ["m"]}, {"required": ["m"]}]
    }));
    let got = schema.check(&json!({}));
    let mut sorted = got.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(got, sorted);
    assert_eq!(
        lines(&got),
        vec![
            "/a: missing required property",
            "/m: missing required property",
            "/z: missing required property"
        ]
    );
}

#[test]
fn logic_keywords() {
    ok(
        json!({"allOf": [{"type": "integer"}, {"minimum": 1}]}),
        json!(2),
    );
    assert_eq!(
        x_lines(
            json!({"allOf": [{"type": "integer"}, {"minimum": 1}]}),
            json!(0)
        ),
        vec!["/x: expected at least 1, got 0"]
    );
    ok(json!({"not": {"type": "string"}}), json!(1));
    assert_eq!(
        x_lines(json!({"not": {"type": "string"}}), json!("s")),
        vec!["/x: matches a forbidden shape"]
    );
    ok(json!(true), json!("anything"));
    assert_eq!(
        x_lines(json!(false), json!(1)),
        vec!["/x: not allowed here"]
    );
    ok(
        json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
        json!(1),
    );
    ok(
        json!({"oneOf": [{"type": "string"}, {"type": "integer"}]}),
        json!("a"),
    );
    assert_eq!(
        x_lines(
            json!({"oneOf": [{"type": "number"}, {"type": "integer"}]}),
            json!(3)
        ),
        vec!["/x: matches more than one allowed shape"]
    );
    ok(
        json!({"anyOf": [{"type": "number"}, {"type": "integer"}]}),
        json!(3),
    );
}

#[test]
fn unions_report_the_closest_branch() {
    let shapes = json!({"oneOf": [
        {"type": "object", "properties": {"kind": {"const": "a"}, "n": {"type": "integer"}},
         "required": ["kind", "n"], "additionalProperties": false},
        {"type": "object", "properties": {"kind": {"const": "b"}}, "required": ["kind"],
         "additionalProperties": false}
    ]});
    assert_eq!(
        x_lines(shapes.clone(), json!({"kind": "a", "n": "x", "zzzz": 1})),
        vec![
            "/x: matches none of the 2 allowed shapes; errors are for the closest",
            "/x/n: expected integer, got string \"x\"",
            "/x/zzzz: unknown property; allowed: \"kind\", \"n\"",
        ]
    );
    // No discriminator match: the branch with fewest problems wins; ties go first.
    assert_eq!(
        x_lines(shapes, json!({"kind": "c"})),
        vec![
            "/x: matches none of the 2 allowed shapes; errors are for the closest",
            "/x/kind: expected \"b\", got string \"c\"",
        ]
    );
    let tie = json!({"anyOf": [{"type": "string"}, {"type": "integer"}]});
    assert_eq!(
        x_lines(tie, json!(true)),
        vec![
            "/x: expected string, got boolean true",
            "/x: matches none of the 2 allowed shapes; errors are for the closest",
        ]
    );
}

#[test]
fn a_shape_that_names_itself_is_the_closest_though_it_has_more_problems() {
    let shapes = json!({"oneOf": [
        {"type": "object", "additionalProperties": {},
         "properties": {"n": {"type": "integer"}, "any": {}}},
        {"type": "object", "properties": {
            "kind": {"const": "b"}, "n": {"type": "integer"}, "m": {"type": "integer"}},
         "additionalProperties": {}}
    ]});
    let named = x_lines(shapes, json!({"kind": "b", "n": "x", "m": "y"}));
    assert_eq!(named.len(), 3, "{named:?}");
    assert!(named.iter().any(|line| line.starts_with("/x/m:")));

    let plain = json!({"anyOf": [
        {"type": "number", "minimum": 10, "enum": [12]},
        {"type": "string"}
    ]});
    let plain = x_lines(plain, json!(5));
    assert_eq!(plain.len(), 2, "the fewest problems win: {plain:?}");
}

#[test]
fn annotations_are_ignored() {
    ok(
        json!({"type": "string", "format": "email", "title": "t", "description": "d",
              "examples": [1], "deprecated": true, "readOnly": true, "writeOnly": false,
              "$comment": "c", "x-extra": {"anything": 1}}),
        json!("not an email"),
    );
    let schema = compile(json!({
        "type": "object",
        "properties": {"a": {"type": "string", "default": "filled"}},
        "additionalProperties": false
    }));
    let value = json!({});
    assert!(schema.check(&value).is_empty());
    assert_eq!(value, json!({}));
}

#[test]
fn compile_accepts_the_known_meta_schemas() {
    for uri in [
        "https://json-schema.org/draft/2020-12/schema",
        "http://json-schema.org/draft-07/schema#",
        "http://json-schema.org/draft-07/schema",
    ] {
        compile(json!({"$schema": uri, "type": "object", "additionalProperties": false}));
    }
}

#[test]
fn compile_errors_name_the_keyword() {
    let closed = |extra: Value| {
        let mut base = json!({"type": "object", "additionalProperties": false});
        for (k, v) in extra.as_object().expect("an object") {
            base[k] = v.clone();
        }
        base
    };
    let e = rejects(closed(json!({"requried": ["a"]})));
    assert_eq!(e.path, "/requried");
    assert_eq!(e.message, "unknown keyword `requried`");
    assert_eq!(e.to_string(), "/requried: unknown keyword `requried`");
    let e = rejects(closed(json!({"pattern": "a"})));
    assert_eq!(e.message, "`pattern` is not supported yet");
    for key in [
        "patternProperties",
        "multipleOf",
        "uniqueItems",
        "minProperties",
        "maxProperties",
        "dependentRequired",
        "dependentSchemas",
        "prefixItems",
        "contains",
        "propertyNames",
        "if",
        "then",
        "else",
        "unevaluatedProperties",
        "unevaluatedItems",
    ] {
        let e = rejects(closed(json!({ key: 1 })));
        assert_eq!(e.message, format!("`{key}` is not supported yet"));
    }
    for key in [
        "$ref",
        "$defs",
        "definitions",
        "$id",
        "$anchor",
        "$dynamicRef",
    ] {
        let e = rejects(closed(json!({ key: 1 })));
        assert_eq!(e.message, format!("unknown keyword `{key}`"));
    }
    assert!(rejects(json!([])).message.contains("root"));
    assert!(rejects(json!(true)).message.contains("root"));
    assert!(rejects(json!({"type": ["object"], "additionalProperties": false})).path == "/type");
    assert!(
        rejects(json!({"additionalProperties": false}))
            .message
            .contains("root")
    );
    let e = rejects(json!({"type": "object"}));
    assert_eq!(e.path, "");
    assert_eq!(e.message, "objects must set additionalProperties");
    let e = rejects(json!({"type": "object", "additionalProperties": true}));
    assert_eq!(e.message, "objects must set additionalProperties");
    let e = rejects(closed(json!({"properties": {"o": {"type": "object"}}})));
    assert_eq!(e.path, "/properties/o");
    rejects(closed(
        json!({"properties": {"o": {"type": ["null", "object"]}}}),
    ));
    compile(closed(
        json!({"properties": {"o": {"properties": {"p": {}}}}}),
    ));
    let e = rejects(closed(json!({"$schema": "http://example.com/other"})));
    assert!(e.message.contains("$schema"));
    let e = rejects(closed(
        json!({"properties": {"a": {"$schema": "https://json-schema.org/draft/2020-12/schema"}}}),
    ));
    assert_eq!(e.path, "/properties/a/$schema");
    let e = rejects(closed(json!({"properties": {"a": {}}, "required": ["b"]})));
    assert_eq!(e.path, "/required");
    compile(json!({"type": "object", "additionalProperties": {}, "required": ["b"]}));
    let e = rejects(closed(
        json!({"properties": {"a": {"minLength": 5, "maxLength": 2}}}),
    ));
    assert!(e.message.contains("minLength"));
    rejects(closed(
        json!({"properties": {"a": {"minItems": 5, "maxItems": 2}}}),
    ));
    rejects(closed(
        json!({"properties": {"a": {"minimum": 5, "maximum": 2}}}),
    ));
}

#[test]
fn compile_errors_for_malformed_keywords() {
    let bad = |sub: Value| {
        rejects(json!({
            "type": "object",
            "properties": {"a": sub},
            "additionalProperties": false
        }))
    };
    bad(json!(1));
    bad(json!("string"));
    bad(json!({"type": "str"}));
    bad(json!({"type": []}));
    bad(json!({"type": ["string", "string"]}));
    bad(json!({"type": 5}));
    bad(json!({"properties": []}));
    bad(json!({"required": "a"}));
    bad(json!({"required": ["a", "a"]}));
    bad(json!({"required": [1]}));
    bad(json!({"additionalProperties": 1}));
    bad(json!({"items": [{"type": "string"}]}));
    bad(json!({"minItems": -1}));
    bad(json!({"maxItems": 1.5}));
    bad(json!({"minLength": "3"}));
    bad(json!({"enum": []}));
    bad(json!({"enum": 1}));
    bad(json!({"minimum": true}));
    bad(json!({"exclusiveMinimum": true}));
    bad(json!({"exclusiveMaximum": "1"}));
    bad(json!({"anyOf": []}));
    bad(json!({"oneOf": {}}));
    bad(json!({"allOf": [1]}));
    bad(json!({"not": 1}));
    compile(json!({
        "type": "object",
        "properties": {"a": {"const": null, "minLength": 3.0}},
        "additionalProperties": false
    }));
}

#[test]
fn depth_and_size_are_bounded() {
    // The root is level 1; `nested_root(32)` is exactly 32 levels.
    Schema::compile(&nested_root(32)).expect("32 levels compile");
    let e = Schema::compile(&nested_root(33)).expect_err("33 levels refused");
    assert!(e.message.contains("32"), "{}", e.message);
    let props: serde_json::Map<String, Value> =
        (0..10_001).map(|n| (format!("p{n}"), json!({}))).collect();
    let e = rejects(json!({
        "type": "object",
        "properties": props,
        "additionalProperties": false
    }));
    assert!(e.message.contains("10000"));
}

fn nested_root(levels: usize) -> Value {
    if levels == 1 {
        return json!({"type": "object", "additionalProperties": false});
    }
    let mut inner = json!({"type": "string"});
    for _ in 2..levels {
        inner = json!({
            "type": "object",
            "properties": {"a": inner},
            "additionalProperties": false
        });
    }
    json!({"type": "object", "properties": {"a": inner}, "additionalProperties": false})
}

#[test]
fn deep_values_do_not_panic() {
    let schema = Schema::compile(&nested_root(32)).expect("compiles");
    let mut value = json!("leaf");
    for _ in 0..40 {
        value = json!({"a": value});
    }
    assert!(!schema.check(&value).is_empty());
}

#[test]
fn schemas_are_comparable_and_cloneable() {
    let a = compile(json!({"type": "object", "additionalProperties": false}));
    assert_eq!(a, a.clone());
    let b = compile(json!({"type": "object", "additionalProperties": {}}));
    assert_ne!(a, b);
}

#[test]
fn model_facing_texts() {
    use june_agent::text;
    let schema = compile(json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    }));
    let args: serde_json::Map<String, Value> =
        (0..11).map(|n| (format!("k{n:02}"), json!(n))).collect();
    let args = Value::Object(args);
    let problems = schema.check(&args);
    assert_eq!(problems.len(), 11);
    let got = text::invalid_arguments("t", &problems, &args);
    let rows: Vec<&str> = got.lines().collect();
    assert_eq!(
        rows[0],
        "Invalid arguments for tool \"t\". The tool did not run."
    );
    assert_eq!(
        rows[1],
        "- /k00: unknown property; this object takes no properties"
    );
    assert_eq!(
        rows[8],
        "- /k07: unknown property; this object takes no properties"
    );
    assert_eq!(rows[9], "- and 3 more");
    assert!(rows[10].starts_with("Received: {\"k00\":0,"));
    let root = text::invalid_arguments(
        "t",
        &compile(json!({"type": "object", "additionalProperties": false})).check(&json!([])),
        &json!([]),
    );
    assert_eq!(
        root,
        "Invalid arguments for tool \"t\". The tool did not run.\n- (root): expected object, got array\nReceived: []"
    );

    // `{"k":"` is 6 bytes, so a cut at 1024 falls inside a 3-byte character.
    let long = json!({"k": "\u{20AC}".repeat(2000)});
    let got = text::invalid_arguments("t", &[], &long);
    assert_eq!(
        got.lines().last(),
        Some(format!("Received: {{\"k\":\"{}...", "\u{20AC}".repeat(339)).as_str())
    );

    let got = text::malformed_arguments("t", "{\"a\":");
    assert_eq!(
        got,
        "Arguments for tool \"t\" are not valid JSON: EOF while parsing a value at line 1 column 5. The tool did not run.\nReceived: {\"a\":"
    );
    let raw = format!("{{\"a\":\"{}", "\u{1F600}".repeat(2000));
    let got = text::malformed_arguments("t", &raw);
    let received = got.lines().last().expect("a line");
    // 6 bytes of prefix, then 4-byte characters: 254 fit in 1024.
    assert_eq!(
        received,
        format!("Received: {{\"a\":\"{}...", "\u{1F600}".repeat(254))
    );
    let got = text::malformed_arguments("t", "{}");
    assert!(got.starts_with("Arguments for tool \"t\" are incomplete."));

    assert_eq!(
        text::unknown_tool("x", &["a", "b"]),
        "There is no tool named \"x\". The tool did not run. Tools offered: \"a\", \"b\"."
    );
    assert_eq!(
        text::unknown_tool("x", &[]),
        "There is no tool named \"x\". The tool did not run. No tools are offered."
    );
}

#[test]
fn long_string_members_keep_their_closing_quote() {
    let long = "b".repeat(50);
    let cut = format!("\"{}...\"", "b".repeat(40));
    assert_eq!(
        x_lines(json!({"enum": [long, "a"]}), json!("z")),
        vec![format!(
            "/x: expected one of {cut}, \"a\", got string \"z\""
        )]
    );
    assert_eq!(
        x_lines(json!({"const": "b".repeat(50)}), json!(1)),
        vec![format!("/x: expected {cut}, got number 1")]
    );
}

#[test]
fn model_sent_text_cannot_forge_lines_or_grow_without_bound() {
    use june_agent::text;
    let schema = compile(json!({"type": "object", "additionalProperties": false}));
    let args = json!({"a\nb\r\u{1}": 1});
    let problems = schema.check(&args);
    let got = text::invalid_arguments("t\nx", &problems, &args);
    let rows: Vec<&str> = got.lines().collect();
    assert_eq!(rows.len(), 3, "{got}");
    assert_eq!(
        rows[0],
        "Invalid arguments for tool \"t\\nx\". The tool did not run."
    );
    assert_eq!(
        rows[1],
        "- /a\\nb\\r\\u{0001}: unknown property; this object takes no properties"
    );

    let mut map = serde_json::Map::new();
    map.insert("k".repeat(1_000_000), json!(1));
    let args = Value::Object(map);
    let got = text::invalid_arguments("t", &schema.check(&args), &args);
    assert!(got.len() < 1500, "{}", got.len());
    assert!(got.contains(&format!("- /{}...: unknown", "k".repeat(199))));

    let got = text::unknown_tool(&"n".repeat(5000), &["a"]);
    assert!(got.len() < 400);
    let got = text::malformed_arguments("a\nb", "{\"a\":\n\"");
    assert_eq!(got.lines().count(), 2, "{got}");

    let value = json!({"x": "line\nbreak"});
    let sub = with_x(json!({"type": "integer"}));
    assert_eq!(
        lines(&sub.check(&value)),
        vec!["/x: expected integer, got string \"line\\nbreak\""]
    );
}

#[test]
fn many_unknown_keys_are_checked_quickly() {
    let props: serde_json::Map<String, Value> = (0..20)
        .map(|n| (format!("property{n:02}"), json!({})))
        .collect();
    let schema = compile(json!({
        "type": "object",
        "properties": props,
        "additionalProperties": false
    }));
    let args: serde_json::Map<String, Value> = (0..50_000)
        .map(|n| (format!("unknown{n}"), json!(n)))
        .collect();
    let problems = schema.check(&Value::Object(args));
    assert_eq!(problems.len(), 50_000);
}

#[test]
fn a_hint_is_given_for_two_wrong_letters_and_for_one_name_alone() {
    let long = "p".repeat(256);
    let longer = "q".repeat(257);
    let schema = compile(json!({
        "type": "object",
        "properties": {
            "reminder": {}, "color": {}, "colon": {}, &long: {}, &longer: {}
        },
        "additionalProperties": false
    }));
    let hint = |key: &str| {
        let told = lines(&schema.check(&json!({ key: 1 })))[0].clone();
        told.split("did you mean ").nth(1).map(str::to_owned)
    };
    // Letters left out, put in, changed, and at either end.
    for near in [
        "reminde",
        "remind",
        "reminders",
        "xreminder",
        "xxreminder",
        "reminxxer",
        "xeminder",
    ] {
        assert_eq!(hint(near).as_deref(), Some("\"reminder\"?"), "{near}");
    }
    for far in ["remin", "xxxreminder", "xemxndex", "minderre", "aeminder12"] {
        assert_eq!(hint(far), None, "{far}");
    }
    assert_eq!(hint("colo"), None, "it may be either");
    // Longer names are not compared, so that no key costs much.
    assert!(hint(&long[1..]).is_some());
    assert!(hint(&format!("x{}", &long[1..])).is_some());
    assert_eq!(hint(&format!("{long}p")), None);
    assert_eq!(hint(&longer[1..]), None);
}

#[test]
fn ten_names_are_listed_and_the_rest_are_dots() {
    let told = |count: usize| {
        let names = (0..count).map(|n| (format!("name{n:02}"), json!({})));
        let names: serde_json::Map<String, Value> = names.collect();
        let schema =
            json!({ "type": "object", "properties": names, "additionalProperties": false });
        lines(&compile(schema).check(&json!({ "zzzzzzzzz": 1 })))[0].clone()
    };
    assert!(told(10).ends_with("\"name09\""), "{}", told(10));
    assert!(told(11).ends_with("\"name09\", ..."), "{}", told(11));
}

#[test]
fn a_schema_has_a_most_depth_and_size() {
    let nest = |depth: usize, wrap: fn(Value) -> Value| {
        let inner = (0..depth).fold(json!({}), |inner, _| wrap(inner));
        Schema::compile(
            &json!({ "type": "object", "properties": { "x": inner }, "additionalProperties": false }),
        )
    };
    // The root is the first level and `x` the second.
    for wrap in [
        (|inner| json!({ "items": inner })) as fn(Value) -> Value,
        |inner| json!({ "anyOf": [inner] }),
    ] {
        assert_eq!(nest(30, wrap).err(), None);
        let error = nest(31, wrap).unwrap_err().to_string();
        assert!(error.contains("deeper than 32"), "{error}");
    }
    let wide = |count: usize| {
        let all: Vec<Value> = vec![json!({}); count];
        Schema::compile(
            &json!({ "type": "object", "properties": { "x": { "anyOf": all } }, "additionalProperties": false }),
        )
    };
    assert_eq!(wide(9_997).err(), None);
    let error = wide(9_998).unwrap_err().to_string();
    assert!(error.contains("at most 10000"), "{error}");
}

#[test]
fn numbers_at_the_edges_compare_as_they_are() {
    // Past the largest signed number, and a fraction.
    ok(json!({"type": "integer"}), json!(u64::MAX));
    assert_eq!(x_lines(json!({"type": "integer"}), json!(0.5)).len(), 1);
    // One more than a fraction-free float can count to.
    let most = 9_007_199_254_740_993_i64;
    ok(json!({"minimum": 9_007_199_254_740_992.0}), json!(most));
    let above = json!({"exclusiveMaximum": 9_007_199_254_740_992.0});
    assert_eq!(x_lines(above, json!(most)).len(), 1);
    ok(json!({"maximum": 1.9e19}), json!(u64::MAX));
    ok(json!({"minimum": -1.9e19}), json!(i64::MIN));
    let same = json!({"type": "object", "properties": {"x": {"exclusiveMinimum": 1, "exclusiveMaximum": 1}}, "additionalProperties": false});
    assert_eq!(Schema::compile(&same).err(), None);
    let crossed = json!({"type": "object", "properties": {"x": {"exclusiveMinimum": 2, "exclusiveMaximum": 1}}, "additionalProperties": false});
    assert!(rejects(crossed).to_string().contains("exclusiveMinimum"));
}
