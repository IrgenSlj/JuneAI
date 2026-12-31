use june_screen::tools::{Program, Review};
use serde_json::{Value, json};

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
    assert!(!programs[0].asks_out);
    assert!(Program::read(&json!({})).is_empty());
}

#[test]
fn a_program_that_asks_the_internet_says_where_and_what_may_go() {
    let list = |allowed: Value| {
        json!({"programs": [{"name": "sky", "reads": ["/p"], "folder": null,
            "tools": [{"name": "now", "asks": false}],
            "addresses": ["a.example.org", "b.example.org"], "allowed": allowed}]})
    };
    let program = Program::read(&list(json!([]))).remove(0);
    assert_eq!(
        program.words,
        "now\nIt reads /p, and changes nothing. It starts no other program. June asks \
         a.example.org and b.example.org on the internet for it, and nowhere else: what it reads \
         may go there. June asks you before the first time at each."
    );
    assert!(!program.asks_out);
    let program = Program::read(&list(json!(["a.example.org"]))).remove(0);
    assert!(program.words.ends_with("You said yes to a.example.org."));
    assert!(program.asks_out);
}
