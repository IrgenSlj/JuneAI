use std::collections::BTreeSet;

use june_agent::{Entry, Outcome, ToolEffect, ToolResult};
use june_harness::{compaction, mcp, scope, script};
use serde_json::json;

#[test]
fn scoped_mcp_evidence_survives_script_projection_and_compaction() {
    let client = mcp::Client {
        name: "fixture",
        version: "1",
    };
    let list = client.list("agenda", 1, None).unwrap();
    let page = list.decode(br#"{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete",
      "tools":[{"name":"events.list","inputSchema":{"type":"object","additionalProperties":false}}]}}"#).unwrap();
    let tool = page
        .tools
        .into_iter()
        .next()
        .unwrap()
        .bind(
            list.server(),
            "agenda_list",
            "Read calendar event IDs",
            vec![ToolEffect::Read],
        )
        .unwrap();
    let requests = [scope::ToolRequest {
        node: "morning",
        name: "agenda_list",
        required: true,
    }];
    let grant = BTreeSet::from(["agenda_list".into()]);
    let tools = scope::select_tools(
        std::slice::from_ref(tool.definition()),
        &requests,
        &grant,
        &grant,
    )
    .unwrap();

    let source = br#"[{"op":"push","value":{}},{"op":"call","name":"agenda_list"},
        {"op":"push","value":"events"},{"op":"get"},{"op":"len"},{"op":"return"}]"#;
    let mut vm = script::Vm::new(source, &tools, 12, 1).unwrap();
    let script::Yield::Call {
        id,
        name,
        arguments,
    } = vm.step().unwrap()
    else {
        panic!("one scoped call expected");
    };
    assert_eq!(name, tool.definition().spec().name);
    let request = client.call(2, &tool, arguments).unwrap();
    assert_eq!(request.server(), "agenda");
    let response = request
        .decode(
            br#"{"jsonrpc":"2.0","id":2,"result":{"resultType":"complete",
      "structuredContent":{"events":["review","planning"]}}}"#,
        )
        .unwrap();
    assert!(!response.is_error);
    vm.resume(id, response.structured_content.unwrap()).unwrap();
    assert_eq!(vm.step(), Ok(script::Yield::Returned(json!(2))));

    let source = compaction::Evidence {
        id: "agenda-result".into(),
        origin: compaction::Origin::External,
    };
    let caller_sources = BTreeSet::from([source.clone()]);
    let result = Entry::Result {
        call_id: id.to_string(),
        name,
        result: ToolResult::ok("Two events in the calendar"),
        reason: None,
    };
    let end = Entry::End(Outcome::Answered);
    let later = Entry::User {
        text: "Next brief".into(),
        origin: june_agent::Origin::Prompt,
    };
    let history = [
        compaction::History {
            entry: &result,
            tokens: 10,
            evidence: std::slice::from_ref(&source),
        },
        compaction::History {
            entry: &end,
            tokens: 0,
            evidence: &[],
        },
        compaction::History {
            entry: &later,
            tokens: 6,
            evidence: &[],
        },
    ];
    let plan = compaction::plan(&history, None, &caller_sources, 14, 4)
        .unwrap()
        .unwrap();
    assert_eq!(plan.recent[0].entry, &later);
    let summary = plan
        .finish("The calendar had two events.".into(), 4)
        .unwrap();
    assert_eq!(summary.evidence(), &caller_sources);
    assert!(!summary.usable_with(&BTreeSet::new()));
}
