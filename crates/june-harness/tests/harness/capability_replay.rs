use std::collections::BTreeSet;

use june_agent::ToolEffect;
use june_harness::{mcp, scope, script};
use serde_json::json;

#[test]
fn a_scoped_tool_of_a_server_runs_in_a_script() {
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
}
