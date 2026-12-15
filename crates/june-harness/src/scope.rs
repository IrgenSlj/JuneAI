//! Selects the tool definitions a compiled run advertises.
//!
//! Dispatch still checks the live grant and the host's current target.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use june_agent::ToolDef;

/// A tool requested by a selected node. The request conveys no authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ToolRequest<'a> {
    /// Stable source node ID for diagnostics.
    pub node: &'a str,
    /// Canonical name in the installed registry.
    pub name: &'a str,
    /// If true, unavailable authority prevents compilation.
    pub required: bool,
}

/// Why the compiler cannot produce a fixed tool set.
#[derive(Debug, Eq, PartialEq)]
pub enum ScopeError {
    DuplicateTool { name: String },
    RequiredToolUnavailable { node: String, name: String },
}

impl fmt::Display for ScopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTool { name } => write!(f, "duplicate registered tool `{name}`"),
            Self::RequiredToolUnavailable { node, name } => {
                write!(f, "node `{node}` requires unavailable tool `{name}`")
            }
        }
    }
}

impl std::error::Error for ScopeError {}

/// Intersects node requests, installed definitions, user grants and permitted
/// task tools. Returns cloned definitions in name order for `june_agent::Config`.
/// A tool requested by several nodes is advertised once.
pub fn select_tools(
    registry: &[ToolDef],
    requests: &[ToolRequest<'_>],
    granted: &BTreeSet<String>,
    task_tools: &BTreeSet<String>,
) -> Result<Vec<ToolDef>, ScopeError> {
    let mut installed = BTreeMap::new();
    for tool in registry {
        let name = tool.spec().name.as_str();
        if installed.insert(name, tool).is_some() {
            return Err(ScopeError::DuplicateTool {
                name: name.to_owned(),
            });
        }
    }

    let mut requests = requests.to_vec();
    requests.sort_unstable_by_key(|request| (request.name, request.node));
    let mut selected = BTreeMap::new();
    for request in requests {
        let available = installed
            .get(request.name)
            .filter(|_| granted.contains(request.name) && task_tools.contains(request.name));
        match available {
            Some(&tool) => {
                selected.insert(request.name, tool);
            }
            None if request.required => {
                return Err(ScopeError::RequiredToolUnavailable {
                    node: request.node.to_owned(),
                    name: request.name.to_owned(),
                });
            }
            None => {}
        }
    }
    Ok(selected.into_values().cloned().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use june_agent::ToolEffect;
    use june_llm::ToolSpec;
    use serde_json::json;

    fn tool(name: &str) -> ToolDef {
        ToolDef::new(
            ToolSpec {
                name: name.into(),
                description: name.into(),
                parameters: json!({"type": "object", "additionalProperties": false}),
            },
            vec![ToolEffect::Read],
        )
        .unwrap()
    }

    fn tool_names(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn selects_only_requested_tools_in_all_scopes_and_in_name_order() {
        let mut registry = [tool("views"), tool("edit"), tool("read"), tool("extra")];
        let mut requests = ["views", "edit", "read", "read", "absent"].map(|name| ToolRequest {
            node: "drafting",
            name,
            required: false,
        });
        let granted = tool_names(&["read", "views", "absent", "extra"]);
        let task = tool_names(&["read", "views", "edit", "absent", "extra"]);
        let forward = select_tools(&registry, &requests, &granted, &task).unwrap();
        assert_eq!(forward, vec![tool("read"), tool("views")]);
        registry.reverse();
        requests.reverse();
        assert_eq!(
            select_tools(&registry, &requests, &granted, &task).unwrap(),
            forward
        );

        let task = tool_names(&["views"]);
        assert_eq!(
            select_tools(&registry, &requests, &granted, &task).unwrap(),
            vec![tool("views")]
        );
    }

    #[test]
    fn reports_the_node_requiring_a_tool_outside_the_grant() {
        let requests = [ToolRequest {
            node: "drafting",
            name: "edit",
            required: true,
        }];
        assert_eq!(
            select_tools(
                &[tool("edit")],
                &requests,
                &BTreeSet::new(),
                &tool_names(&["edit"])
            ),
            Err(ScopeError::RequiredToolUnavailable {
                node: "drafting".into(),
                name: "edit".into(),
            })
        );
    }

    #[test]
    fn refuses_ambiguous_installed_definitions() {
        assert_eq!(
            select_tools(
                &[tool("edit"), tool("edit")],
                &[],
                &BTreeSet::new(),
                &BTreeSet::new()
            ),
            Err(ScopeError::DuplicateTool {
                name: "edit".into()
            })
        );
    }
}
