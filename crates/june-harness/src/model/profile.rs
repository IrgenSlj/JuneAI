use serde::{Deserialize, Serialize};

/// Measured model capabilities used to plan tool loading. Agent preferences
/// and host permissions are separate inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelProfile {
    /// Model id as the provider names it.
    pub id: String,
    /// License of the weights or the service terms.
    pub license: String,
    /// Context window in tokens.
    pub window: u32,
    /// Most tools the model handles well when all are loaded up front.
    pub max_eager_tools: u16,
    /// Whether the model can search its own deferred tools.
    pub self_search: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let p = ModelProfile {
            id: "m".into(),
            license: "Apache-2.0".into(),
            window: 32_768,
            max_eager_tools: 12,
            self_search: false,
        };
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<ModelProfile>(&text).unwrap(), p);
    }

    #[test]
    fn unknown_field_is_rejected() {
        let text = r#"{"id":"m","license":"x","window":1,"max_eager_tools":1,"self_search":true,"extra":1}"#;
        assert!(serde_json::from_str::<ModelProfile>(text).is_err());
    }
}
