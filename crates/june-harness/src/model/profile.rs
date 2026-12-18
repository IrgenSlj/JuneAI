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
    /// Suppress reasoning on a route that supports the setting.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_thinking: bool,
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
            disable_thinking: true,
        };
        let text = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<ModelProfile>(&text).unwrap(), p);
    }

    #[test]
    fn old_profiles_leave_provider_thinking_at_its_default() {
        let text = r#"{"id":"m","license":"x","window":1,"max_eager_tools":1,"self_search":true}"#;
        let profile: ModelProfile = serde_json::from_str(text).unwrap();
        assert!(!profile.disable_thinking);
        assert_eq!(serde_json::to_string(&profile).unwrap(), text);
    }

    #[test]
    fn unknown_field_is_rejected() {
        let text = r#"{"id":"m","license":"x","window":1,"max_eager_tools":1,"self_search":true,"extra":1}"#;
        assert!(serde_json::from_str::<ModelProfile>(text).is_err());
    }
}
