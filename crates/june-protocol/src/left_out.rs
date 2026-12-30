use serde::{Deserialize, Serialize};

/// How many earlier exchanges of a conversation a task does not read. The
/// start of a task and the label of a message both say so.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default)]
pub struct LeftOut {
    /// Those that ran under another route, key or profile.
    pub withheld: u64,
    /// The oldest ones, where all of them are more than the model can read.
    pub shortened: u64,
    /// Whether June reads a summary in place of the shortened ones.
    pub summed: bool,
}

impl LeftOut {
    /// What a client says of it to a person who was told `before`. That the
    /// conversation is shortened is said again only when more is left out.
    pub fn words(self, before: Self) -> Option<String> {
        let withheld = match self.withheld {
            0 => None,
            1 => Some("1 earlier exchange used another route or key, so June leaves it out".into()),
            n => Some(format!(
                "{n} earlier exchanges used another route or key, so June leaves them out"
            )),
        };
        let long = match self.summed {
            true => {
                "This conversation is longer than this model can read, so June goes by a short summary of"
            }
            false => "This conversation is longer than this model can read, so June leaves out",
        };
        let shortened = match self.shortened {
            n if n == before.shortened => None,
            0 => None,
            1 => Some(format!("{long} its oldest exchange")),
            n => Some(format!("{long} its {n} oldest exchanges")),
        };
        match (withheld, shortened) {
            (Some(one), Some(other)) => Some(format!("{one}. {other}")),
            (one, other) => one.or(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shortened_conversation_is_told_when_more_goes_and_not_each_time() {
        let left = |withheld, shortened| LeftOut {
            withheld,
            shortened,
            summed: false,
        };
        let none = LeftOut::default();
        assert_eq!(none.words(none), None);
        let told = left(0, 4).words(none).unwrap();
        assert!(told.ends_with("June leaves out its 4 oldest exchanges"));
        let summed = LeftOut {
            summed: true,
            ..left(0, 4)
        };
        let told = summed.words(none).unwrap();
        assert!(told.ends_with("June goes by a short summary of its 4 oldest exchanges"));
        assert_eq!(left(0, 4).words(left(0, 4)), None);
        assert!(left(0, 7).words(left(0, 4)).is_some());
        assert_eq!(none.words(left(0, 4)), None);
        let both = left(1, 1).words(none).unwrap();
        assert!(both.starts_with("1 earlier exchange used another route"));
        assert!(both.ends_with(". This conversation is longer than this model can read, so June leaves out its oldest exchange"));
    }

    #[test]
    fn an_answer_without_the_counts_says_nothing_is_left_out() {
        let read: LeftOut = serde_json::from_str(r#"{"thread":"t"}"#).unwrap();
        assert_eq!(read, LeftOut::default());
    }
}
