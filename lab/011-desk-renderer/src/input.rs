//! The single-line field's editing state. Kept free of winit so it can be
//! tested: the event loop only forwards characters and named keys here.

#[derive(Default)]
pub struct LineEdit {
    text: String,
    preedit: String,
}

impl LineEdit {
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Text being composed by an IME or dead key; shown but not yet committed.
    pub fn preedit(&self) -> &str {
        &self.preedit
    }

    pub fn insert(&mut self, s: &str) {
        self.preedit.clear();
        self.text.extend(s.chars().filter(|c| !c.is_control()));
    }

    pub fn set_preedit(&mut self, s: &str) {
        self.preedit = s.chars().filter(|c| !c.is_control()).collect();
    }

    pub fn backspace(&mut self) {
        if self.preedit.is_empty() {
            self.text.pop();
        }
    }

    /// Enter submits; the spike just clears the field.
    pub fn enter(&mut self) -> String {
        self.preedit.clear();
        std::mem::take(&mut self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_edits_and_clears() {
        let mut l = LineEdit::default();
        l.insert("ab\n");
        l.insert("\u{e9}");
        assert_eq!(l.text(), "ab\u{e9}");
        l.backspace();
        assert_eq!(l.text(), "ab");
        assert_eq!(l.enter(), "ab");
        assert_eq!(l.text(), "");
    }

    #[test]
    fn preedit_is_replaced_by_commit() {
        let mut l = LineEdit::default();
        l.set_preedit("\u{b4}");
        l.backspace();
        assert_eq!(l.preedit(), "\u{b4}");
        l.insert("\u{e9}");
        assert_eq!(l.preedit(), "");
        assert_eq!(l.text(), "\u{e9}");
    }
}
