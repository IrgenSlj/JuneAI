//! What June asks of the person while it lacks something, and the message it
//! keeps meanwhile.

use june_protocol::Cue;
use june_screen::page::{self, Shows};

use serde_json::json;

use super::{Change, Choice, Drawer, Phase, Talk, Told, check};
use crate::link::http;
use crate::turn::{Act, Turn};

const NEEDS_MODEL: &str = "I need a model to answer you: one that runs on this computer, or one at a provider where you have a key.";
const OPENING: &str = "I am opening Ollama. This can take a moment.";
/// Said of a kept message. The window holds it, so June does not call it
/// saved.
const KEPT: &str = "Your message waits here: you need not type it again.";

/// A message that no model answered because June lacked something.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    pub text: String,
    /// The model the person sent it to.
    pub choice: Choice,
    /// The conversation shows it already.
    pub shown: bool,
}

impl Talk {
    /// Whether June cannot answer now for want of something.
    pub fn is_stopped(&self) -> bool {
        matches!(
            self.phase,
            Phase::Stuck(_) | Phase::Waits(..) | Phase::NeedsModel
        )
    }

    /// Whether what stops June may be repaired outside the window, so that it
    /// looks again when the person comes back. The settings look by
    /// themselves.
    pub(crate) fn looks_on_return(&self) -> bool {
        matches!(self.phase, Phase::Stuck(_) | Phase::Waits(..))
    }

    /// What June says it needs, in its own words.
    pub fn turn(&self) -> Option<Turn> {
        let again = |act: Option<Act>| act.into_iter().chain([Act::LookAgain]).collect();
        // It looks for one that runs by itself.
        let open = || vec![Act::OpenOllama, Act::ChooseModel];
        let (mut words, acts) = match &self.phase {
            Phase::NeedsFolder(folder) => {
                let words = format!(
                    "I keep our conversations and my notes in one folder on this computer: {folder}"
                );
                (words, vec![Act::UseFolder])
            }
            Phase::NeedsModel if let Some(coming) = self.coming() => {
                let act = self.drawer.is_none().then_some(Act::ChooseModel);
                (coming, act.into_iter().collect())
            }
            Phase::NeedsModel => {
                let act = match self.models() {
                    Some(_) => Act::LookAgain,
                    None => Act::ChooseModel,
                };
                (NEEDS_MODEL.to_owned(), vec![act])
            }
            Phase::Stuck(why) => (why.clone(), again(None)),
            Phase::Waits(..) if self.opening => (OPENING.to_owned(), Vec::new()),
            Phase::Waits(_, why) if self.offer == Some(Act::OpenOllama) => (why.clone(), open()),
            Phase::Waits(_, why) => (why.clone(), again(self.offer)),
            Phase::Ready(_) => {
                let limits = self.limits.clone().filter(|_| !self.told_limits);
                let limits = limits.map(|words| Turn {
                    words,
                    acts: again(self.offer),
                });
                return limits.or_else(|| self.background_turn());
            }
            Phase::Opening => return None,
        };
        if self.kept.is_some() {
            words = format!("{words} {KEPT}");
        }
        Some(Turn { words, acts })
    }

    /// Whether June's turn follows the words of the conversation. With none
    /// yet, or with a drawer in their place, it stands at the foot.
    pub fn turn_joins(&self) -> bool {
        self.drawer.is_none() && !self.conversation.items().is_empty()
    }

    /// The message June keeps and the conversation does not show.
    pub fn kept(&self) -> Option<&str> {
        let kept = self.kept.as_ref().filter(|kept| !kept.shown);
        kept.map(|kept| &kept.text[..])
    }

    /// Does what the person pressed under June's turn.
    pub fn act(&mut self, act: Act) {
        match act {
            Act::UseFolder => {
                if let Phase::NeedsFolder(folder) = self.phase.clone() {
                    self.use_folder(&folder);
                }
            }
            Act::ChooseModel => self.open_models(),
            Act::AddKey => {
                self.open_models();
                if let Phase::Waits(model, _) = &self.phase
                    && let Some(Drawer::Settings(models)) = &mut self.drawer
                {
                    let typed = Change::Keep(String::new());
                    models.change = Some((model.choice.route.clone(), typed));
                }
            }
            Act::OpenOllama => self.open_ollama(),
            Act::RunInBackground | Act::StartAgain => self.switch_background(true),
            Act::CloseFolders => self.close_folders(),
            Act::LookAgain if self.phase == Phase::NeedsModel => self.look_again(),
            Act::LookAgain if self.is_stopped() => self.open(),
            Act::LookAgain => self.check(),
        }
    }

    /// Has June let no other account into its folders, and looks again.
    fn close_folders(&mut self) {
        let Phase::Ready(model) = self.phase.clone() else {
            return;
        };
        self.line.run(Told::Failed, move |at, tell| {
            http::call(at, "/api/vault/close", Some(&json!({})))?;
            tell(Told::Checked(check(at, model)?));
            Ok(())
        });
    }

    /// Has June start Ollama, and looks once it answers. Nothing but the
    /// person's press comes here.
    pub(crate) fn open_ollama(&mut self) {
        if std::mem::replace(&mut self.opening, true) {
            return;
        }
        self.note = None;
        let opened = |why| Told::Opened(Some(why));
        self.line.run(opened, |at, tell| {
            http::call(at, "/api/providers/ollama/open", Some(&json!({})))?;
            tell(Told::Opened(None));
            Ok(())
        });
    }

    /// Whether Ollama starts now.
    pub(crate) fn is_opening(&self) -> bool {
        self.opening
    }

    pub(super) fn opened(&mut self, why_not: Option<String>) {
        self.opening = false;
        if why_not.is_some() {
            self.note = why_not;
            return;
        }
        self.look_again();
        if self.looks_on_return() {
            // A look that began before Ollama ran tells nothing now.
            self.looking = false;
            self.open();
        }
    }

    /// Keeps the message of the task that just failed, if nothing came of
    /// it: with a word or a tool's work there, asking again is the person's
    /// to say.
    pub(super) fn keep_unanswered(&mut self) {
        let Phase::Ready(model) = &self.phase else {
            return;
        };
        let failed = matches!(self.conversation.cue(), Some(Cue::Error { .. }));
        if self.kept.is_some() || !self.begun || !failed {
            return;
        }
        if let Some(Shows::You(text)) = page::blocks(&self.conversation)
            .last()
            .map(|block| &block.shows)
        {
            self.kept = Some(Kept {
                text: (*text).to_owned(),
                choice: model.choice.clone(),
                shown: true,
            });
        }
    }

    /// Sends the kept message once June can answer again. It goes by itself
    /// only to the model the person sent it to; for another it comes back to
    /// the field, where they see who will read it.
    pub(super) fn answer_kept(&mut self) {
        let Phase::Ready(model) = &self.phase else {
            return;
        };
        let Some(kept) = self.kept.take() else { return };
        if kept.choice == model.choice && !self.is_sending() {
            self.hand_over(kept.text, kept.shown);
        } else {
            self.give_back(kept.text);
        }
    }

    /// Puts words back in the field, before what was written since.
    pub(super) fn give_back(&mut self, text: String) {
        let since = std::mem::replace(&mut self.draft, text);
        if !since.trim().is_empty() {
            self.draft = format!("{}\n{since}", self.draft);
        }
    }
}
