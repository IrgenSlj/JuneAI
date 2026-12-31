//! The programs the person adds to June: the list, and one that waits for
//! their word after a look.

use june_screen::tools::{Program, Review};
use serde_json::{Value, json};

use super::{Drawer, Talk, Told};
use crate::link::http;

const PATH: &str = "/api/tools";

/// What the settings hold of them.
#[derive(Default)]
pub struct Tools {
    pub added: Vec<Program>,
    /// The one the person is about to name.
    pub new: Option<New>,
    /// June looks at a program, adds one or removes one.
    pub busy: bool,
    /// What came of it, if it is not what they asked for.
    pub said: Option<String>,
}

#[derive(Default)]
pub struct New {
    pub line: String,
    pub folder: String,
    /// What June saw. The fields are put away meanwhile.
    pub review: Option<Review>,
    /// The review has been brought into sight.
    pub shown: bool,
}

/// What a call about them brought back.
pub(super) enum News {
    List(Vec<Program>),
    /// The list after an addition: the fields go.
    Added(Vec<Program>),
    Looked(Review),
    Failed(String),
}

impl Talk {
    pub(super) fn look_at_tools(&mut self) {
        self.about_tools(|at| Ok(News::List(Program::read(&http::call(at, PATH, None)?))));
    }

    /// Has June start the program the person named and tell what it can do.
    pub(crate) fn look_at_new_tool(&mut self) {
        let Some(new) = self.tools_mut().and_then(|tools| tools.new.as_ref()) else {
            return;
        };
        let asked = json!({ "line": new.line.trim(), "folder": new.folder.trim() });
        self.about_tools(move |at| {
            let told = http::call(at, &format!("{PATH}/look"), Some(&asked))?;
            Ok(News::Looked(Review::read(&asked, &told)))
        });
    }

    /// Adds what the person has read, and nothing else.
    pub(crate) fn add_tool(&mut self) {
        let new = self.tools_mut().and_then(|tools| tools.new.as_ref());
        let Some(review) = new.and_then(|new| new.review.as_ref()) else {
            return;
        };
        let adds = review.adds.clone();
        self.about_tools(move |at| {
            let list = http::call(at, &format!("{PATH}/add"), Some(&adds))?;
            Ok(News::Added(Program::read(&list)))
        });
    }

    pub(crate) fn remove_tool(&mut self, name: &str) {
        let asked: Value = json!({ "name": name });
        self.about_tools(move |at| {
            let list = http::call(at, &format!("{PATH}/remove"), Some(&asked))?;
            Ok(News::List(Program::read(&list)))
        });
    }

    /// Has June ask the person again before the program asks the internet.
    pub(crate) fn ask_again(&mut self, name: &str) {
        let asked: Value = json!({ "name": name });
        self.about_tools(move |at| {
            let list = http::call(at, &format!("{PATH}/ask-again"), Some(&asked))?;
            Ok(News::List(Program::read(&list)))
        });
    }

    fn tools_mut(&mut self) -> Option<&mut Tools> {
        match &mut self.drawer {
            Some(Drawer::Settings(models)) => Some(&mut models.tools),
            _ => None,
        }
    }

    /// One call at a time.
    fn about_tools(
        &mut self,
        call: impl FnOnce(&june_protocol::Endpoint) -> Result<News, http::CallError> + Send + 'static,
    ) {
        match self.tools_mut() {
            Some(tools) if !tools.busy => (tools.busy, tools.said) = (true, None),
            _ => return,
        }
        let failed = |why| Told::Tools(News::Failed(why));
        self.line.run(failed, move |at, tell| {
            tell(Told::Tools(call(at)?));
            Ok(())
        });
    }

    pub(super) fn hear_tools(&mut self, news: News) {
        let Some(tools) = self.tools_mut() else {
            return;
        };
        tools.busy = false;
        match news {
            News::List(added) => tools.added = added,
            News::Added(added) => (tools.added, tools.new) = (added, None),
            News::Looked(review) => {
                if let Some(new) = &mut tools.new {
                    (new.review, new.shown) = (Some(review), false);
                }
            }
            News::Failed(why) => {
                // What the person read may no longer hold.
                if let Some(new) = &mut tools.new {
                    new.review = None;
                }
                tools.said = Some(why);
            }
        }
    }
}
