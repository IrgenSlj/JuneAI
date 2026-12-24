//! The drawer for June in one file: making a `.june` file, opening one, and
//! the person's skills.

use eframe::egui::{Id, Pos2, Rect, ScrollArea, Ui, UiBuilder};

use super::Stage;
use crate::ink::{self, Button, GAP, On, PAD, Weight};
use crate::talk::{Carry, Looked, Mine, Wish};

const TAKE: &str = "Take June with you";
const HOLDS: &str = "One file with June's settings and your skills, for another computer, a backup or a friend. It is not locked: whoever has it can read it. It holds no keys, conversations or notes.";
const OPEN: &str = "Open a .june file";
const DROP: &str =
    "Drag it onto this window, or look for it in your downloads. June shows what is in it first.";
const NONE_FOUND: &str = "There is no .june file in your downloads.";
const SKILLS: &str = "Your skills";
const NO_SKILLS: &str = "You have none yet. Each is a folder in June's folder, under skills.";
const LATER: &str = "A skill is a text that tells June how to do something. June does not use your own ones in a conversation yet.";
const STEERS: &str =
    "A skill steers June, so it arrives switched off. Read it before you switch it on.";
const ALL_HERE: &str = "Everything in it is here already.";

/// Where the next thing goes: down a column, and along a row of buttons.
struct Pen {
    top: Pos2,
    width: f32,
    across: f32,
    id: Id,
    busy: bool,
}

impl Stage {
    /// Draws the drawer in `at`, the part of the tile that the conversation
    /// leaves to it. With `undo` the last file opened can be taken back.
    pub(super) fn carry(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        carry: &mut Carry,
        undo: bool,
    ) -> Option<Wish> {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let area = ScrollArea::vertical().id_salt("carry").auto_shrink(false);
        area.show(&mut ui, |ui| {
            let origin = ui.min_rect().min;
            let (left, width) = ink::column(origin.x, origin.x + ui.available_width());
            let mut pen = Pen {
                top: Pos2::new(left, origin.y + 2.0 * PAD.y),
                width,
                across: 0.0,
                id: ui.scope_id(),
                busy: carry.busy,
            };
            let wish = self.carried(ui, &mut pen, carry, undo);
            ui.expand_to_include_y(pen.top.y + PAD.y);
            wish
        })
        .inner
    }

    fn carried(&self, ui: &Ui, pen: &mut Pen, carry: &mut Carry, undo: bool) -> Option<Wish> {
        let mut wish = None;
        if let Some(said) = &carry.said {
            self.head(ui, pen, said);
        }
        let shows = carry.made.is_some() && cfg!(target_os = "macos");
        if shows && self.press(ui, pen, Weight::Outlined, "Show it", "show") {
            wish = Some(Wish::Show);
        }
        if undo && self.press(ui, pen, Weight::Outlined, "Undo", "undo") {
            wish = Some(Wish::TakeBack);
        }
        self.end_row(pen);
        if let Some(looked) = &mut carry.looked {
            return self.looked(ui, pen, looked, &mut carry.reads).or(wish);
        }
        self.head(ui, pen, TAKE);
        self.aside(ui, pen, HOLDS);
        let mine = match &carry.mine {
            None => return wish,
            Some(Err(why)) => {
                self.aside(ui, pen, why);
                return wish;
            }
            Some(Ok(mine)) => mine,
        };
        let with = &mut carry.with;
        self.choice(ui, pen, &mut with.setup, ["Settings: in", "Settings: out"]);
        self.choice(ui, pen, &mut with.skills, ["Skills: in", "Skills: out"]);
        self.end_row(pen);
        if with.setup && !mine.settings.is_empty() {
            let settings = format!("Settings: {}.", mine.settings.join("; "));
            self.aside(ui, pen, &settings);
        }
        if with.skills && !mine.skills.is_empty() {
            let names: Vec<_> = mine.skills.iter().map(|skill| &skill.name[..]).collect();
            self.aside(ui, pen, &format!("Skills: {}.", names.join(", ")));
        }
        let weight = if with.any() {
            Weight::Filled
        } else {
            Weight::Off
        };
        if self.press(ui, pen, weight, "Make the file", "make") {
            wish = Some(Wish::Make);
        }
        self.end_row(pen);
        pen.top.y += GAP;

        self.head(ui, pen, OPEN);
        self.aside(ui, pen, DROP);
        match &carry.found {
            None => {
                if self.press(ui, pen, Weight::Outlined, "Look in downloads", "find") {
                    wish = Some(Wish::Find);
                }
            }
            Some(found) if found.is_empty() => self.aside(ui, pen, NONE_FOUND),
            Some(found) => {
                for file in found {
                    let name = file.file_name().unwrap_or_default().to_string_lossy();
                    if self.press(ui, pen, Weight::Outlined, &name, ("file", &name)) {
                        wish = Some(Wish::LookInto(file.clone()));
                    }
                }
            }
        }
        self.end_row(pen);
        pen.top.y += GAP;
        self.skills(ui, pen, mine, &mut carry.reads).or(wish)
    }

    /// What is in a file, and what opening it does.
    fn looked(
        &self,
        ui: &Ui,
        pen: &mut Pen,
        looked: &mut Looked,
        reads: &mut Option<String>,
    ) -> Option<Wish> {
        self.head(ui, pen, &format!("In {}", looked.name));
        let has_settings = !looked.new.is_empty() || !looked.differ.is_empty();
        if has_settings {
            let with = &mut looked.with.setup;
            self.choice(ui, pen, with, ["Settings: in", "Settings: out"]);
            if looked.with.setup && !looked.differ.is_empty() {
                let words = ["Where they differ: the file's", "Where they differ: mine"];
                self.choice(ui, pen, &mut looked.over, words);
            }
            self.end_row(pen);
        }
        for (list, words) in [
            (&looked.new, "New here"),
            (&looked.differ, "Set otherwise here"),
            (&looked.same, "Here already"),
        ] {
            if !list.is_empty() {
                self.aside(ui, pen, &format!("{words}: {}.", list.join("; ")));
            }
        }
        if !looked.skills.is_empty() {
            let with = &mut looked.with.skills;
            self.choice(ui, pen, with, ["Skills: in", "Skills: out"]);
            self.end_row(pen);
            self.aside(ui, pen, STEERS);
            for (name, text) in &looked.skills {
                self.read(ui, pen, name, text, reads);
                self.end_row(pen);
            }
        }
        let parts = looked.with;
        let brings = parts.setup && (!looked.new.is_empty() || looked.over)
            || parts.skills && !looked.skills.is_empty();
        let mut wish = None;
        if !has_settings && looked.skills.is_empty() {
            self.aside(ui, pen, ALL_HERE);
        } else {
            let weight = if brings { Weight::Filled } else { Weight::Off };
            if self.press(ui, pen, weight, "Open it", "open") {
                wish = Some(Wish::Open);
            }
        }
        if self.press(ui, pen, Weight::Outlined, "Put it away", "leave") {
            wish = Some(Wish::Leave);
        }
        self.end_row(pen);
        wish
    }

    /// The person's skills. One can be switched on where its text shows.
    fn skills(
        &self,
        ui: &Ui,
        pen: &mut Pen,
        mine: &Mine,
        reads: &mut Option<String>,
    ) -> Option<Wish> {
        self.head(ui, pen, SKILLS);
        self.aside(
            ui,
            pen,
            if mine.skills.is_empty() {
                NO_SKILLS
            } else {
                LATER
            },
        );
        let mut wish = None;
        for skill in &mine.skills {
            let key = format!("{}/{}", if skill.on { "on" } else { "off" }, skill.name);
            let state = if skill.on { "on" } else { "off" };
            self.head(ui, pen, &format!("{} · {state}", skill.name));
            let is_read = reads.as_ref() == Some(&key);
            if is_read {
                self.aside(ui, pen, &skill.text);
            }
            let words = if is_read { "Close" } else { "Read it" };
            if self.press(ui, pen, Weight::Outlined, words, ("read", &key)) {
                *reads = (!is_read).then(|| key.clone());
            }
            let (words, can) = match skill.on {
                true => ("Switch off", true),
                false => ("Switch on", is_read),
            };
            if can && !skill.own && self.press(ui, pen, Weight::Outlined, words, ("switch", &key)) {
                wish = Some(Wish::Switch(skill.name.clone(), !skill.on));
            }
            self.end_row(pen);
        }
        wish
    }

    /// A text that shows at a press, under its name.
    fn read(&self, ui: &Ui, pen: &mut Pen, name: &str, text: &str, reads: &mut Option<String>) {
        let is_read = reads.as_deref() == Some(name);
        let words = match is_read {
            true => format!("Close {name}"),
            false => format!("Read {name}"),
        };
        if self.press(ui, pen, Weight::Outlined, &words, ("read", name)) {
            *reads = (!is_read).then(|| name.to_owned());
        }
        if is_read {
            self.end_row(pen);
            self.aside(ui, pen, text);
        }
    }

    fn head(&self, ui: &Ui, pen: &mut Pen, words: &str) {
        self.say(ui, words, self.look.body(On::Tile), &mut pen.top, pen.width);
    }

    fn aside(&self, ui: &Ui, pen: &mut Pen, words: &str) {
        self.say(ui, words, self.look.aside(), &mut pen.top, pen.width);
    }

    /// A button in the row at the pen; true when it is pressed.
    fn press(
        &self,
        ui: &Ui,
        pen: &mut Pen,
        weight: Weight,
        words: &str,
        id: impl std::hash::Hash + std::fmt::Debug,
    ) -> bool {
        let weight = if pen.busy { Weight::Off } else { weight };
        let button = Button::within(ui, &self.look, On::Tile, weight, words, pen.width);
        let wide = button.size().x;
        if pen.across > 0.0 && pen.across + wide > pen.width {
            self.end_row(pen);
        }
        let at = Pos2::new(pen.top.x + pen.across, pen.top.y);
        pen.across += wide + GAP;
        button.show(ui, pen.id.with(id), at)
    }

    /// A button that says how `on` is, and turns it.
    fn choice(&self, ui: &Ui, pen: &mut Pen, on: &mut bool, words: [&str; 2]) {
        let words = if *on { words[0] } else { words[1] };
        if self.press(ui, pen, Weight::Outlined, words, ("choice", words)) {
            *on = !*on;
        }
    }

    fn end_row(&self, pen: &mut Pen) {
        if pen.across > 0.0 {
            pen.across = 0.0;
            pen.top.y += Button::HEIGHT + GAP;
        }
    }
}
