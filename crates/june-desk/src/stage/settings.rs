//! The settings, in place of the conversation: every choice of the person's
//! in one column, under tabs that lead to its parts. The short ones come first,
//! for the list of models is long; the models do when none answers yet or the
//! person asked for them.

use eframe::egui::{Event, Pos2, Rect, ScrollArea, Stroke, Ui, UiBuilder};
use june_screen::colours::Colours;
use june_screen::models::Fetch;
use june_screen::page::{Detail, Length};
use june_screen::palette::Family;

use super::Stage;
use crate::ink::{self, Button, GAP, On, PAD, Weight};
use crate::link::background::Runs;
use crate::talk::{Change, Choice, Model, Models};
use crate::turn::Act;

const CLOSED_WINDOW: &str = "With this window closed";
const RUNS_ON: &str = "June runs in the background, from login to logout.";
const OLDER: &str =
    "June runs in the background, and is still the one from before the last update.";
const STOPS: &str = "June stops when you close this window. In the background it runs from login to logout and keeps the time of your reminders.";
const STEPS: &str = "How much of June's work shows";
const DETAILS: &str = "Little shows the words alone. Some adds each thought and tool, folded; All unfolds them. What fails, waits for you or can be undone always shows.";
const ANSWERS: &str = "How long June's answers are";
const LENGTHS: &str =
    "You can also say it: \"answer shorter from now on\". It holds in every conversation.";
const COLOURS: &str = "Colours";
const FAMILIES: &str = "White or charcoal as the computer is, or one that stays. By the hour is ceramic from 6, smoked amber from 18 and observatory from 22 to 6.";
const MOVES: &str = "Movement";
const MOVING: &str =
    "June's eye breathes and looks about. Held still, it changes only with what June does.";
const KNOWS: &str = "Getting to know you";
const NOTES: &str = "June notes what you tell of yourself, on this computer only, and shows you each note. The notes are files in the folder me; health, money, faith, politics and sexuality are left out.";
const NOTES_NOTHING: &str = "June notes nothing about you, and answers without the notes it has. They stay in the folder me until you delete them.";
const CALENDAR: &str = "Your computer's calendar";
const CALENDAR_ON: &str = "The bar shows the appointments of the next seven days beside your reminders. June only reads them. They stay on this computer, and no model sees them.";
const CALENDAR_OFF: &str = "The bar can show your appointments beside your reminders. June would only read them, and macOS asks you first.";
const WEB: &str = "Searching the web";
const WEB_ON: &str = "Say \"search the web for\" and what you want to know. June shows you the exact words first, and sends them to Wikipedia and Marginalia only after your yes. Nothing else you said goes with them.";
const WEB_OFF: &str = "June searches nothing. Switched on, it could ask Wikipedia and Marginalia, an open search engine, and would show you the exact words each time before they go.";
const PROGRAMS: &str = "Other programs";
const LETS_IN: &str = "Another AI program on this computer may use June's tools: it reads and saves your notes, habits and reminders as June does. What it reads may leave this computer. A sign shows while one is in.";
const LETS_NONE: &str = "No other program gets in. Open the door to let another AI program on this computer use June's tools, through the command june mcp.";
const SKILLS: &str = "Your skills, and June in one file";
const CARRY: &str = "Switch skills on, or take them and June's settings to another computer.";

/// A part of the list, which its tab leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Background,
    Models,
    Answers,
    Look,
    Person,
    Tools,
}

impl Part {
    /// Its tab, and the line above it in the list.
    fn words(self) -> (&'static str, &'static str) {
        match self {
            Part::Background => ("Background", "BACKGROUND"),
            Part::Models => ("Models", "MODELS"),
            Part::Answers => ("Answers", "ANSWERS"),
            Part::Look => ("Look", "LOOK"),
            Part::Person => ("About you", "ABOUT YOU"),
            Part::Tools => ("Skills and tools", "SKILLS AND TOOLS"),
        }
    }
}

/// What the person asks for in the settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Ask {
    Choose(Model),
    /// Make the change to a key that the drawer holds.
    ChangeKey,
    OpenOllama,
    /// Have Ollama fetch this model.
    Fetch(String),
    StopFetch,
    /// Run in the background, or no longer.
    Background(bool),
    /// Show this much of its work.
    Show(Detail),
    /// Give answers of this length.
    Answer(Length),
    /// Wear these colours.
    Wear(Colours),
    /// Hold still, or move.
    HoldStill(bool),
    /// Get to know the person, or no longer.
    Know(bool),
    /// Show the computer's own calendar, or no longer.
    ShowCalendar(bool),
    /// Let June ask to search the web, or no longer.
    Search(bool),
    /// Let other programs in, or no longer.
    LetIn(bool),
    /// Look at the program they named, add what June saw, or remove one.
    LookAtTool,
    AddTool,
    RemoveTool(String),
    ForgetYes(String),
    /// Open the skills and the June file.
    Carry,
    /// They came back to the window, and may have changed what runs.
    Look,
}

/// How June stands while the settings are open.
pub(super) struct Now {
    /// The model that answers at present.
    pub choice: Option<Choice>,
    /// Whether another can be chosen.
    pub can: bool,
    /// Whether Ollama starts.
    pub opening: bool,
    /// The model that Ollama fetches, or could not.
    pub fetching: Option<Fetch>,
    /// How June stands in the background, and whether that can change.
    pub background: Option<(Runs, bool)>,
    pub detail: Detail,
    pub answers: Length,
    pub colours: Colours,
    pub still: bool,
    /// Whether June gets to know the person.
    pub knows: bool,
    /// Whether the bar shows the computer's own calendar.
    pub calendar: bool,
    /// Whether June may ask to search the web.
    pub searches: bool,
    /// Whether June lets other programs in.
    pub lets_in: bool,
}

/// What shows beside the offers, and what the person asks there.
pub(super) struct Shown<'a> {
    pub now: Option<&'a Choice>,
    /// Whether a model or a key can change now.
    pub can: bool,
    pub opening: bool,
    pub fetching: Option<&'a Fetch>,
    pub change: &'a mut Option<(String, Change)>,
    /// The provider whose key changes.
    pub changing: Option<&'a str>,
    pub said: Option<&'a (String, String)>,
    pub asked: Option<Ask>,
}

impl Stage {
    /// Draws the settings in `at`, the part of the tile that the
    /// conversation leaves to them.
    pub(super) fn settings(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        models: &mut Models,
        now: &Now,
    ) -> Option<Ask> {
        // The held changes are out of view meanwhile.
        self.seen.clear();
        let mut ui = ui.new_child(UiBuilder::new().max_rect(at));
        ui.set_clip_rect(at.intersect(ui.clip_rect()));
        let back = |event: &Event| matches!(event, Event::WindowFocused(true));
        let look = ui.input(|input| input.events.iter().any(back));
        let mut shown = Shown {
            now: now.choice.as_ref(),
            can: now.can && models.changing.is_none(),
            opening: now.opening,
            fetching: now.fetching.as_ref(),
            change: &mut models.change,
            changing: models.changing.as_deref(),
            said: models.said.as_ref(),
            asked: look.then_some(Ask::Look),
        };
        let (read, tools) = (models.read.as_ref(), &mut models.tools);
        let models_first = models.first || now.choice.is_none();
        let mut parts = vec![Part::Answers, Part::Look, Part::Person, Part::Tools];
        parts.insert(if models_first { 0 } else { parts.len() }, Part::Models);
        if now.background.is_some() {
            parts.insert(0, Part::Background);
        }
        let to = self.tabs(&mut ui, at, &parts);
        let mut area = ScrollArea::vertical()
            .id_salt("settings")
            .auto_shrink(false);
        if let Some(to) = to {
            area = area.vertical_scroll_offset(to);
        }
        let mut tops = Vec::new();
        let scrolled = area.show_viewport(&mut ui, |ui, viewport| {
            let origin = ui.min_rect().min;
            let (left, width) = ink::column(origin.x, origin.x + ui.available_width());
            let mut top = Pos2::new(left, origin.y);
            for &part in &parts {
                tops.push((part, top.y - origin.y));
                top.y += PAD.y;
                self.say(
                    ui,
                    part.words().1,
                    self.look.label(On::Tile),
                    &mut top,
                    width,
                );
                let asked = &mut shown.asked;
                match part {
                    Part::Background => self.background(ui, now, asked, &mut top, width),
                    Part::Models => self.offers(ui, read, &mut shown, &mut top, width),
                    Part::Answers => {
                        self.steps(ui, now.detail, asked, &mut top, width);
                        self.answers(ui, now.answers, asked, &mut top, width);
                    }
                    Part::Look => self.looks(ui, now, asked, &mut top, width),
                    Part::Person => {
                        self.knows(ui, now.knows, asked, &mut top, width);
                        self.calendar(ui, now.calendar, asked, &mut top, width);
                    }
                    Part::Tools => {
                        self.carry_way(ui, asked, &mut top, width);
                        self.web(ui, now.searches, asked, &mut top, width);
                        self.tools(ui, tools, asked, &mut top, width);
                        self.programs(ui, now.lets_in, asked, &mut top, width);
                    }
                }
            }
            // Its tab brings the last part to the top too, however short it is.
            let last = tops.last().map_or(0.0, |(_, top)| origin.y + top);
            ui.expand_to_include_y((top.y + PAD.y).max(last + viewport.height()));
        });
        self.parts = tops;
        self.read_to = scrolled.state.clamped_offset().y;
        shown.asked
    }

    /// A tab for each of the `parts`, over the list and in sight wherever it
    /// stands; the one of the part at its top is filled. Leaves `ui` the room
    /// under them. Returns how far down the list the one pressed leads.
    fn tabs(&self, ui: &mut Ui, at: Rect, parts: &[Part]) -> Option<f32> {
        let (left, width) = ink::column(at.min.x, at.max.x);
        let mut top = Pos2::new(left, at.min.y + PAD.y);
        // The list as it stood last: a part counts from a little above it.
        let here = self.parts.iter().rev();
        let here = here.filter(|(_, top)| *top <= self.read_to + PAD.y);
        let here = here.map(|(part, _)| *part).next().unwrap_or(parts[0]);
        let each: Vec<(&str, Part)> = parts.iter().map(|part| (part.words().0, *part)).collect();
        let pressed = ui.push_id("tabs", |ui| self.one_of(ui, &each, here, &mut top, width));
        let line = Stroke::new(1.0, self.look.faint[On::Tile as usize].gamma_multiply(0.5));
        ui.painter().hline(left..=left + width, top.y, line);
        *ui = ui.new_child(UiBuilder::new().max_rect(at.with_min_y(top.y + 1.0)));
        ui.set_clip_rect(at.with_min_y(top.y + 1.0).intersect(ui.clip_rect()));
        let part = pressed.inner?;
        let to = self.parts.iter().find(|(one, _)| *one == part)?;
        Some(to.1)
    }

    /// The way to the skills and the June file.
    fn carry_way(&self, ui: &Ui, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        self.say(ui, SKILLS, self.look.body(On::Tile), top, width);
        self.say(ui, CARRY, self.look.aside(), top, width);
        let words = "Skills and the June file";
        let carry = Button::new(ui, &self.look, On::Tile, Weight::Outlined, words);
        if carry.show(ui, ui.scope_id().with("carry"), *top) {
            *asked = Some(Ask::Carry);
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// Whether June goes on with the window closed, and the switch for it.
    fn background(&self, ui: &Ui, now: &Now, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        let Some((runs, can)) = now.background else {
            return;
        };
        let on = runs != Runs::Off;
        let (says, word) = match runs {
            Runs::On => (RUNS_ON, "Stop running in the background"),
            Runs::Older => (OLDER, "Stop running in the background"),
            Runs::Off => (STOPS, Act::RunInBackground.words()),
        };
        self.say(ui, CLOSED_WINDOW, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let weight = if can { Weight::Outlined } else { Weight::Off };
        if runs == Runs::Older {
            let words = Act::StartAgain.words();
            let again = Button::new(ui, &self.look, On::Tile, weight, words);
            if again.show(ui, ui.scope_id().with("start again"), *top) {
                *asked = Some(Ask::Background(true));
            }
            top.y += Button::HEIGHT + GAP;
        }
        let switch = Button::new(ui, &self.look, On::Tile, weight, word);
        if switch.show(ui, ui.scope_id().with("background"), *top) {
            *asked = Some(Ask::Background(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// Whether June gets to know the person, and the switch for it.
    fn knows(&self, ui: &Ui, on: bool, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        let (says, words) = match on {
            true => (NOTES, "Stop getting to know me"),
            false => (NOTES_NOTHING, "Get to know me"),
        };
        self.say(ui, KNOWS, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let switch = Button::new(ui, &self.look, On::Tile, Weight::Outlined, words);
        if switch.show(ui, ui.scope_id().with("knows"), *top) {
            *asked = Some(Ask::Know(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// Whether the bar shows the computer's own calendar, and the switch for
    /// it.
    fn calendar(&self, ui: &Ui, on: bool, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        let (says, words) = match on {
            true => (CALENDAR_ON, "Stop showing my calendar"),
            false => (CALENDAR_OFF, "Show my calendar"),
        };
        self.say(ui, CALENDAR, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let switch = Button::new(ui, &self.look, On::Tile, Weight::Outlined, words);
        if switch.show(ui, ui.scope_id().with("calendar"), *top) {
            *asked = Some(Ask::ShowCalendar(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// Whether June may ask to search the web, and the switch for it.
    fn web(&self, ui: &Ui, on: bool, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        let (says, words) = match on {
            true => (WEB_ON, "Stop searching the web"),
            false => (WEB_OFF, "Let June search the web"),
        };
        self.say(ui, WEB, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let switch = Button::new(ui, &self.look, On::Tile, Weight::Outlined, words);
        if switch.show(ui, ui.scope_id().with("web"), *top) {
            *asked = Some(Ask::Search(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// Whether June lets other programs in, and the switch for it.
    fn programs(&self, ui: &Ui, on: bool, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        let (says, words, weight) = match on {
            true => (LETS_IN, "Close the door", Weight::Ends),
            false => (LETS_NONE, "Open the door", Weight::Outlined),
        };
        self.say(ui, PROGRAMS, self.look.body(On::Tile), top, width);
        self.say(ui, says, self.look.aside(), top, width);
        let switch = Button::new(ui, &self.look, On::Tile, weight, words);
        if switch.show(ui, ui.scope_id().with("programs"), *top) {
            *asked = Some(Ask::LetIn(!on));
        }
        top.y += Button::HEIGHT + GAP;
    }

    /// How much of its work June shows, one button for each choice.
    fn steps(&self, ui: &Ui, now: Detail, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        self.say(ui, STEPS, self.look.body(On::Tile), top, width);
        self.say(ui, DETAILS, self.look.aside(), top, width);
        let each = Detail::EACH.map(|detail| match detail {
            Detail::Little => ("Little", detail),
            Detail::Some => ("Some", detail),
            Detail::All => ("All", detail),
        });
        if let Some(detail) = self.one_of(ui, &each, now, top, width) {
            *asked = Some(Ask::Show(detail));
        }
    }

    /// How long June's answers are, one button for each choice.
    fn answers(&self, ui: &Ui, now: Length, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        self.say(ui, ANSWERS, self.look.body(On::Tile), top, width);
        self.say(ui, LENGTHS, self.look.aside(), top, width);
        let each = Length::EACH.map(|length| match length {
            Length::Short => ("Short", length),
            Length::Normal => ("Usual", length),
            Length::Long => ("Long", length),
        });
        if let Some(length) = self.one_of(ui, &each, now, top, width) {
            *asked = Some(Ask::Answer(length));
        }
    }

    /// The window's colours and whether it moves, one button for each choice.
    fn looks(&self, ui: &Ui, now: &Now, asked: &mut Option<Ask>, top: &mut Pos2, width: f32) {
        self.say(ui, COLOURS, self.look.body(On::Tile), top, width);
        self.say(ui, FAMILIES, self.look.aside(), top, width);
        let each = Colours::EACH.map(|colours| {
            let words = match colours {
                Colours::Computer => "As the computer",
                Colours::Always(Family::White) => "White",
                Colours::Always(Family::Charcoal) => "Charcoal",
                Colours::Always(Family::Ceramic) => "Ceramic",
                Colours::Always(Family::SmokedAmber) => "Smoked amber",
                Colours::Always(Family::Observatory) => "Observatory",
                Colours::Hours => "By the hour",
            };
            (words, colours)
        });
        if let Some(colours) = self.one_of(ui, &each, now.colours, top, width) {
            *asked = Some(Ask::Wear(colours));
        }
        self.say(ui, MOVES, self.look.body(On::Tile), top, width);
        self.say(ui, MOVING, self.look.aside(), top, width);
        let each = [("Moving", false), ("Still", true)];
        if let Some(still) = self.one_of(ui, &each, now.still, top, width) {
            *asked = Some(Ask::HoldStill(still));
        }
    }

    /// Rows of buttons, the one that holds filled, and the one pressed.
    fn one_of<T: Copy + PartialEq>(
        &self,
        ui: &Ui,
        each: &[(&str, T)],
        now: T,
        top: &mut Pos2,
        width: f32,
    ) -> Option<T> {
        let mut pressed = None;
        let mut at = *top;
        for &(words, one) in each {
            let weight = match one == now {
                true => Weight::Filled,
                false => Weight::Outlined,
            };
            let button = Button::new(ui, &self.look, On::Tile, weight, words);
            let wide = button.size().x;
            if at.x + wide > top.x + width {
                at = Pos2::new(top.x, at.y + Button::HEIGHT + GAP);
            }
            if button.show(ui, ui.scope_id().with(words), at) {
                pressed = Some(one);
            }
            at.x += wide + GAP;
        }
        top.y = at.y + Button::HEIGHT + GAP;
        pressed
    }
}
