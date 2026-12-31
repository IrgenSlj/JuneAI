//! The conversation on the stage: one tile that holds a column of blocks,
//! the newest at the bottom, with the line that says what June is doing.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use eframe::egui::text::{LayoutJob, TextFormat, TextWrapping};
use eframe::egui::{
    self, Color32, Context, Galley, Label, Pos2, Rect, Role, ScrollArea, Sense, Shadow, Stroke,
    StrokeKind, Ui, UiBuilder, Vec2, WidgetInfo,
};
use june_protocol::{ItemId, ItemStatus, OutboxId};
use june_screen::Conversation;
use june_screen::colour::Rgb;
use june_screen::page::{self, Block, Detail, Shows, Tool, ToolState};
use june_screen::palette::Family;
use serde_json::Value;

use self::held::Changing;
use self::settings::{Ask, Now};
use crate::ink::{self, CARD_RADIUS, GAP, Look, On, PAD, SMALL_LINE, colour, lay_out};
use crate::reply;
use crate::talk::{Drawer, Phase, Talk, Undo};
use crate::turn::{Act, Card, Turn};

mod carry;
mod cover;
mod day;
mod held;
mod keys;
mod models;
mod receipts;
mod settings;
mod tools;

/// The tile's corner, from the design file.
const TILE_RADIUS: u8 = 14;
/// The space a tool's or a thought's mark takes before its words.
const MARK: f32 = 16.0;
/// The words that take back what June saved.
const UNDO: &str = "Undo";
/// The rows of a folded result or thought.
const FOLDED: usize = 3;
/// The blocks shown at first, and added by each step back.
const STEP: usize = 200;
/// Seconds after which the line for what June is doing counts them.
const COUNT_FROM: f64 = 3.0;
/// Seconds a held change is in view before it takes an answer: it may come
/// under a pointer that was on its way to something else.
const LOOK_FIRST: f64 = 0.5;

/// How one conversation is shown: what is unfolded and how far back it goes.
#[derive(Debug)]
pub struct Stage {
    look: Look,
    /// Whether the held changes have buttons: a recording takes no answer.
    asks: bool,
    /// When each held change came into view.
    seen: HashMap<OutboxId, f64>,
    /// How much of June's work shows, and what the person has folded or
    /// unfolded since that was set.
    detail: Detail,
    turned: HashSet<ItemId>,
    heights: HashMap<ItemId, Height>,
    shown: usize,
    /// How far down the column the tile begins, in points, and how much is
    /// about to be added above that.
    offset: f32,
    added: f32,
    /// The line for what June is doing, and since when.
    doing: Option<(String, f64)>,
    /// How far each undo is that the person pressed.
    undone: HashMap<ItemId, Undo>,
    /// The held change whose words the person is changing.
    changing: Option<Changing>,
    /// Where each part of the settings began when they were last drawn, and
    /// how far down the person had read.
    parts: Vec<(settings::Part, f32)>,
    read_to: f32,
    /// The same for the page of the day.
    day_parts: Vec<(june_screen::day::Part, f32)>,
}

/// The person's word on a held change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub outbox: OutboxId,
    pub approved: bool,
    /// The call's arguments, when the person changed them first.
    pub changed: Option<Value>,
}

/// What the person pressed in the conversation.
enum Pressed {
    Decision(Decision),
    Act(Act),
    /// Take back what the call saved.
    Undo(ItemId, Value),
}

/// The message June keeps, if it is not in the conversation, and June's turn.
type Last<'a> = Option<(Option<&'a str>, &'a Turn)>;

/// A block's height, and what it was measured for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Height {
    of: Print,
    points: f32,
}

/// What a block's height depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Print {
    width: f32,
    text: usize,
    more: usize,
    open: bool,
}

/// A block laid out in its column.
struct Laid {
    card: Rect,
    fill: Option<Rgb>,
    edge: Option<Color32>,
    mark: Option<(Pos2, Color32)>,
    texts: Vec<(Pos2, Arc<Galley>)>,
    /// Behind code.
    plates: Vec<Rect>,
    /// A press here unfolds the block or folds it again.
    folds: bool,
    /// Where a press takes back what the call saved.
    undo: Option<Rect>,
}

impl Stage {
    pub fn new(family: Family) -> Self {
        Self {
            look: Look::new(family),
            asks: false,
            seen: HashMap::new(),
            detail: Detail::default(),
            turned: HashSet::new(),
            heights: HashMap::new(),
            shown: STEP,
            offset: 0.0,
            added: 0.0,
            doing: None,
            undone: HashMap::new(),
            changing: None,
            parts: Vec::new(),
            read_to: 0.0,
            day_parts: Vec::new(),
        }
    }

    /// Draws in the colours of `family` from now on.
    pub fn wear(&mut self, family: Family) {
        self.look = Look::new(family);
    }

    /// Draws what `talk` shows above its foot, in `at`, and does what the
    /// person asks there: a drawer, or the conversation.
    pub fn live(&mut self, ui: &mut Ui, at: Rect, talk: &mut Talk) {
        let now = Now {
            choice: match talk.phase() {
                Phase::Ready(model) => Some(model.choice.clone()),
                _ => None,
            },
            can: talk.can_choose(),
            opening: talk.is_opening(),
            fetching: talk.fetching().cloned(),
            background: talk.background(),
            detail: talk.detail(),
            answers: talk.answers(),
            colours: talk.colours(),
            still: talk.is_still(),
            knows: talk.knows(),
            calendar: talk.shows_calendar(),
            searches: talk.searches(),
            lets_in: talk.lets_in(),
        };
        let files: Vec<PathBuf> = ui.input(|input| {
            let files = input.raw.dropped_files.iter();
            files.map(|file| file.path().to_owned()).collect()
        });
        talk.dropped(&files);
        let undo = talk.can_take_back_file();
        let behind = talk.behind();
        if let Some(page) = talk.day_page() {
            let (part, asked) = self.day(ui, at, page, talk.day(), talk.day_failed());
            talk.stands_at(part);
            if let Some(act) = asked {
                talk.act_on_day(act);
            }
            return;
        }
        match talk.drawer_mut() {
            Some(Drawer::Settings(models)) => match self.settings(ui, at, models, &now) {
                Some(Ask::Choose(model)) => talk.choose(model),
                Some(Ask::ChangeKey) => talk.change_key(),
                Some(Ask::OpenOllama) => talk.open_ollama(),
                Some(Ask::Fetch(model)) => talk.fetch(&model),
                Some(Ask::StopFetch) => talk.stop_fetch(),
                Some(Ask::Look) => talk.look_again(),
                Some(Ask::Background(on)) => talk.switch_background(on),
                Some(Ask::Show(detail)) => talk.show(detail),
                Some(Ask::Answer(length)) => talk.answer(length),
                Some(Ask::Wear(colours)) => talk.wear(colours),
                Some(Ask::HoldStill(on)) => talk.hold_still(on),
                Some(Ask::Know(on)) => talk.get_to_know(on),
                Some(Ask::ShowCalendar(on)) => talk.show_calendar(on),
                Some(Ask::Search(on)) => talk.let_search(on),
                Some(Ask::LetIn(on)) => talk.let_in(on),
                Some(Ask::LookAtTool) => talk.look_at_new_tool(),
                Some(Ask::AddTool) => talk.add_tool(),
                Some(Ask::RemoveTool(name)) => talk.remove_tool(&name),
                Some(Ask::ForgetYes(name)) => talk.ask_again(&name),
                Some(Ask::Carry) => talk.open_carry(),
                None => {}
            },
            Some(Drawer::Receipts(receipts)) => {
                if self.receipts(ui, at, receipts) {
                    talk.open_cover();
                }
            }
            Some(Drawer::Cover(cover)) => self.cover(ui, at, cover, behind.as_ref()),
            Some(Drawer::Carry(carry)) => {
                if let Some(wish) = self.carry(ui, at, carry, undo) {
                    talk.wish(wish);
                }
            }
            // Drawn above.
            Some(Drawer::Day(_)) => {}
            None => {
                self.asks = true;
                self.undone.clone_from(talk.undone());
                if std::mem::replace(&mut self.detail, talk.detail()) != talk.detail() {
                    self.turned.clear();
                }
                let turn = talk.turn().filter(|_| talk.turn_joins());
                let last = turn.as_ref().map(|turn| (talk.kept(), turn));
                let pressed = self.words(ui, at, talk.conversation(), talk.deciding(), last);
                match pressed {
                    Some(Pressed::Decision(decision)) => match decision.changed {
                        Some(changed) => talk.approve_as(&decision.outbox, changed),
                        None => talk.decide(&decision.outbox, decision.approved),
                    },
                    Some(Pressed::Act(act)) => talk.act(act),
                    Some(Pressed::Undo(item, undo)) => talk.take_back(&item, undo),
                    None => {}
                }
            }
        }
    }

    /// Draws `conversation` in the tile that fills `at`, to look at.
    pub fn show(&mut self, ui: &mut Ui, at: Rect, conversation: &Conversation) {
        self.tile(ui, at);
        self.words(ui, at, conversation, &BTreeSet::new(), None);
    }

    /// Draws `conversation` in `at`, a part of the tile, with buttons on the
    /// changes that wait for the person; those in `deciding` have their
    /// answer already. Returns the word given now.
    pub fn talk(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        conversation: &Conversation,
        deciding: &BTreeSet<OutboxId>,
    ) -> Option<Decision> {
        self.asks = true;
        match self.words(ui, at, conversation, deciding, None) {
            Some(Pressed::Decision(decision)) => Some(decision),
            _ => None,
        }
    }

    /// `last` is June's own turn, after the message it keeps if any.
    fn words(
        &mut self,
        ui: &mut Ui,
        at: Rect,
        conversation: &Conversation,
        deciding: &BTreeSet<OutboxId>,
        last: Last<'_>,
    ) -> Option<Pressed> {
        let inside = at.shrink2(Vec2::new(0.0, 1.0));
        let mut ui = ui.new_child(UiBuilder::new().max_rect(inside));
        ui.set_clip_rect(inside.intersect(ui.clip_rect()));
        let mut blocks = page::blocks(conversation);
        blocks.retain(|block| self.detail.shows(&block.shows));
        let doing = self.doing(ui.ctx(), conversation);
        let mut area = ScrollArea::vertical()
            .id_salt("conversation")
            .auto_shrink(false)
            .stick_to_bottom(true);
        if self.added > 0.0 {
            // The words the person was reading stay where they are.
            area = area.vertical_scroll_offset(self.offset + self.added);
            self.added = 0.0;
        }
        let shown = area.show_viewport(&mut ui, |ui, viewport| {
            self.column(ui, viewport, &blocks, deciding, doing.as_deref(), last)
        });
        self.offset = shown.state.clamped_offset().y;
        shown.inner
    }

    /// The tile that holds the conversation.
    pub fn tile(&self, ui: &Ui, at: Rect) {
        let shadow = Shadow {
            offset: [0, 3],
            blur: 10,
            spread: 0,
            color: Color32::from_black_alpha(if self.look.family.is_dark() { 115 } else { 33 }),
        };
        let painter = ui.painter();
        painter.add(shadow.as_shape(at, TILE_RADIUS));
        painter.rect_filled(at, TILE_RADIUS, colour(self.look.tile));
    }

    /// The blocks the viewport shows, and the height of them all.
    fn column(
        &mut self,
        ui: &mut Ui,
        viewport: Rect,
        blocks: &[Block<'_>],
        deciding: &BTreeSet<OutboxId>,
        doing: Option<&str>,
        last: Last<'_>,
    ) -> Option<Pressed> {
        let origin = ui.min_rect().min;
        let (left, width) = ink::column(origin.x, origin.x + ui.available_width());
        let mut pressed = None;
        let earlier = blocks.len().saturating_sub(self.shown);
        let mut y = PAD.y + GAP;
        if earlier > 0 {
            y += self.earlier(ui, Pos2::new(left, origin.y + y), width, &blocks[..earlier]) + GAP;
        }
        for block in &blocks[earlier..] {
            let height = self.height(ui, block, width);
            if y <= viewport.max.y && y + height >= viewport.min.y {
                let open = self.is_open(block.id);
                let laid = self.lay(ui, block.id, &block.shows, width, open);
                let to = Vec2::new(left, origin.y + y);
                let card = laid.card.translate(to);
                let undo = laid.undo.map(|undo| undo.translate(to));
                self.paint(ui, block.id, laid, to);
                if let (Some(at), Shows::Tool(tool)) = (undo, &block.shows) {
                    // After the line, which folds at a press elsewhere.
                    let link =
                        ui.interact(at, ui.scope_id().with((&block.id.0, UNDO)), Sense::click());
                    link.widget_info(|| WidgetInfo::labeled(Role::Button, true, UNDO));
                    if link
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        let undo = tool.undo.cloned();
                        pressed = undo.map(|undo| Pressed::Undo(block.id.clone(), undo));
                    }
                }
                if let Shows::Held {
                    outbox, arguments, ..
                } = &block.shows
                    && self.asks
                {
                    let is_decided = deciding.contains(*outbox);
                    let decided = self.ask(ui, card, (outbox, *arguments), is_decided);
                    pressed = decided.map(Pressed::Decision).or(pressed);
                }
            }
            y += height + GAP;
        }
        if let Some(doing) = doing {
            let galley = lay_out(ui, doing, self.look.small(On::Tile), width, usize::MAX);
            let at = Pos2::new(left + MARK, origin.y + y);
            ui.painter().circle_filled(mark_at(at), 3.5, self.look.now);
            y += galley.size().y + GAP;
            ui.painter().galley(at, galley, self.look.faint[0]);
        }
        if let Some((kept, turn)) = last {
            if let Some(kept) = kept {
                let id = ItemId("kept".into());
                let laid = self.lay(ui, &id, &Shows::You(kept), width, false);
                let height = laid.card.height();
                self.paint(ui, &id, laid, Vec2::new(left, origin.y + y));
                y += height + GAP;
            }
            let card = Card::new(ui, &self.look, turn, width);
            let height = card.height();
            let act = card.show(ui, &self.look, Pos2::new(left, origin.y + y));
            pressed = act.map(Pressed::Act).or(pressed);
            y += height + GAP;
        }
        // From the top: the blocks painted have moved the cursor already.
        ui.expand_to_include_y(origin.y + y + PAD.y);
        pressed
    }

    /// The line for what June is doing, with its seconds once it lasts.
    fn doing(&mut self, ctx: &Context, conversation: &Conversation) -> Option<String> {
        let now = ctx.input(|i| i.time);
        let Some(line) = page::doing(conversation) else {
            self.doing = None;
            return None;
        };
        let since = match &self.doing {
            Some((before, since)) if *before == line => *since,
            _ => now,
        };
        self.doing = Some((line.clone(), since));
        let lasted = now - since;
        if !page::is_running(conversation) {
            return Some(line);
        }
        if lasted >= COUNT_FROM {
            // The eye may rest meanwhile, and then no other frame comes.
            ctx.request_repaint_after(Duration::from_secs_f64(1.0 - lasted.fract()));
            return Some(format!("{line} · {} s", lasted as u64));
        }
        ctx.request_repaint_after(Duration::from_secs_f64(COUNT_FROM - lasted));
        Some(line)
    }

    /// The step back to the earlier blocks. Returns its height.
    fn earlier(&mut self, ui: &mut Ui, at: Pos2, width: f32, before: &[Block<'_>]) -> f32 {
        let words = format!("{} earlier", before.len());
        let galley = lay_out(ui, &words, self.look.small(On::Tile), width, 1);
        let rect = Rect::from_min_size(at, galley.size());
        ui.painter().galley(at, galley, self.look.faint[0]);
        let press = ui.interact(rect, ui.scope_id().with("earlier"), Sense::click());
        press.widget_info(|| WidgetInfo::labeled(Role::Button, true, &words));
        if press
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.shown += STEP;
            let left = before.len().saturating_sub(STEP);
            self.added = before[left..]
                .iter()
                .map(|block| self.height(ui, block, width) + GAP)
                .sum();
            if left == 0 {
                self.added -= rect.height() + GAP;
            }
            ui.ctx().request_repaint();
        }
        rect.height()
    }

    /// A block's height, laid out only when it is not known.
    fn height(&mut self, ui: &Ui, block: &Block<'_>, width: f32) -> f32 {
        let print = self.print(block, width);
        if let Some(height) = self.heights.get(block.id).filter(|h| h.of == print) {
            return height.points;
        }
        let points = self
            .lay(ui, block.id, &block.shows, width, print.open)
            .card
            .height();
        self.heights
            .insert(block.id.clone(), Height { of: print, points });
        points
    }

    fn print(&self, block: &Block<'_>, width: f32) -> Print {
        let (text, more) = match &block.shows {
            Shows::You(text) | Shows::Thought(text) | Shows::Note(text) => (text.len(), 0),
            // A sign that is open at the end counts only while more may come.
            Shows::June { text, status } => (text.len(), *status as usize),
            Shows::Tool(tool) => (
                tool.answer.map_or(0, str::len),
                usize::from(tool.answer.is_some()),
            ),
            Shows::Held {
                outbox, summary, ..
            } => {
                let changing = self.is_changing(outbox).map_or(0, Changing::print);
                (summary.len(), usize::from(self.asks) + 2 * changing)
            }
        };
        Print {
            width,
            text,
            more,
            open: self.is_open(block.id),
        }
    }

    fn is_open(&self, id: &ItemId) -> bool {
        self.turned.contains(id) != (self.detail == Detail::All)
    }

    /// Lays a block out in a column `width` wide, from its top left corner.
    fn lay(&self, ui: &Ui, id: &ItemId, shows: &Shows<'_>, width: f32, open: bool) -> Laid {
        let look = &self.look;
        let rows = if open { usize::MAX } else { FOLDED };
        match shows {
            Shows::You(text) => {
                let galley = ink::yours(ui, look, text, width, usize::MAX);
                let size = galley.size() + 2.0 * PAD;
                let card = Rect::from_min_size(Pos2::new(width - size.x, 0.0), size);
                Laid {
                    fill: Some(look.you),
                    ..Laid::new(card, vec![(card.min + PAD, galley)])
                }
            }
            Shows::June { text, status } => {
                let wrap = width - 2.0 * PAD.x;
                let live = *status == ItemStatus::Streaming;
                let reply = reply::lay(ui, look, text, live, wrap);
                let mut below = PAD.y + reply.height;
                let texts = reply.texts.into_iter();
                let mut texts: Vec<_> = texts.map(|(at, words)| (at + PAD, words)).collect();
                let plates = reply.plates.iter().map(|plate| plate.translate(PAD));
                if let Some(cut) = cut(*status) {
                    let galley = lay_out(ui, cut, look.small(On::June), wrap, 1);
                    let at = Pos2::new(PAD.x, below + 4.0);
                    below = at.y + galley.size().y;
                    texts.push((at, galley));
                }
                let card = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, below + PAD.y));
                Laid {
                    fill: Some(look.june),
                    plates: plates.collect(),
                    ..Laid::new(card, texts)
                }
            }
            Shows::Thought(text) => {
                let head = lay_out(ui, "THOUGHT", look.label(On::Tile), width - MARK, 1);
                let below = head.size().y;
                let galley = lay_out(ui, text, look.aside(), width - MARK, rows);
                let height = below + galley.size().y;
                let card = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, height));
                let texts = vec![
                    (Pos2::new(MARK, 0.0), head),
                    (Pos2::new(MARK, below), galley),
                ];
                Laid {
                    folds: true,
                    ..Laid::new(card, texts)
                }
            }
            Shows::Tool(tool) => self.lay_tool(ui, id, tool, width, rows),
            Shows::Held {
                outbox, summary, ..
            } => self.lay_held(ui, outbox, summary, width),
            Shows::Note(text) => {
                let galley = lay_out(ui, text, look.small(On::Tile), width - MARK, rows);
                let card = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, galley.size().y));
                Laid {
                    folds: true,
                    ..Laid::new(card, vec![(Pos2::new(MARK, 0.0), galley)])
                }
            }
        }
    }

    /// A call on one line, its state at the end, and its result under it.
    fn lay_tool(&self, ui: &Ui, id: &ItemId, tool: &Tool<'_>, width: f32, rows: usize) -> Laid {
        let look = &self.look;
        let small = look.small(On::Tile);
        let (word, mark) = match tool.state {
            ToolState::Running => ("running", look.now),
            ToolState::Unanswered => ("no result", look.failed),
            ToolState::Done => ("done", look.done),
            ToolState::Failed => ("failed", look.failed),
            ToolState::Stopped => ("stopped", look.failed),
            ToolState::Waiting => ("waits for you", look.now),
            ToolState::Dropped => ("not done", small.color),
        };
        let undone = self.undone.get(id);
        let word = match undone {
            Some(Undo::TakenBack) => "taken back",
            Some(Undo::Left) => "changed since",
            Some(Undo::Asked) | None => word,
        };
        // What a recording saved is not there to take back.
        let undo = (tool.undo.is_some() && undone.is_none() && self.asks).then(|| {
            let link = TextFormat {
                color: look.ink[0],
                underline: Stroke::new(1.0, look.ink[0]),
                ..small.clone()
            };
            lay_out(ui, UNDO, link, width, 1)
        });
        let edge = width - undo.as_ref().map_or(0.0, |undo| undo.size().x + GAP);
        let end = match &tool.about {
            Some(about) => format!("{about} · {word}"),
            None => word.to_owned(),
        };
        let end = lay_out(ui, &end, small.clone(), width / 2.0, 1);
        let name = TextFormat {
            color: look.ink[0],
            ..small.clone()
        };
        let mut job = LayoutJob::default();
        job.append(tool.name, 0.0, name);
        job.append(&tool.asked, 10.0, small.clone());
        job.wrap = TextWrapping::truncate_at_width(edge - MARK - end.size().x - GAP);
        let head = ui.ctx().fonts_mut(|fonts| fonts.layout_job(job));
        let mut below = head.size().y;
        let mut texts = vec![
            (Pos2::new(edge - end.size().x, 0.0), end),
            (Pos2::new(MARK, 0.0), head),
        ];
        let at = undo.map(|undo| {
            let at = Rect::from_min_size(Pos2::new(edge + GAP, 0.0), undo.size());
            texts.push((at.min, undo));
            at
        });
        if let Some(answer) = tool.answer.filter(|answer| !answer.is_empty()) {
            let galley = lay_out(ui, answer, small, width - MARK, rows);
            texts.push((Pos2::new(MARK, below), Arc::clone(&galley)));
            below += galley.size().y;
        }
        let card = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, below));
        Laid {
            mark: Some((mark_at(Pos2::new(MARK, 0.0)), mark)),
            folds: true,
            undo: at,
            ..Laid::new(card, texts)
        }
    }

    fn paint(&mut self, ui: &mut Ui, id: &ItemId, laid: Laid, to: Vec2) {
        let card = laid.card.translate(to);
        if laid.folds {
            let press = ui.interact(card, ui.scope_id().with(&id.0), Sense::click());
            let words = laid.texts.last().map_or("", |(_, words)| words.text());
            press.widget_info(|| WidgetInfo::labeled(Role::Button, true, words));
            if press
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
                && !self.turned.remove(id)
            {
                self.turned.insert(id.clone());
            }
        }
        if let Some(fill) = laid.fill {
            let edge = laid
                .edge
                .map_or(Stroke::NONE, |edge| Stroke::new(1.5, edge));
            ui.painter()
                .rect(card, CARD_RADIUS, colour(fill), edge, StrokeKind::Inside);
        }
        if let Some((at, mark)) = laid.mark {
            ui.painter().circle_filled(at + to, 3.5, mark);
        }
        for plate in laid.plates {
            let fill = colour(self.look.tile);
            ui.painter()
                .rect_filled(plate.translate(to), reply::PLATE, fill);
        }
        for (at, galley) in laid.texts {
            let rect = Rect::from_min_size(at + to, galley.size());
            ui.put(rect, Label::new(galley).selectable(!laid.folds));
        }
    }
}

impl Laid {
    fn new(card: Rect, texts: Vec<(Pos2, Arc<Galley>)>) -> Self {
        Self {
            card,
            fill: None,
            edge: None,
            mark: None,
            texts,
            plates: Vec::new(),
            folds: false,
            undo: None,
        }
    }
}

/// What to say under words that did not come whole.
fn cut(status: ItemStatus) -> Option<&'static str> {
    match status {
        ItemStatus::Interrupted => Some("stopped here"),
        ItemStatus::Failed => Some("the model failed here"),
        _ => None,
    }
}

/// The centre of the mark before a small line whose words start at `at`.
fn mark_at(at: Pos2) -> Pos2 {
    at + Vec2::new(-MARK + 4.0, SMALL_LINE / 2.0)
}
