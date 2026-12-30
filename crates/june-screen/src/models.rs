//! What can answer the person: each provider, where it runs, what it says of
//! the words it gets, and its models with their prices.

use serde_json::Value;

/// The local provider June helps to get; any other shows once it runs.
const SUGGESTED: &str = "ollama";
/// A tenth of a gigabyte.
const TENTH: u64 = 100_000_000;

/// What the drawer shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offers {
    /// Those on this computer first.
    pub list: Vec<Offer>,
    /// How to read the prices, if any show.
    pub note: Option<String>,
}

/// One provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    pub route: String,
    pub name: String,
    /// Its models run outside this computer.
    pub away: bool,
    /// June asks it with the person's key.
    pub needs_key: bool,
    /// The server its requests go to.
    pub host: String,
    /// What it does with the words it gets.
    pub note: String,
    pub state: State,
    /// It is silent, and a press can start it.
    pub can_open: bool,
    /// Where the person gets a key for it.
    pub key_page: Option<String>,
    pub models: Vec<Model>,
    /// Free ones that suit this computer and are not on it, the best first.
    pub suggested: Vec<Suggested>,
}

/// A model June can recommend from her own tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suggested {
    pub id: String,
    /// What there is to download, and why June offers it.
    pub words: String,
}

/// A model that June has fetched for the person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    pub model: String,
    /// How much of it is here.
    pub words: String,
    pub stands: Stands,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stands {
    /// It is on its way.
    Comes,
    There,
    /// It is not, for this reason.
    Failed(String),
}

impl Fetch {
    /// One the person just pressed for.
    pub fn begun(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            words: "It begins".to_owned(),
            stands: Stands::Comes,
        }
    }

    /// Reads what the daemon tells; nothing if it fetched no model.
    pub fn read(told: &Value) -> Option<Self> {
        let (here, size) = (told["here"].as_u64()?, told["size"].as_u64()?);
        let mut fetch = Self::begun(told["model"].as_str()?);
        if let Some(why) = told["failed"].as_str() {
            fetch.stands = Stands::Failed(why.to_owned());
        } else if told["there"] == true {
            fetch.stands = Stands::There;
        }
        // What is here is never said larger than it is.
        let (here, size) = (here / TENTH, size.div_ceil(TENTH));
        if here > 0 {
            let of = |tenths: u64| format!("{}.{}", tenths / 10, tenths % 10);
            fetch.words = format!("{} of {} GB", of(here), of(size));
        }
        Some(fetch)
    }
}

/// Whether a provider can answer now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ready,
    /// What runs it on this computer, or hands it on from here, does not run.
    Silent,
    NoKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub id: String,
    /// Its price, or why June recommends it.
    pub words: Option<String>,
}

impl Offers {
    /// Reads the daemon's list of providers. One that has nothing to offer
    /// the person is left out.
    pub fn read(infos: &Value) -> Self {
        let infos = infos.as_array().map_or(&[][..], Vec::as_slice);
        let mut list: Vec<Offer> = infos.iter().filter_map(offer).collect();
        list.sort_by_key(|offer| offer.away);
        let prices = infos.iter().flat_map(models).map(|model| &model["price"]);
        let checked =
            prices.filter_map(|price| Some((price["checked"].as_str()?, price["note"].as_str()?)));
        // The day that holds for all of them is the oldest.
        let note = checked.min().map(|(checked, note)| {
            format!(
                "Prices are in US dollars for a million tokens, in and out, checked on {checked}. {note}"
            )
        });
        Self { list, note }
    }
}

fn offer(info: &Value) -> Option<Offer> {
    let route = &info["route"];
    let text = |key: &str| route[key].as_str().unwrap_or_default().to_owned();
    // Unknown is said as the graver of the two.
    let away = route["leavesDevice"].as_bool().unwrap_or(true);
    let needs_key = away && info["needsKey"] != false;
    let state = match (info["ready"].as_bool(), away) {
        (Some(true), _) => State::Ready,
        (_, true) if needs_key => State::NoKey,
        (_, true) => State::Silent,
        (_, false) => State::Silent,
    };
    let suggested = || info["suggested"].as_array().into_iter().flatten();
    let offer = Offer {
        route: text("id"),
        name: text("name"),
        away,
        needs_key,
        host: text("host"),
        note: text("dataNote"),
        state,
        can_open: info["canOpen"] == true,
        key_page: route["keyPage"].as_str().map(str::to_owned),
        models: models(info)
            .filter_map(|model| {
                let known = suggested().find(|known| known["id"] == model["id"]);
                let why = || Some(known?["why"].as_str()?.to_owned());
                Some(Model {
                    id: model["id"].as_str()?.to_owned(),
                    words: price(&model["price"]).or_else(why),
                })
            })
            .collect(),
        // While it does not run, nobody knows what is there.
        suggested: suggested()
            .filter(|known| state == State::Ready && !models(info).any(|m| m["id"] == known["id"]))
            .filter_map(|known| {
                let size = known["size"].as_u64()?.div_ceil(TENTH);
                let why = known["why"].as_str()?;
                Some(Suggested {
                    id: known["id"].as_str()?.to_owned(),
                    words: format!("{}.{} GB · {why}", size / 10, size % 10),
                })
            })
            .collect(),
    };
    let shows = match (away, state) {
        // June asks no remote model whose price it does not know.
        (true, _) => !offer.models.is_empty(),
        (false, State::Ready) => true,
        (false, _) => offer.route == SUGGESTED,
    };
    shows.then_some(offer)
}

fn models(info: &Value) -> impl Iterator<Item = &Value> {
    info["models"].as_array().into_iter().flatten()
}

fn price(price: &Value) -> Option<String> {
    let (input, output) = (price["input"].as_u64()?, price["output"].as_u64()?);
    let long = match price["longAbove"].is_null() {
        true => "",
        false => ", more for long texts",
    };
    Some(format!(
        "{} in · {} out{long}",
        dollars(input),
        dollars(output)
    ))
}

/// Millionths of a dollar as dollars, with cents if it has any and as many
/// places more as it needs.
fn dollars(micros: u64) -> String {
    let (whole, part) = (micros / 1_000_000, micros % 1_000_000);
    if part == 0 {
        return format!("${whole}");
    }
    let places = format!("{part:06}");
    let places = places.trim_end_matches('0');
    format!("${whole}.{places:0<2}")
}
