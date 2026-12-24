//! What can answer the person: each provider, where it runs, what it says of
//! the words it gets, and its models with their prices.

use serde_json::Value;

/// The local provider June helps to get; any other shows once it runs.
const SUGGESTED: &str = "ollama";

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

/// Whether a provider can answer now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ready,
    /// It does not run on this computer.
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
        let mut models = infos.iter().flat_map(models);
        let note = models.find_map(|model| {
            let price = &model["price"];
            let (checked, note) = (price["checked"].as_str()?, price["note"].as_str()?);
            Some(format!(
                "Prices are in US dollars for a million tokens, in and out, checked on {checked}. {note}"
            ))
        });
        Self { list, note }
    }
}

fn offer(info: &Value) -> Option<Offer> {
    let route = &info["route"];
    let text = |key: &str| route[key].as_str().unwrap_or_default().to_owned();
    // Unknown is said as the graver of the two.
    let away = route["leavesDevice"].as_bool().unwrap_or(true);
    let state = match (info["ready"].as_bool(), away) {
        (Some(true), _) => State::Ready,
        (_, true) => State::NoKey,
        (_, false) => State::Silent,
    };
    let suggested = || info["suggested"].as_array().into_iter().flatten();
    let offer = Offer {
        route: text("id"),
        name: text("name"),
        away,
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
                let size = known["size"].as_u64()?.div_ceil(100_000_000);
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
