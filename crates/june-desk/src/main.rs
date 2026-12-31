//! `june-desk`: opens the desk on the person's last conversation, and starts
//! June's daemon if none runs. [`USAGE`] tells the rest.

use june_desk::app::{Desk, Opens, Options};
use june_desk::link::daemon::{Daemon, serve};
use june_desk::replay::Replay;
use june_desk::shot::{Deed, Shot};
use june_desk::talk::Choice;
use june_protocol::{Endpoint, plainly};
use june_screen::iris::Hues;
use june_screen::palette::Family;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Instant, SystemTime};

const USAGE: &str = "usage: june-desk [RECORDING] [--route ROUTE --model MODEL] [--family white|charcoal|day|evening|night] [--spectrum] [--reduce-motion] [--stats] [--shot FILE] [--at SECONDS] [--size WIDTHxHEIGHT] [--press NAME] [--type WORDS]\n       june-desk --version\n\n--route and --model pick the model that answers.\nA RECORDING is a protocol v1 stream to play instead of a live conversation, one cue a beat.\n--family keeps one set of colours, by day and by night; --spectrum gives the iris the design file's hues.\n--shot saves a picture after --at seconds, by default one, without opening a window, and prints what stands there. --press a control by its name and --type words first, in turn, as often as needed.";

fn main() -> ExitCode {
    let started = Instant::now();
    match run(started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("june-desk: {}", plainly(&message));
            ExitCode::FAILURE
        }
    }
}

fn run(started: Instant) -> Result<(), String> {
    let mut recording = None;
    let mut options = Options {
        family: None,
        hues: Hues::Warm,
        reduce_motion: false,
        clock: SystemTime::now,
        seed: 1,
        stats: None,
    };
    let (mut shot, mut at) = (None, 1.0);
    let (mut size, mut deeds) = ([1200.0, 720.0], VecDeque::new());
    let (mut route, mut model) = (None, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "-V" | "--version" => {
                println!("june-desk {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--stats" => options.stats = Some(started),
            "--reduce-motion" => options.reduce_motion = true,
            "--spectrum" => options.hues = Hues::Spectrum,
            "--shot" => shot = Some(args.next().ok_or("--shot needs a file")?),
            "--at" => {
                let seconds = args.next().and_then(|s| s.parse().ok());
                at = seconds.ok_or("--at needs a number of seconds")?;
            }
            "--size" => {
                let given = args.next().unwrap_or_default();
                let sides = given.split_once('x').map(|(w, h)| (w.parse(), h.parse()));
                let Some((Ok(wide), Ok(tall))) = sides else {
                    return Err("--size needs WIDTHxHEIGHT".into());
                };
                size = [wide, tall];
            }
            "--press" => deeds.push_back(Deed::Press(args.next().ok_or("--press needs a name")?)),
            "--type" => deeds.push_back(Deed::Type(args.next().ok_or("--type needs words")?)),
            "--route" => route = Some(args.next().ok_or("--route needs a name")?),
            "--model" => model = Some(args.next().ok_or("--model needs a name")?),
            "--family" => {
                options.family = Some(match args.next().as_deref() {
                    Some("white") => Family::White,
                    Some("charcoal") => Family::Charcoal,
                    Some("day") => Family::Ceramic,
                    Some("evening") => Family::SmokedAmber,
                    Some("night") => Family::Observatory,
                    _ => return Err("--family takes white, charcoal, day, evening or night".into()),
                })
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => recording = Some(arg),
        }
    }
    let asked = match (route, model) {
        (Some(route), Some(model)) => Some(Choice { route, model }),
        (None, None) => None,
        _ => return Err("--route and --model go together".into()),
    };
    let opens = match recording {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
            Opens::Recording(Replay::parse(&text).map_err(|e| e.to_string())?)
        }
        None => Opens::Live(Box::new(daemon()?), asked),
    };
    if let Some(to) = shot {
        let shot = Shot {
            to: to.into(),
            at,
            size: size.into(),
            deeds,
        };
        return shot.take(opens, options);
    }
    let native = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("June")
            // An empty one leaves the Mac app its own.
            .with_icon(eframe::egui::IconData::default())
            .with_inner_size(size)
            .with_min_inner_size([720.0, 450.0]),
        ..Default::default()
    };
    eframe::run_native(
        "June",
        native,
        Box::new(move |cc| Ok(Box::new(Desk::new(cc, opens, options)))),
    )
    .map_err(|e| e.to_string())
}

/// June's daemon for this person, from the `june` beside this program or, if
/// there is none, the one on the path.
fn daemon() -> Result<Daemon, String> {
    let home = std::env::home_dir().ok_or("no home folder")?;
    let config = Endpoint::default_dir(&home);
    let name = format!("june{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe().map(|desk| desk.with_file_name(&name));
    let june = beside
        .ok()
        .filter(|june| june.is_file())
        .unwrap_or_else(|| PathBuf::from(name));
    let june = serve(&june, &config);
    Ok(Daemon::new(config, june))
}
