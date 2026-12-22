//! `june-desk [RECORDING] [--family day|evening|night] [--spectrum]
//! [--reduce-motion] [--stats] [--shot FILE] [--at SECONDS]`: opens the desk
//! and plays a protocol v1 recording, one cue a beat. With no recording the
//! eye idles. The iris is warm unless `--spectrum` gives it the design
//! file's hues. `--shot` saves a picture of the desk after `--at` seconds,
//! by default one, and closes it.

use june_desk::app::{Desk, Options};
use june_desk::replay::Replay;
use june_desk::shot::Shot;
use june_screen::iris::Hues;
use june_screen::palette::Family;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let started = Instant::now();
    match run(started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("june-desk: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(started: Instant) -> Result<(), String> {
    let mut recording = None;
    let mut options = Options {
        family: Family::Ceramic,
        hues: Hues::Warm,
        reduce_motion: false,
        seed: 1,
        stats: None,
        shot: None,
    };
    let (mut shot, mut at) = (None, 1.0);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stats" => options.stats = Some(started),
            "--reduce-motion" => options.reduce_motion = true,
            "--spectrum" => options.hues = Hues::Spectrum,
            "--shot" => shot = Some(args.next().ok_or("--shot needs a file")?),
            "--at" => {
                let seconds = args.next().and_then(|s| s.parse().ok());
                at = seconds.ok_or("--at needs a number of seconds")?;
            }
            "--family" => {
                options.family = match args.next().as_deref() {
                    Some("day") => Family::Ceramic,
                    Some("evening") => Family::SmokedAmber,
                    Some("night") => Family::Observatory,
                    _ => return Err("--family takes day, evening or night".into()),
                }
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => recording = Some(arg),
        }
    }
    options.shot = shot.map(|file| Shot::new(file.into(), at));
    let text = match &recording {
        Some(path) => std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?,
        None => String::new(),
    };
    let replay = Replay::parse(&text).map_err(|e| e.to_string())?;
    let native = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("June")
            .with_inner_size([1200.0, 720.0])
            .with_min_inner_size([720.0, 450.0]),
        ..Default::default()
    };
    eframe::run_native(
        "June",
        native,
        Box::new(move |cc| Ok(Box::new(Desk::new(cc, replay, options)))),
    )
    .map_err(|e| e.to_string())
}
