//! A picture of the desk, for looking at a change without sitting at the
//! window: `--shot FILE` saves one as a BMP and closes the desk.

use std::io::{self, Write};
use std::path::PathBuf;

use eframe::egui::{ColorImage, Context, ViewportCommand};

#[derive(Debug)]
pub struct Shot {
    to: PathBuf,
    /// The desk's clock time to take it at.
    at: f64,
    asked: bool,
}

impl Shot {
    pub fn new(to: PathBuf, at: f64) -> Self {
        Self {
            to,
            at,
            asked: false,
        }
    }

    /// Asks for the picture once it is time. It is saved when it comes, and
    /// the window closes.
    pub fn step(&mut self, ctx: &Context, now: f64) {
        ctx.request_repaint();
        if self.asked || now < self.at {
            return;
        }
        self.asked = true;
        let (to, window) = (self.to.clone(), ctx.clone());
        ctx.request_screenshot(move |image| {
            if let Err(error) = std::fs::File::create(&to).and_then(|file| bmp(&image, file)) {
                eprintln!("june-desk: {}: {error}", to.display());
            }
            window.send_viewport_cmd(ViewportCommand::Close);
        });
    }
}

/// Writes `image` as an uncompressed 32-bit bitmap, its rows from the top.
fn bmp(image: &ColorImage, mut to: impl Write) -> io::Result<()> {
    const HEAD: u32 = 54;
    let [width, height] = image.resolution().map(|side| side as i32);
    let bytes = 4 * image.pixels().len() as u32;
    let mut file = Vec::with_capacity((HEAD + bytes) as usize);
    file.extend(b"BM");
    for word in [HEAD + bytes, 0, HEAD, 40] {
        file.extend(word.to_le_bytes());
    }
    file.extend(width.to_le_bytes());
    file.extend((-height).to_le_bytes());
    file.extend([1, 0, 32, 0]);
    for word in [0, bytes, 0, 0, 0, 0] {
        file.extend(u32::to_le_bytes(word));
    }
    for pixel in image.pixels() {
        file.extend([pixel.b(), pixel.g(), pixel.r(), 255]);
    }
    to.write_all(&file)
}
