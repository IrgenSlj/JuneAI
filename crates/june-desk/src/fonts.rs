//! The desk's typefaces, read from the ones that come with the system: no
//! font is in this repository until the owner's font review. On macOS they
//! are PT Sans and PT Mono, under an open licence. A character they lack is
//! looked for in the system's larger fonts, each read only when asked for.

use std::sync::{Arc, OnceLock};

use eframe::egui::{
    Context, FallbackRequest, FontData, FontDefinitions, FontFamily, FontInsert, FontProvider,
};

/// A font file and the face to use of it.
type Face = (&'static str, u32);

const TEXT: &[Face] = &[
    ("/System/Library/Fonts/Supplemental/PTSans.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/google-noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", 0),
    ("C:\\Windows\\Fonts\\segoeui.ttf", 0),
];

/// The name of the heavy face's family.
pub(crate) const BOLD: &str = "bold";

const HEAVY: &[Face] = &[
    ("/System/Library/Fonts/Supplemental/PTSans.ttc", 7),
    ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
    ("/usr/share/fonts/google-noto/NotoSans-Bold.ttf", 0),
    ("/usr/share/fonts/noto/NotoSans-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 0),
    ("C:\\Windows\\Fonts\\segoeuib.ttf", 0),
];

const MONO: &[Face] = &[
    ("/System/Library/Fonts/Supplemental/PTMono.ttc", 1),
    ("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf", 0),
    ("/usr/share/fonts/google-noto/NotoSansMono-Regular.ttf", 0),
    ("/usr/share/fonts/noto/NotoSansMono-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSansMono.ttf", 0),
    ("C:\\Windows\\Fonts\\consola.ttf", 0),
];

/// Where a character the faces above lack may be, small files first.
const MORE: &[Face] = &[
    ("/System/Library/Fonts/Apple Symbols.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 0),
    ("C:\\Windows\\Fonts\\seguisym.ttf", 0),
    ("C:\\Windows\\Fonts\\msyh.ttc", 0),
    ("C:\\Windows\\Fonts\\malgun.ttf", 0),
];

/// Gives `ctx` the system's faces. A system with none of them still draws:
/// a box stands for each character.
pub fn install(ctx: &Context) {
    let mut fonts = FontDefinitions::empty();
    let families = [
        (FontFamily::Proportional, TEXT),
        (FontFamily::Monospace, MONO),
        // Without a heavy face its words are drawn in the plain one.
        (FontFamily::Name(BOLD.into()), &[HEAVY, TEXT].concat()),
    ];
    for (family, faces) in families {
        let names = fonts.families.entry(family).or_default();
        if let Some((name, data)) = faces.iter().find_map(read) {
            names.push(name.clone());
            fonts.font_data.insert(name, Arc::new(data));
        }
    }
    ctx.set_fonts(fonts);
    for face in MORE {
        ctx.add_font_provider(Arc::new(More::new(face)));
    }
}

fn read(face: &Face) -> Option<(String, FontData)> {
    let &(path, index) = face;
    let bytes = std::fs::read(path).ok()?;
    let data = FontData::from_blob(Arc::new(bytes), index);
    Some((format!("{path}#{index}"), data))
}

/// One larger font, read at the first character that needs it.
struct More {
    face: &'static Face,
    font: OnceLock<Option<(String, FontData)>>,
}

impl More {
    fn new(face: &'static Face) -> Self {
        Self {
            face,
            font: OnceLock::new(),
        }
    }
}

impl FontProvider for More {
    fn font_for(&self, _: &FallbackRequest<'_>) -> Option<FontInsert> {
        let font = self.font.get_or_init(|| read(self.face)).as_ref();
        font.map(|(name, data)| FontInsert::new(name, data.clone(), Vec::new()))
    }
}
