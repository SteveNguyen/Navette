//! cv2.putText / cv2.getTextSize with FONT_HERSHEY_SIMPLEX, as OpenCV 5.1 does it (drawing_text.cpp): the Hershey
//! fonts are gone, FONT_HERSHEY_SIMPLEX maps to the built-in "sans" font (Rubik, variable `wght` axis, OFL licence
//! in `assets/Rubik_OFL.txt`) at size `round(100 * scale / 3.7)` px and weight 400 (thickness <= 1) or 600; the
//! line type is ignored (glyphs are always anti-aliased). Text is shaped and rasterised the way HarfBuzz 14.2.1
//! does it (`text/shape.rs`, `text/font.rs`, `text/raster.rs`) and laid out and blended as `putText_` /
//! `drawCharacter` do.
//!
//! Scope: ASCII and Latin-1 are handled as OpenCV does. Code points above U+00FF go through the same path with
//! their cmap glyph, but OpenCV's per-script segmentation, right-to-left runs and combining-mark positioning
//! (GSUB ccmp, GPOS mark/mkmk) are not ported for them; code points the font lacks become '?', as in OpenCV.

mod font;
mod raster;
mod shape;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::image::Bgr;
use font::Instance;

/// OpenCV's cvRound on a double (round half to even).
fn cv_round(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// hersheyToTruetype for FONT_HERSHEY_SIMPLEX: (pixel size, weight).
fn simplex_size_weight(scale: f64, thickness: i32) -> (i32, i32) {
    (
        cv_round(100.0 * scale / 3.7),
        if thickness <= 1 { 400 } else { 600 },
    )
}

/// A rasterised glyph as `putText_` uses it: top-down coverage plus hb-raster's pixel extents.
struct GlyphBitmap {
    w: i32,
    h: i32,
    /// hb-raster's x / y origin (pixels, y up).
    x0: i32,
    y0: i32,
    /// Top-down rows (hb-raster's rows are bottom-up; OpenCV flips them).
    buf: Vec<u8>,
}

/// `hbscale` of FontFace::Impl::setParams: the font is scaled so that the ascender is `size` px (26.6).
fn hb_scale(size: i32) -> i32 {
    let f = font::font();
    if f.ascender > 0 {
        cv_round(size as f64 * 64.0 * f.upem as f64 / f.ascender as f64)
    } else {
        size * 64
    }
}

fn rasterise(inst: &Instance, gid: u16) -> GlyphBitmap {
    let pts = inst.font.glyph_points(gid, &inst.coords);
    let mut r = raster::Raster::new();
    r.set_glyph_extents(Some(inst.glyph_extents(&pts)));
    inst.draw(&pts, &mut r);
    let img = r.render();
    let mut buf = vec![0u8; img.w * img.h];
    for y in 0..img.h {
        buf[y * img.w..(y + 1) * img.w]
            .copy_from_slice(&img.buf[(img.h - 1 - y) * img.w..(img.h - y) * img.w]);
    }
    GlyphBitmap {
        w: img.w as i32,
        h: img.h as i32,
        x0: img.x0,
        y0: img.y0,
        buf,
    }
}

/// Glyph bitmaps by (hb scale, weight, glyph id), shared across calls like OpenCV's glyph cache.
fn glyph_bitmap(inst: &Instance, scale: i32, weight: i32, gid: u16) -> Arc<GlyphBitmap> {
    type Cache = Mutex<HashMap<(i32, i32, u16), Arc<GlyphBitmap>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(g) = cache.lock().unwrap().get(&(scale, weight, gid)) {
        return g.clone();
    }
    let g = Arc::new(rasterise(inst, gid));
    let mut c = cache.lock().unwrap();
    if c.len() > 4096 {
        c.clear();
    }
    c.insert((scale, weight, gid), g.clone());
    g
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Script {
    Latin,
    Cyrillic,
    Greek,
    Common,
    Inherited,
    Unknown,
}

impl Script {
    /// The OpenType script tag HarfBuzz looks for first (None: DFLT, as for Common, Inherited and Unknown).
    fn ot_tag(self) -> Option<&'static [u8; 4]> {
        match self {
            Script::Latin => Some(b"latn"),
            Script::Cyrillic => Some(b"cyrl"),
            Script::Greek => Some(b"grek"),
            _ => None,
        }
    }
}

// hb_unicode_general_category_t values.
const CAT_CONTROL: u8 = 0;
const CAT_FORMAT: u8 = 1;
const CAT_SURROGATE: u8 = 4;
const CAT_LOWER: u8 = 5;
const CAT_MODIFIER_LETTER: u8 = 6;
const CAT_OTHER_LETTER: u8 = 7;
const CAT_UPPER: u8 = 9;
const CAT_NON_SPACING_MARK: u8 = 12;
const CAT_DECIMAL: u8 = 13;
const CAT_OTHER_NUMBER: u8 = 15;
const CAT_CONNECT_PUNCT: u8 = 16;
const CAT_DASH_PUNCT: u8 = 17;
const CAT_CLOSE_PUNCT: u8 = 18;
const CAT_FINAL_PUNCT: u8 = 19;
const CAT_INITIAL_PUNCT: u8 = 20;
const CAT_OTHER_PUNCT: u8 = 21;
const CAT_OPEN_PUNCT: u8 = 22;
const CAT_CURRENCY: u8 = 23;
const CAT_MODIFIER_SYMBOL: u8 = 24;
const CAT_MATH: u8 = 25;
const CAT_OTHER_SYMBOL: u8 = 26;
const CAT_LINE_SEPARATOR: u8 = 27;
const CAT_PARAGRAPH_SEPARATOR: u8 = 28;
const CAT_SPACE: u8 = 29;

/// Unicode general category and script (HarfBuzz's UCD) for ASCII and Latin-1; coarse beyond.
fn ucd(c: u32) -> (u8, Script) {
    let cat = match c {
        0x00..=0x1F | 0x7F..=0x9F => CAT_CONTROL,
        0x20 | 0xA0 => CAT_SPACE,
        0x24 | 0xA2..=0xA5 => CAT_CURRENCY,
        0x28 | 0x5B | 0x7B => CAT_OPEN_PUNCT,
        0x29 | 0x5D | 0x7D => CAT_CLOSE_PUNCT,
        0x2B | 0x3C..=0x3E | 0x7C | 0x7E | 0xAC | 0xB1 | 0xD7 | 0xF7 => CAT_MATH,
        0x2D => CAT_DASH_PUNCT,
        0x30..=0x39 => CAT_DECIMAL,
        0x41..=0x5A | 0xC0..=0xD6 | 0xD8..=0xDE => CAT_UPPER,
        0x61..=0x7A | 0xB5 | 0xDF..=0xF6 | 0xF8..=0xFF => CAT_LOWER,
        0x5E | 0x60 | 0xA8 | 0xAF | 0xB4 | 0xB8 => CAT_MODIFIER_SYMBOL,
        0x5F => CAT_CONNECT_PUNCT,
        0xA6 | 0xA9 | 0xAE | 0xB0 => CAT_OTHER_SYMBOL,
        0xAA | 0xBA => CAT_OTHER_LETTER,
        0xAB => CAT_INITIAL_PUNCT,
        0xBB => CAT_FINAL_PUNCT,
        0xAD => CAT_FORMAT,
        0xB2 | 0xB3 | 0xB9 | 0xBC..=0xBE => CAT_OTHER_NUMBER,
        0x21..=0x7E | 0xA1 | 0xA7 | 0xB6 | 0xB7 | 0xBF => CAT_OTHER_PUNCT,
        0x37E | 0x387 => CAT_OTHER_PUNCT,
        0x374 => CAT_MODIFIER_LETTER,
        0x375 | 0x384 | 0x385 => CAT_MODIFIER_SYMBOL,
        0x482 => CAT_OTHER_SYMBOL,
        0x483..=0x489 => CAT_NON_SPACING_MARK,
        0x100..=0x24F | 0x370..=0x3FF | 0x400..=0x4FF => CAT_LOWER,
        0x2000..=0x200A | 0x202F | 0x205F => CAT_SPACE,
        0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 => CAT_FORMAT,
        0x2010..=0x2015 => CAT_DASH_PUNCT,
        0x2018 | 0x201B | 0x201C | 0x201F | 0x2039 => CAT_INITIAL_PUNCT,
        0x2019 | 0x201D | 0x203A => CAT_FINAL_PUNCT,
        0x201A | 0x201E | 0x2045 | 0x207D | 0x208D => CAT_OPEN_PUNCT,
        0x2046 | 0x207E | 0x208E => CAT_CLOSE_PUNCT,
        0x203F | 0x2040 | 0x2054 => CAT_CONNECT_PUNCT,
        0x2028 => CAT_LINE_SEPARATOR,
        0x2029 => CAT_PARAGRAPH_SEPARATOR,
        0x2044 | 0x2052 | 0x2190..=0x2194 | 0x2200..=0x22FF => CAT_MATH,
        0x2016..=0x2027 | 0x2030..=0x205E => CAT_OTHER_PUNCT,
        0x20A0..=0x20C0 => CAT_CURRENCY,
        // Anything else (not ported): a Common symbol.
        _ => CAT_OTHER_SYMBOL,
    };
    let script = match c {
        0x41..=0x5A | 0x61..=0x7A | 0xAA | 0xBA | 0xC0..=0xD6 | 0xD8..=0xF6 | 0xF8..=0x24F => Script::Latin,
        0x370..=0x373 | 0x375..=0x37D | 0x37F..=0x383 | 0x384 | 0x386 | 0x388..=0x3E1 | 0x3F0..=0x3FF => {
            Script::Greek
        }
        0x400..=0x484 | 0x487..=0x4FF => Script::Cyrillic,
        0x485 | 0x486 => Script::Inherited,
        _ => Script::Common,
    };
    (cat, script)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dir {
    Ltr,
    Invalid,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    start: usize,
    end: usize,
    script: Script,
    dir: Dir,
}

fn c_ispunct(c: u32) -> bool {
    (0x21..=0x7E).contains(&c) && !(c as u8).is_ascii_alphanumeric()
}

fn c_isspace(c: u32) -> bool {
    matches!(c, 0x09..=0x0D | 0x20)
}

/// Steps 2 and 3 of `putText_` for one line (`chars` up to, not including, a '\n'): runs of uniform script and
/// direction. Code points the font lacks are replaced by '?' in place. `glob_dir` persists across lines.
fn segments(chars: &mut [u32], glob_dir: &mut Dir) -> Vec<Segment> {
    let f = font::font();
    let mut segs = Vec::new();
    let (mut curr_script, mut curr_dir) = (Script::Unknown, Dir::Invalid);
    let (mut segstart, mut punctstart): (usize, Option<usize>) = (0, None);
    let n = chars.len();
    for i in 0..n {
        let c = chars[i];
        let (cat, mut script) = ucd(c);
        let has_glyph = f.glyph(c) != 0;
        let mut dir = if matches!(script, Script::Latin | Script::Cyrillic | Script::Greek)
            || (CAT_SURROGATE..=CAT_CONNECT_PUNCT).contains(&cat)
            || cat == CAT_CURRENCY
        {
            Dir::Ltr
        } else {
            Dir::Invalid
        };
        let mut is_punct = dir == Dir::Invalid
            && ((c < 128 && (c_ispunct(c) || c_isspace(c)))
                || (CAT_DASH_PUNCT..=CAT_OPEN_PUNCT).contains(&cat)
                || (CAT_MODIFIER_SYMBOL..=CAT_SPACE).contains(&cat)
                || cat == CAT_FORMAT);
        // OpenCV's quote/paren hack: punctuation outside a Latin run becomes Latin.
        if is_punct
            && c < 256
            && cat != CAT_FORMAT
            && cat != CAT_SPACE
            && !c_isspace(c)
            && !matches!(curr_script, Script::Latin | Script::Cyrillic)
        {
            is_punct = false;
            script = Script::Latin;
            dir = Dir::Ltr;
        }
        if has_glyph || (cat == CAT_FORMAT && dir == Dir::Invalid) {
            if is_punct {
                punctstart.get_or_insert(i);
                continue;
            }
            let script_ok = script == curr_script
                || matches!(curr_script, Script::Unknown | Script::Common)
                || matches!(script, Script::Unknown | Script::Common | Script::Inherited);
            let dir_ok = dir == curr_dir || curr_dir == Dir::Invalid || dir == Dir::Invalid;
            if cat == CAT_SURROGATE || cat == CAT_NON_SPACING_MARK || (script_ok && dir_ok) {
                punctstart = None;
                if curr_dir == Dir::Invalid {
                    curr_dir = dir;
                }
                if matches!(curr_script, Script::Unknown | Script::Inherited) {
                    curr_script = script;
                }
                continue;
            }
        }
        if *glob_dir == Dir::Invalid {
            *glob_dir = if curr_dir != Dir::Invalid { curr_dir } else { dir };
        }
        if !has_glyph {
            chars[i] = '?' as u32;
        }
        let mut seglen = i - segstart;
        if let Some(ps) = punctstart {
            if seglen > 0 && *glob_dir != curr_dir {
                let mut k = i;
                while k > ps && f.glyph(chars[k - 1]) != 0 {
                    k -= 1;
                }
                seglen = k - segstart;
            }
        }
        if seglen > 0 {
            segs.push(Segment {
                start: segstart,
                end: segstart + seglen,
                script: curr_script,
                dir: curr_dir,
            });
        }
        segstart += seglen;
        punctstart = if punctstart.is_some() && is_punct {
            Some(segstart)
        } else {
            None
        };
        curr_script = script;
        curr_dir = dir;
    }
    if n > segstart {
        segs.push(Segment {
            start: segstart,
            end: n,
            script: curr_script,
            dir: curr_dir,
        });
    }
    if *glob_dir == Dir::Invalid {
        *glob_dir = Dir::Ltr;
    }
    // Step 3: merge neighbouring segments of the same direction and compatible scripts.
    let mergeable = |s: Script| {
        matches!(
            s,
            Script::Common | Script::Latin | Script::Cyrillic | Script::Greek
        )
    };
    let mut out: Vec<Segment> = Vec::new();
    for mut s in segs {
        if s.dir == Dir::Invalid {
            s.dir = *glob_dir;
        }
        match out.last_mut() {
            Some(prev)
                if s.dir == prev.dir
                    && (s.script == prev.script || (mergeable(s.script) && mergeable(prev.script))) =>
            {
                prev.end = s.end;
                if prev.script != s.script {
                    prev.script = Script::Common;
                }
            }
            _ => out.push(s),
        }
    }
    out
}

/// `roundFixPt(v, 6)`: 26.6 to the nearest pixel, ties to even.
fn round_fix_pt(v: i32) -> i32 {
    let v = v as i64;
    ((v + 31 + ((v >> 6) & 1)) >> 6) as i32
}

struct Layout {
    min_x: i32,
    max_x: i32,
    max_dy: i32,
    max_baseline: i32,
    pen_y: i32,
}

/// `FontRenderEngine::putText_` with PUT_TEXT_ALIGN_LEFT | PUT_TEXT_ORIGIN_TL and no wrapping. With `target`,
/// glyphs are blended into the image; `width` is the image width (`None`: no image, as getTextSize).
fn put_text_(
    mut target: Option<(&mut Bgr, [u8; 3])>,
    width: Option<i32>,
    text: &str,
    org: (i32, i32),
    size: i32,
    weight: i32,
) -> Option<Layout> {
    let x0 = org.0;
    let x1 = width.unwrap_or(i32::MAX);
    if x0 >= x1 || text.is_empty() {
        return None;
    }
    let scale = hb_scale(size);
    let inst = Instance::new(scale, weight);
    let (asc, desc, gap) = inst.h_extents();
    let linegap = if gap == 0 { asc - desc } else { gap };
    let ascent_px = cv_round(asc as f64 / 64.0);
    let linegap_px = cv_round(linegap as f64 / 64.0);

    let mut chars = utf8_to_utf32(text.as_bytes());
    let (mut pen_x, mut pen_y) = org;
    let (mut max_dy, mut max_baseline, mut min_x, mut max_x) = (0, 0, i32::MAX, i32::MIN);
    let mut prev_dy = 0;
    let mut glob_dir = Dir::Invalid;
    let mut rest = &mut chars[..];
    while !rest.is_empty() {
        let line_len = rest.iter().position(|&c| c == '\n' as u32).unwrap_or(rest.len());
        let (line, after) = rest.split_at_mut(line_len);
        let segs = segments(line, &mut glob_dir);
        let mut nextline_dy = if segs.is_empty() { prev_dy } else { 0 };
        let mut glyphs = Vec::new();
        for s in &segs {
            glyphs.extend(shape::shape(&inst, &line[s.start..s.end], s.script.ot_tag()));
        }
        rest = if after.is_empty() { after } else { &mut after[1..] };
        min_x = min_x.min(pen_x);
        max_x = max_x.max(pen_x);
        for g in &glyphs {
            let bm = glyph_bitmap(&inst, scale, weight, g.gid);
            nextline_dy = nextline_dy.max(linegap_px);
            max_dy = max_dy.max(ascent_px);
            // cached->height - (horiBearingY >> 6), horiBearingY = (y_origin + h) * 64.
            max_baseline = max_baseline.max(-bm.y0);
            let x = pen_x + ((g.x_offset + bm.x0 * 64) >> 6);
            let y = pen_y - ((g.y_offset + (bm.y0 + bm.h) * 64) >> 6);
            if let Some((img, color)) = target.as_mut() {
                draw_character(img, *color, &bm, x, y);
            }
            pen_x += round_fix_pt(g.x_advance);
            pen_y += round_fix_pt(g.y_advance);
            min_x = min_x.min(pen_x);
            max_x = max_x.max(pen_x);
        }
        if !rest.is_empty() && (pen_x != x0 || segs.is_empty()) {
            pen_x = x0;
            pen_y += nextline_dy;
            prev_dy = nextline_dy;
        }
    }
    Some(Layout {
        min_x,
        max_x,
        max_dy,
        max_baseline,
        pen_y,
    })
}

/// Step 1 of `putText_`: its own UTF-8 decoder (malformed sequences become U+FFFD).
fn utf8_to_utf32(s: &[u8]) -> Vec<u32> {
    let len = s.len();
    let cont = |b: u8| b & 0xC0 == 0x80;
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let ch = s[i] as u32;
        let code;
        if ch <= 127 {
            code = ch;
        } else if ch <= 223 && i + 1 < len && cont(s[i + 1]) {
            code = ((ch & 31) << 6) | (s[i + 1] as u32 & 63);
            i += 1;
        } else if ch <= 239 && i + 2 < len && cont(s[i + 1]) && cont(s[i + 2]) {
            code = ((ch & 15) << 12) | ((s[i + 1] as u32 & 63) << 6) | (s[i + 2] as u32 & 63);
            i += 2;
        } else if ch <= 247 && i + 3 < len && cont(s[i + 1]) && cont(s[i + 2]) && cont(s[i + 3]) {
            let v = ((ch & 15) << 18)
                | ((s[i + 1] as u32 & 63) << 12)
                | ((s[i + 2] as u32 & 63) << 6)
                | (s[i + 3] as u32 & 63);
            code = if v > 1_114_111 { 65533 } else { v };
            i += 3;
        } else {
            code = 65533;
            while i + 1 < len && cont(s[i + 1]) {
                i += 1;
            }
        }
        out.push(code);
        i += 1;
    }
    out
}

/// `drawCharacter` (3 channels, top-left origin): alpha blend with OpenCV's rounding.
fn draw_character(img: &mut Bgr, color: [u8; 3], bm: &GlyphBitmap, x0: i32, y0: i32) {
    let (cols, rows) = (img.w as i32, img.h as i32);
    if x0 >= cols || x0 + bm.w <= 0 {
        return;
    }
    for dy in 0..bm.h {
        let y = y0 + dy;
        if y < 0 || y >= rows {
            continue;
        }
        for dx in 0..bm.w {
            let x = x0 + dx;
            if x < 0 || x >= cols {
                continue;
            }
            let a = bm.buf[(dy * bm.w + dx) as usize] as u32;
            if a == 0 {
                continue;
            }
            let p = (y as usize * img.w + x as usize) * 3;
            for (v, &c) in img.data[p..p + 3].iter_mut().zip(&color) {
                *v = ((*v as u32 * (255 - a) + c as u32 * a + 127) / 255) as u8;
            }
        }
    }
}

/// cv2.putText(img, text, org, FONT_HERSHEY_SIMPLEX, scale, color, thickness, any line type) on a BGR image.
pub fn put_text(img: &mut Bgr, text: &str, org: (i32, i32), scale: f64, color: [u8; 3], thickness: i32) {
    let (size, weight) = simplex_size_weight(scale, thickness);
    let width = img.w as i32;
    put_text_(Some((img, color)), Some(width), text, org, size, weight);
}

/// ((width, height), baseline), as cv2.getTextSize(text, FONT_HERSHEY_SIMPLEX, scale, thickness).
pub fn get_text_size(text: &str, scale: f64, thickness: i32) -> ((i32, i32), i32) {
    let (size, weight) = simplex_size_weight(scale, thickness);
    match put_text_(None, None, text, (0, 0), size, weight) {
        None => ((0, 0), 0),
        Some(l) => {
            // bbox = Rect(min_x, -max_dy, max_x - min_x + 1, pen.y + max_dy + max_baseline); baseline = y + height.
            let height = l.pen_y + l.max_dy + l.max_baseline;
            let baseline = height - l.max_dy;
            ((l.max_x - l.min_x + 1, height - baseline), baseline)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(data: &[u8]) -> u64 {
        data.iter().fold(1469598103u64, |h, &v| {
            (h.wrapping_mul(1099511628211).wrapping_add(v as u64)) & 0xffff_ffff_ffff
        })
    }

    #[test]
    fn text_size_matches_values_measured_with_cv2() {
        let s = "state v 0.25 w +0.10 (req 0.30 -0.05)";
        type Case = (&'static str, f64, i32, ((i32, i32), i32));
        let cases: &[Case] = &[
            ("Hello", 0.5, 1, ((37, 14), 1)),
            (s, 0.45, 1, ((228, 12), 3)),
            (s, 0.5, 1, ((264, 14), 3)),
            (s, 0.6, 3, ((316, 16), 4)),
            ("fi ff fl ffi", 1.0, 1, ((99, 27), 0)), // ligatures, and the space kerned before them
            ("AV To", 0.6, 1, ((45, 16), 1)),
            ("A", 0.6, 1, ((12, 16), 0)),
            ("V", 0.6, 1, ((12, 16), 0)),
            ("a\nb", 0.5, 1, ((10, 14), 19)), // a second line moves the baseline down
            ("\u{e9}t\u{e9} \u{b0}C", 0.5, 1, ((43, 14), 1)),
            ("", 0.5, 1, ((0, 0), 0)),
        ];
        for &(t, scale, th, want) in cases {
            assert_eq!(get_text_size(t, scale, th), want, "{t:?} {scale} {th}");
        }
    }

    #[test]
    fn kerning_tightens_pairs() {
        // Widths are the sum of the rounded advances + 1.
        let ((avs, _), _) = get_text_size("AVAVAV", 1.0, 1);
        let ((a, _), _) = get_text_size("A", 1.0, 1);
        let ((v, _), _) = get_text_size("V", 1.0, 1);
        assert_eq!(avs, 110); // measured with cv2
        assert!(avs < 3 * (a - 1) + 3 * (v - 1) + 1);
    }

    #[test]
    fn width_grows_with_the_text() {
        let s = "The quick brown fox jumps over the lazy dog 0123456789";
        let mut last = 0;
        for n in 1..=s.len() {
            let ((w, _), _) = get_text_size(&s[..n], 0.5, 1);
            assert!(w >= last, "{n}");
            last = w;
        }
    }

    #[test]
    fn put_text_matches_images_measured_with_cv2() {
        let blank = Bgr::new(90, 24, [10u8, 20, 30].repeat(90 * 24));
        let mut img = blank.clone();
        put_text(&mut img, "Hi fi AV 0.5", (2, 17), 0.5, [255, 200, 100], 1);
        assert_eq!(fnv(&img.data), 64969645642397);
        let mut img = blank.clone();
        put_text(&mut img, "Hi fi AV 0.5", (-3, 10), 0.6, [0, 0, 255], 3); // weight 600, clipped left and top
        assert_eq!(fnv(&img.data), 119713225163651);
    }

    #[test]
    fn nothing_drawn_for_empty_text_or_origin_right_of_the_image() {
        let blank = Bgr::new(40, 20, vec![7; 40 * 20 * 3]);
        for (t, org) in [("", (2, 15)), ("Hello", (40, 15)), ("Hello", (2, 200))] {
            let mut img = blank.clone();
            put_text(&mut img, t, org, 0.5, [255, 255, 255], 1);
            assert_eq!(img.data, blank.data, "{t:?} {org:?}");
        }
    }

    #[test]
    fn missing_glyphs_draw_as_question_marks() {
        assert_eq!(get_text_size("\u{4f60}", 0.5, 1), get_text_size("?", 0.5, 1));
    }
}
