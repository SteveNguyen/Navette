//! The part of `hb_shape` (HarfBuzz 14.2.1, default shaper, LTR) that acts on Rubik for text without combining
//! marks: cmap, GSUB `rvrn` (FeatureVariations) and `liga`, advances (hmtx + HVAR), GPOS `kern` (PairPos).
//! The other default features Rubik defines (ccmp, mark, mkmk) only act on combining-mark sequences.

use super::font::{class_of, coverage, u16_at, u32_at, Font, Instance};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Glyph {
    pub gid: u16,
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
}

/// The lookups `feature` maps to in the default language system of `script` (or DFLT, dflt, latn as
/// `hb_ot_layout_table_select_script` falls back), applying a FeatureVariations substitution when the
/// instance matches its condition set.
fn feature_lookups(
    f: &Font,
    table: usize,
    script_tag: Option<&[u8; 4]>,
    feature: &[u8; 4],
    coords: &[i32],
) -> Vec<u16> {
    let d = &f.d;
    let script_list = table + u16_at(d, table + 4) as usize;
    let feature_list = table + u16_at(d, table + 6) as usize;
    let find_script = |tag: &[u8; 4]| -> Option<usize> {
        (0..u16_at(d, script_list) as usize)
            .map(|i| script_list + 2 + 6 * i)
            .find(|&r| &d[r..r + 4] == tag)
            .map(|r| script_list + u16_at(d, r + 4) as usize)
    };
    let fallback: [&[u8; 4]; 3] = [b"DFLT", b"dflt", b"latn"];
    let Some(script) = script_tag.into_iter().chain(fallback).find_map(find_script) else {
        return Vec::new();
    };
    let langsys_off = u16_at(d, script) as usize;
    if langsys_off == 0 {
        return Vec::new();
    }
    let ls = script + langsys_off;
    let n = u16_at(d, ls + 4) as usize;
    let Some(fi) = (0..n)
        .map(|i| u16_at(d, ls + 6 + 2 * i) as usize)
        .find(|&fi| &d[feature_list + 2 + 6 * fi..feature_list + 6 + 6 * fi] == feature)
    else {
        return Vec::new();
    };
    let mut feat = feature_list + u16_at(d, feature_list + 2 + 6 * fi + 4) as usize;
    // FeatureVariations (table version 1.1): the first record whose conditions all hold substitutes features.
    if u16_at(d, table + 2) >= 1 && u32_at(d, table + 10) != 0 {
        let fv = table + u32_at(d, table + 10) as usize;
        'records: for r in 0..u32_at(d, fv + 4) as usize {
            let rec = fv + 8 + 8 * r;
            let cs = fv + u32_at(d, rec) as usize;
            for c in 0..u16_at(d, cs) as usize {
                let cond = cs + u32_at(d, cs + 2 + 4 * c) as usize;
                if u16_at(d, cond) != 1 {
                    continue 'records;
                }
                let axis = u16_at(d, cond + 2) as usize;
                let (lo, hi) = (
                    u16_at(d, cond + 4) as i16 as i32,
                    u16_at(d, cond + 6) as i16 as i32,
                );
                let v = coords.get(axis).copied().unwrap_or(0);
                if v < lo || v > hi {
                    continue 'records;
                }
            }
            let fts = fv + u32_at(d, rec + 4) as usize;
            for s in 0..u16_at(d, fts + 4) as usize {
                let sr = fts + 6 + 6 * s;
                if u16_at(d, sr) as usize == fi {
                    feat = fts + u32_at(d, sr + 2) as usize;
                }
            }
            break;
        }
    }
    (0..u16_at(d, feat + 2) as usize)
        .map(|i| u16_at(d, feat + 4 + 2 * i))
        .collect()
}

/// Lookup table -> (type, flag, subtable absolute offsets), Extension subtables unwrapped.
fn lookup(f: &Font, table: usize, index: u16, ext_type: u16) -> (u16, u16, Vec<usize>) {
    let d = &f.d;
    let ll = table + u16_at(d, table + 8) as usize;
    let l = ll + u16_at(d, ll + 2 + 2 * index as usize) as usize;
    let mut ty = u16_at(d, l);
    let flag = u16_at(d, l + 2);
    let mut subs: Vec<usize> = (0..u16_at(d, l + 4) as usize)
        .map(|i| l + u16_at(d, l + 6 + 2 * i) as usize)
        .collect();
    if ty == ext_type {
        ty = subs.first().map(|&s| u16_at(d, s + 2)).unwrap_or(0);
        subs = subs.iter().map(|&s| s + u32_at(d, s + 4) as usize).collect();
    }
    (ty, flag, subs)
}

/// `check_glyph_property` for the IgnoreBaseGlyphs / IgnoreLigatures / IgnoreMarks lookup flags.
fn skipped(f: &Font, gid: u16, flag: u16) -> bool {
    let class = f.glyph_class(gid);
    (flag & 2 != 0 && class == 1) || (flag & 4 != 0 && class == 2) || (flag & 8 != 0 && class == 3)
}

/// Hidden default-ignorable characters: they shape as a zero-width space glyph and lookups match across them,
/// except that ZWNJ stops GSUB matches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Hidden {
    No,
    Yes,
    Zwnj,
}

/// Default ignorable code points (those a Latin-1 text can contain, plus the common format characters).
fn hidden(c: u32) -> Hidden {
    match c {
        0x200C => Hidden::Zwnj,
        0xAD | 0x34F | 0x200B | 0x200D..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0xFEFF => Hidden::Yes,
        _ => Hidden::No,
    }
}

/// The skippy iterator's next match position: skips glyphs the lookup flag ignores and hidden characters.
fn next_unskipped(
    f: &Font,
    glyphs: &[u16],
    hidden: &[Hidden],
    from: usize,
    flag: u16,
    gsub: bool,
) -> Option<usize> {
    (from + 1..glyphs.len()).find(|&j| match hidden[j] {
        Hidden::No => !skipped(f, glyphs[j], flag),
        Hidden::Yes => false,
        Hidden::Zwnj => gsub,
    })
}

fn apply_gsub_lookup(f: &Font, index: u16, glyphs: &mut Vec<u16>, hidden: &mut Vec<Hidden>) {
    let d = &f.d;
    let (ty, flag, subs) = lookup(f, f.gsub, index, 7);
    let mut i = 0;
    while i < glyphs.len() {
        if skipped(f, glyphs[i], flag) {
            i += 1;
            continue;
        }
        let mut applied = false;
        for &s in &subs {
            let format = u16_at(d, s);
            let Some(ci) = coverage(d, s + u16_at(d, s + 2) as usize, glyphs[i]) else {
                continue;
            };
            match (ty, format) {
                (1, 1) => {
                    glyphs[i] = glyphs[i].wrapping_add(u16_at(d, s + 4));
                    applied = true;
                }
                (1, 2) => {
                    glyphs[i] = u16_at(d, s + 6 + 2 * ci);
                    applied = true;
                }
                (4, 1) => {
                    let set = s + u16_at(d, s + 6 + 2 * ci) as usize;
                    for li in 0..u16_at(d, set) as usize {
                        let lig = set + u16_at(d, set + 2 + 2 * li) as usize;
                        let comps = u16_at(d, lig + 2) as usize;
                        let mut pos = vec![i];
                        let mut ok = true;
                        for c in 1..comps {
                            match next_unskipped(f, glyphs, hidden, *pos.last().unwrap(), flag, true) {
                                Some(j) if glyphs[j] == u16_at(d, lig + 4 + 2 * (c - 1)) => pos.push(j),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            glyphs[i] = u16_at(d, lig);
                            for &j in pos[1..].iter().rev() {
                                glyphs.remove(j);
                                hidden.remove(j);
                            }
                            applied = true;
                            break;
                        }
                    }
                }
                _ => {}
            }
            if applied {
                break;
            }
        }
        // Single and ligature substitutions leave the buffer just past the (new) glyph either way.
        i += 1;
    }
}

/// One ValueRecord applied to a position (ValueFormat::apply_value, horizontal, instance has coordinates).
fn apply_value(inst: &Instance, base: usize, format: u16, mut v: usize, pos: &mut Glyph) {
    let f = inst.font;
    let d = &f.d;
    let mut next = || {
        let x = u16_at(d, v);
        v += 2;
        x
    };
    if format & 1 != 0 {
        pos.x_offset += inst.em_scale(next() as i16);
    }
    if format & 2 != 0 {
        pos.y_offset += inst.em_scale(next() as i16);
    }
    if format & 4 != 0 {
        pos.x_advance += inst.em_scale(next() as i16);
    }
    if format & 8 != 0 {
        next();
    }
    let store = f.gdef_var_store();
    let device = |dev_off: u16| -> i32 {
        if dev_off == 0 {
            return 0;
        }
        let dev = base + dev_off as usize;
        // Only VariationDevice (format 0x8000) contributes: x_ppem is 0, so hinting devices give 0.
        if u16_at(d, dev + 4) != 0x8000 {
            return 0;
        }
        let Some(store) = store else { return 0 };
        let var_idx = ((u16_at(d, dev) as u32) << 16) | u16_at(d, dev + 2) as u32;
        inst.em_scalef(f.var_store_delta(store, var_idx, &inst.coords))
    };
    if format & 0x10 != 0 {
        let o = next();
        pos.x_offset += device(o);
    }
    if format & 0x20 != 0 {
        let o = next();
        pos.y_offset += device(o);
    }
    if format & 0x40 != 0 {
        let o = next();
        pos.x_advance += device(o);
    }
}

fn value_len(format: u16) -> usize {
    2 * (format & 0xFF).count_ones() as usize
}

fn apply_gpos_lookup(inst: &Instance, index: u16, glyphs: &[u16], hidden: &[Hidden], pos: &mut [Glyph]) {
    let f = inst.font;
    let d = &f.d;
    let (ty, flag, subs) = lookup(f, f.gpos, index, 9);
    if ty != 2 {
        return;
    }
    let mut i = 0;
    while i < glyphs.len() {
        if skipped(f, glyphs[i], flag) {
            i += 1;
            continue;
        }
        let mut next_i = None;
        for &s in &subs {
            let format = u16_at(d, s);
            let Some(ci) = coverage(d, s + u16_at(d, s + 2) as usize, glyphs[i]) else {
                continue;
            };
            let Some(j) = next_unskipped(f, glyphs, hidden, i, flag, false) else {
                continue;
            };
            let (vf1, vf2) = (u16_at(d, s + 4), u16_at(d, s + 6));
            let (len1, len2) = (value_len(vf1), value_len(vf2));
            let record = match format {
                1 => {
                    let set = s + u16_at(d, s + 10 + 2 * ci) as usize;
                    let n = u16_at(d, set) as usize;
                    let rec_size = 2 + len1 + len2;
                    let (mut lo, mut hi) = (0, n);
                    let mut found = None;
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        let r = set + 2 + mid * rec_size;
                        let g = u16_at(d, r);
                        match g.cmp(&glyphs[j]) {
                            std::cmp::Ordering::Less => lo = mid + 1,
                            std::cmp::Ordering::Greater => hi = mid,
                            std::cmp::Ordering::Equal => {
                                found = Some((set, r + 2));
                                break;
                            }
                        }
                    }
                    found
                }
                2 => {
                    let c1 = class_of(d, s + u16_at(d, s + 8) as usize, glyphs[i]) as usize;
                    let c2 = class_of(d, s + u16_at(d, s + 10) as usize, glyphs[j]) as usize;
                    let (n1, n2) = (u16_at(d, s + 12) as usize, u16_at(d, s + 14) as usize);
                    if c1 >= n1 || c2 >= n2 {
                        None
                    } else {
                        Some((s, s + 16 + (c1 * n2 + c2) * (len1 + len2)))
                    }
                }
                _ => None,
            };
            let Some((base, v)) = record else { continue };
            if len1 > 0 {
                apply_value(inst, base, vf1, v, &mut pos[i]);
            }
            if len2 > 0 {
                apply_value(inst, base, vf2, v + len1, &mut pos[j]);
            }
            next_i = Some(if len2 > 0 { j + 1 } else { j });
            break;
        }
        i = next_i.unwrap_or(i + 1);
    }
}

/// Shapes one run of code points (all with a glyph, or 0 for .notdef) in the given OpenType script (None: DFLT).
pub(crate) fn shape(inst: &Instance, chars: &[u32], script_tag: Option<&[u8; 4]>) -> Vec<Glyph> {
    let f = inst.font;
    let mut glyphs: Vec<u16> = chars.iter().map(|&c| f.glyph(c)).collect();
    let mut hidden: Vec<Hidden> = chars.iter().map(|&c| hidden(c)).collect();
    for feature in [b"rvrn", b"liga"] {
        let mut lookups = feature_lookups(f, f.gsub, script_tag, feature, &inst.coords);
        lookups.sort_unstable();
        lookups.dedup();
        for l in lookups {
            apply_gsub_lookup(f, l, &mut glyphs, &mut hidden);
        }
    }
    // hb_ot_hide_default_ignorables: hidden characters become the space glyph.
    let space = f.glyph(' ' as u32);
    for (g, &h) in glyphs.iter_mut().zip(&hidden) {
        if h != Hidden::No && space != 0 {
            *g = space;
        }
    }
    let mut pos: Vec<Glyph> = glyphs
        .iter()
        .map(|&gid| Glyph {
            gid,
            x_advance: inst.advance(gid),
            ..Glyph::default()
        })
        .collect();
    let mut lookups = feature_lookups(f, f.gpos, script_tag, b"kern", &inst.coords);
    lookups.sort_unstable();
    lookups.dedup();
    for l in lookups {
        apply_gpos_lookup(inst, l, &glyphs, &hidden, &mut pos);
    }
    // hb_ot_zero_width_default_ignorables.
    for (p, &h) in pos.iter_mut().zip(&hidden) {
        if h != Hidden::No {
            *p = Glyph {
                gid: p.gid,
                ..Glyph::default()
            };
        }
    }
    pos
}
