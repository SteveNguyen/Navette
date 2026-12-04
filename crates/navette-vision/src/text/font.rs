//! The built-in "sans" font of OpenCV 5 (Rubik, variable `wght` axis): table parsing, metrics with variations
//! and glyph outlines, computed with HarfBuzz 14.2.1's arithmetic (hb-ot-font.cc, hb-ot-hmtx-table.hh,
//! hb-ot-var-gvar-table.hh, OT/glyf/*, hb-ot-layout-common.hh ItemVariationStore).
//!
//! Float expressions follow the C++ source statement by statement. OpenCV's wheel is built with clang, whose
//! default `-ffp-contract=on` fuses `a*b + c` inside one expression into an FMA on aarch64: those spots use
//! `mul_add` (marked "FMA"), checked against HarfBuzz compiled with OpenCV's flags.

use std::sync::OnceLock;

static RUBIK_GZ: &[u8] = include_bytes!("../../assets/Rubik.ttf.gz");

pub(crate) fn u16_at(d: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([d[o], d[o + 1]])
}
pub(crate) fn i16_at(d: &[u8], o: usize) -> i16 {
    i16::from_be_bytes([d[o], d[o + 1]])
}
pub(crate) fn u32_at(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
/// HarfBuzz redefines `roundf` as `floorf(x + .5f)` (hb-algs.hh): halves round up, not away from zero.
pub(crate) fn hb_roundf(x: f32) -> f32 {
    (x + 0.5).floor()
}

fn i32_at(d: &[u8], o: usize) -> i32 {
    u32_at(d, o) as i32
}

/// RFC 1952 gzip member -> bytes (the font blob OpenCV embeds, `modules/imgproc/fonts/Rubik.ttf.gz`).
fn gunzip(gz: &[u8]) -> Vec<u8> {
    assert!(
        gz.len() > 18 && gz[0] == 0x1f && gz[1] == 0x8b && gz[2] == 8,
        "not a gzip stream"
    );
    let flg = gz[3];
    let mut p = 10;
    if flg & 4 != 0 {
        p += 2 + u16::from_le_bytes([gz[p], gz[p + 1]]) as usize;
    }
    for bit in [8u8, 16] {
        if flg & bit != 0 {
            while gz[p] != 0 {
                p += 1;
            }
            p += 1;
        }
    }
    if flg & 2 != 0 {
        p += 2;
    }
    miniz_oxide::inflate::decompress_to_vec(&gz[p..gz.len() - 8]).expect("embedded font: bad deflate stream")
}

/// One point of a glyph as HarfBuzz's `contour_point_t` (float coordinates, glyf flag byte, contour end).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Pt {
    pub x: f32,
    pub y: f32,
    pub flag: u8,
    pub end: bool,
}

const FLAG_ON_CURVE: u8 = 0x01;
const FLAG_X_SHORT: u8 = 0x02;
const FLAG_Y_SHORT: u8 = 0x04;
const FLAG_REPEAT: u8 = 0x08;
const FLAG_X_SAME: u8 = 0x10;
const FLAG_Y_SAME: u8 = 0x20;
const FLAG_CUBIC: u8 = 0x80;

pub(crate) struct Font {
    pub d: Vec<u8>,
    pub upem: u16,
    num_glyphs: u16,
    loca_long: bool,
    num_hmetrics: u16,
    hmtx: usize,
    loca: usize,
    glyf: usize,
    glyf_len: usize,
    cmap4: usize,
    hvar: usize,
    gvar: usize,
    pub gdef: usize,
    pub gsub: usize,
    pub gpos: usize,
    /// OS/2 typo metrics (USE_TYPO_METRICS is set in Rubik), in font units; MVAR varies none of them.
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
}

pub(crate) fn font() -> &'static Font {
    static FONT: OnceLock<Font> = OnceLock::new();
    FONT.get_or_init(|| Font::parse(gunzip(RUBIK_GZ)))
}

impl Font {
    fn parse(d: Vec<u8>) -> Font {
        let num_tables = u16_at(&d, 4) as usize;
        let table = |tag: &[u8; 4]| -> Option<(usize, usize)> {
            (0..num_tables)
                .map(|i| 12 + 16 * i)
                .find(|&r| &d[r..r + 4] == tag)
                .map(|r| (u32_at(&d, r + 8) as usize, u32_at(&d, r + 12) as usize))
        };
        let need = |tag: &[u8; 4]| {
            table(tag)
                .unwrap_or_else(|| panic!("font lacks {}", String::from_utf8_lossy(tag)))
                .0
        };
        let head = need(b"head");
        let hhea = need(b"hhea");
        let maxp = need(b"maxp");
        let os2 = need(b"OS/2");
        let (glyf, glyf_len) = table(b"glyf").expect("font lacks glyf");
        // cmap: the Windows Unicode BMP subtable (format 4), the one Rubik has.
        let cmap = need(b"cmap");
        let mut cmap4 = 0;
        for i in 0..u16_at(&d, cmap + 2) as usize {
            let r = cmap + 4 + 8 * i;
            let (pid, eid) = (u16_at(&d, r), u16_at(&d, r + 2));
            let sub = cmap + u32_at(&d, r + 4) as usize;
            if u16_at(&d, sub) == 4 && ((pid == 3 && eid == 1) || (pid == 0 && cmap4 == 0)) {
                cmap4 = sub;
            }
        }
        assert!(cmap4 != 0, "font lacks a format-4 cmap");
        let use_typo = u16_at(&d, os2 + 62) & (1 << 7) != 0;
        let (ascender, descender, line_gap) = if use_typo {
            (i16_at(&d, os2 + 68), i16_at(&d, os2 + 70), i16_at(&d, os2 + 72))
        } else {
            (i16_at(&d, hhea + 4), i16_at(&d, hhea + 6), i16_at(&d, hhea + 8))
        };
        Font {
            upem: u16_at(&d, head + 18),
            loca_long: i16_at(&d, head + 50) != 0,
            num_glyphs: u16_at(&d, maxp + 4),
            num_hmetrics: u16_at(&d, hhea + 34),
            hmtx: need(b"hmtx"),
            loca: need(b"loca"),
            glyf,
            glyf_len,
            cmap4,
            hvar: need(b"HVAR"),
            gvar: need(b"gvar"),
            gdef: need(b"GDEF"),
            gsub: need(b"GSUB"),
            gpos: need(b"GPOS"),
            // `_fix_ascender_descender`: ascender >= 0, descender <= 0.
            ascender: ascender.abs(),
            descender: -descender.abs(),
            line_gap,
            d,
        }
    }

    /// cmap format 4 lookup; 0 when the font has no glyph.
    pub fn glyph(&self, c: u32) -> u16 {
        if c > 0xFFFF {
            return 0;
        }
        let d = &self.d;
        let t = self.cmap4;
        let seg_x2 = u16_at(d, t + 6) as usize;
        let ends = t + 14;
        let starts = ends + seg_x2 + 2;
        let deltas = starts + seg_x2;
        let ranges = deltas + seg_x2;
        let (mut lo, mut hi) = (0usize, seg_x2 / 2);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if (u16_at(d, ends + 2 * mid) as u32) < c {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= seg_x2 / 2 {
            return 0;
        }
        let i = lo;
        let start = u16_at(d, starts + 2 * i) as u32;
        if c < start {
            return 0;
        }
        let delta = u16_at(d, deltas + 2 * i);
        let ro = u16_at(d, ranges + 2 * i) as usize;
        if ro == 0 {
            return (c as u16).wrapping_add(delta);
        }
        let o = ranges + 2 * i + ro + 2 * (c - start) as usize;
        let g = u16_at(d, o);
        if g == 0 {
            0
        } else {
            g.wrapping_add(delta)
        }
    }

    fn hmtx_advance(&self, gid: u16) -> u16 {
        let n = self.num_hmetrics.max(1);
        u16_at(&self.d, self.hmtx + 4 * (gid.min(n - 1) as usize))
    }

    fn hmtx_lsb(&self, gid: u16) -> i16 {
        let n = self.num_hmetrics as usize;
        let g = gid as usize;
        if g < n {
            i16_at(&self.d, self.hmtx + 4 * g + 2)
        } else {
            i16_at(&self.d, self.hmtx + 4 * n + 2 * (g - n))
        }
    }

    fn glyph_bytes(&self, gid: u16) -> &[u8] {
        if gid >= self.num_glyphs {
            return &[];
        }
        let g = gid as usize;
        let (a, b) = if self.loca_long {
            (
                u32_at(&self.d, self.loca + 4 * g) as usize,
                u32_at(&self.d, self.loca + 4 * g + 4) as usize,
            )
        } else {
            (
                2 * u16_at(&self.d, self.loca + 2 * g) as usize,
                2 * u16_at(&self.d, self.loca + 2 * g + 2) as usize,
            )
        };
        if a > b || b > self.glyf_len {
            return &[];
        }
        &self.d[self.glyf + a..self.glyf + b]
    }

    /// ItemVariationStore::get_delta (hb-ot-layout-common.hh), float. `store` is the table's absolute offset.
    pub fn var_store_delta(&self, store: usize, var_idx: u32, coords: &[i32]) -> f32 {
        if var_idx == 0xFFFF_FFFF {
            return 0.0;
        }
        let d = &self.d;
        let (outer, inner) = ((var_idx >> 16) as usize, (var_idx & 0xFFFF) as usize);
        let regions = store + u32_at(d, store + 2) as usize;
        if outer >= u16_at(d, store + 6) as usize {
            return 0.0;
        }
        let vd = store + u32_at(d, store + 8 + 4 * outer) as usize;
        let item_count = u16_at(d, vd) as usize;
        let wdc = u16_at(d, vd + 2);
        let count = u16_at(d, vd + 4) as usize;
        if inner >= item_count || count == 0 {
            return 0.0;
        }
        let is_long = wdc & 0x8000 != 0;
        let word_count = (wdc & 0x7FFF) as usize;
        let row_size = if is_long {
            4 * word_count + 2 * (count - word_count)
        } else {
            2 * word_count + (count - word_count)
        };
        let mut p = vd + 6 + 2 * count + inner * row_size;
        let (lcount, scount) = if is_long {
            (word_count, count)
        } else {
            (0, word_count)
        };
        let axis_count = u16_at(d, regions) as usize;
        let region_count = u16_at(d, regions + 2) as usize;
        let scalar = |ri: usize| -> f32 {
            if ri >= region_count {
                return 0.0;
            }
            let mut v = 1.0f32;
            for a in 0..axis_count {
                let r = regions + 4 + 6 * (ri * axis_count + a);
                let coord = coords.get(a).copied().unwrap_or(0);
                let f = region_axis(
                    i16_at(d, r) as i32,
                    i16_at(d, r + 2) as i32,
                    i16_at(d, r + 4) as i32,
                    coord,
                );
                if f == 0.0 {
                    v = 0.0;
                    break;
                }
                v *= f;
            }
            v
        };
        let mut delta = 0.0f32;
        for i in 0..count {
            let ri = u16_at(d, vd + 6 + 2 * i) as usize;
            let raw = if i < lcount {
                p += 4;
                i32_at(d, p - 4) as f32
            } else if i < scount {
                p += 2;
                i16_at(d, p - 2) as f32
            } else {
                p += 1;
                d[p - 1] as i8 as f32
            };
            let s = scalar(ri);
            if s != 0.0 {
                delta = s.mul_add(raw, delta); // FMA: `delta += scalar * *cursor`
            }
        }
        delta
    }

    /// HVAR advance delta for a glyph (DeltaSetIndexMap, or the glyph id when there is none).
    fn hvar_delta(&self, gid: u16, coords: &[i32]) -> f32 {
        let d = &self.d;
        let h = self.hvar;
        let store = h + u32_at(d, h + 4) as usize;
        let map_off = u32_at(d, h + 8) as usize;
        let var_idx = if map_off == 0 {
            gid as u32
        } else {
            delta_set_index_map(d, h + map_off, gid as u32)
        };
        self.var_store_delta(store, var_idx, coords)
    }

    /// Unscaled advance with variations: `hmtx_accelerator_t::get_advance_with_var_unscaled`.
    pub fn advance_unscaled(&self, gid: u16, coords: &[i32]) -> i32 {
        let adv = self.hmtx_advance(gid) as f32;
        (adv + hb_roundf(self.hvar_delta(gid, coords))).max(0.0) as u32 as i32
    }

    /// `Glyph::get_points` for depth 0 (all points then the 4 phantoms, shifted by the varied left phantom).
    pub fn glyph_points(&self, gid: u16, coords: &[i32]) -> Vec<Pt> {
        let mut all = Vec::new();
        self.get_points(gid, coords, &mut all, 0);
        all
    }

    fn get_points(&self, gid: u16, coords: &[i32], all: &mut Vec<Pt>, depth: u32) -> bool {
        if depth > 6 {
            return false;
        }
        let g = self.glyph_bytes(gid);
        let n_contours = if g.len() >= 10 { i16_at(g, 0) } else { 0 };
        let x_min = if g.len() >= 10 { i16_at(g, 2) as i32 } else { 0 };
        let mut comp: Vec<Pt> = Vec::new();
        let mut comps: Vec<(u16, u16)> = Vec::new(); // (glyph id, flags)
        let simple = n_contours > 0;
        if simple {
            if !read_simple(g, n_contours as usize, all) {
                return false;
            }
        } else if n_contours < 0 {
            let mut p = 10;
            loop {
                let flags = u16_at(g, p);
                let cg = u16_at(g, p + 2);
                p += 4;
                let (tx, ty) = if flags & 1 != 0 {
                    p += 4;
                    (i16_at(g, p - 4) as i32, i16_at(g, p - 2) as i32)
                } else {
                    p += 2;
                    (g[p - 2] as i8 as i32, g[p - 1] as i8 as i32)
                };
                let anchored = flags & 2 == 0;
                let (tx, ty) = if anchored { (0, 0) } else { (tx, ty) };
                p += if flags & 0x08 != 0 {
                    2
                } else if flags & 0x40 != 0 {
                    4
                } else if flags & 0x80 != 0 {
                    8
                } else {
                    0
                };
                comp.push(Pt {
                    x: tx as f32,
                    y: ty as f32,
                    flag: 0,
                    end: true,
                });
                comps.push((cg, flags));
                if flags & 0x20 == 0 {
                    break;
                }
            }
        }
        // Phantom points.
        let lsb = self.hmtx_lsb(gid) as i32;
        let h_delta = x_min - lsb;
        let h_adv = self.hmtx_advance(gid) as i32;
        let v_orig = if g.len() >= 10 { i16_at(g, 8) as i32 } else { 0 };
        let v_adv = self.upem as i32;
        let phantoms = [
            Pt {
                x: h_delta as f32,
                ..Pt::default()
            },
            Pt {
                x: (h_adv + h_delta) as f32,
                ..Pt::default()
            },
            Pt {
                y: v_orig as f32,
                ..Pt::default()
            },
            Pt {
                y: (v_orig - v_adv) as f32,
                ..Pt::default()
            },
        ];
        let target: &mut Vec<Pt> = if simple { all } else { &mut comp };
        let old_len = if simple {
            target.len() - pt_count_simple(g, n_contours)
        } else {
            0
        };
        target.extend_from_slice(&phantoms);
        if coords.iter().any(|&c| c != 0) && !self.apply_gvar(gid, coords, &mut target[old_len..]) {
            return false;
        }
        let shift = if simple {
            all[all.len() - 4].x
        } else {
            let mut ph = [
                comp[comp.len() - 4],
                comp[comp.len() - 3],
                comp[comp.len() - 2],
                comp[comp.len() - 1],
            ];
            for (ci, &(cg, flags)) in comps.iter().enumerate() {
                let old_count = all.len();
                if !self.get_points(cg, coords, all, depth + 1) {
                    return false;
                }
                let n = all.len();
                if flags & 0x200 != 0 {
                    ph.copy_from_slice(&all[n - 4..]);
                }
                // Offsets only: Rubik's components carry no scale or 2x2 transform.
                let t = comp[ci];
                if t.x != 0.0 || t.y != 0.0 {
                    for q in &mut all[old_count..] {
                        q.x += t.x;
                        q.y += t.y;
                    }
                }
                all.truncate(n - 4);
            }
            all.extend_from_slice(&ph);
            ph[0].x
        };
        if depth == 0 && shift != 0.0 {
            for q in all.iter_mut() {
                q.x -= shift;
            }
        }
        true
    }

    /// `gvar::accelerator_t::apply_deltas_to_points` (HB_OPTIMIZE_SIZE build, phantom_only = false).
    fn apply_gvar(&self, gid: u16, coords: &[i32], points: &mut [Pt]) -> bool {
        let d = &self.d;
        let t = self.gvar;
        let axis_count = u16_at(d, t + 4) as usize;
        let shared_count = u16_at(d, t + 6) as usize;
        let shared_tuples = t + u32_at(d, t + 8) as usize;
        let glyph_count = u16_at(d, t + 12) as usize;
        let long = u16_at(d, t + 14) & 1 != 0;
        let data_arr = t + u32_at(d, t + 16) as usize;
        if gid as usize >= glyph_count {
            return true;
        }
        let g = gid as usize;
        let (a, b) = if long {
            (
                u32_at(d, t + 20 + 4 * g) as usize,
                u32_at(d, t + 24 + 4 * g) as usize,
            )
        } else {
            (
                2 * u16_at(d, t + 20 + 2 * g) as usize,
                2 * u16_at(d, t + 22 + 2 * g) as usize,
            )
        };
        if b <= a {
            return true;
        }
        let vd = data_arr + a;
        let tvc = u16_at(d, vd);
        let tuple_count = (tvc & 0x0FFF) as usize;
        if tuple_count == 0 {
            return true;
        }
        let mut data = vd + u16_at(d, vd + 2) as usize;
        let mut shared_indices = Vec::new();
        if tvc & 0x8000 != 0 {
            data = decompile_points(d, data, &mut shared_indices);
        }
        // Tuple headers and the start of each tuple's serialized data.
        let mut tuples = Vec::with_capacity(tuple_count);
        let mut h = vd + 4;
        for _ in 0..tuple_count {
            let size = u16_at(d, h) as usize;
            let idx = u16_at(d, h + 2);
            tuples.push((h, idx, data));
            data += size;
            h += 4 + 2 * axis_count * ((idx & 0x8000 != 0) as usize + 2 * (idx & 0x4000 != 0) as usize);
        }
        let any_private = tuples.iter().any(|&(_, idx, _)| idx & 0x2000 != 0);
        let count = points.len();
        let mut orig: Option<Vec<Pt>> = None;
        let mut deltas: Option<Vec<Pt>> = None;
        let mut flush = false;
        let mut private_indices = Vec::new();
        for &(h, idx, data) in &tuples {
            let scalar = tuple_scalar(d, h, idx, axis_count, shared_tuples, shared_count, coords) as f32;
            if scalar == 0.0 {
                continue;
            }
            let deltas = deltas.get_or_insert_with(|| vec![Pt::default(); count]);
            let mut p = data;
            let has_private = idx & 0x2000 != 0;
            if has_private {
                p = decompile_points(d, p, &mut private_indices);
            }
            let indices: &[u32] = if has_private {
                &private_indices
            } else {
                &shared_indices
            };
            let apply_to_all = indices.is_empty();
            let num_deltas = if apply_to_all { count } else { indices.len() };
            let mut xd = vec![0i32; num_deltas];
            let mut yd = vec![0i32; num_deltas];
            p = decompile_deltas(d, p, &mut xd);
            decompile_deltas(d, p, &mut yd);
            if apply_to_all && !any_private {
                for (q, (&x, &y)) in points.iter_mut().zip(xd.iter().zip(&yd)) {
                    q.x += x as f32 * scalar;
                    q.y += y as f32 * scalar;
                }
                continue;
            }
            if !apply_to_all {
                if orig.is_none() {
                    orig = Some(points.to_vec());
                }
                if flush {
                    for (q, dl) in points.iter_mut().zip(deltas.iter()) {
                        q.x += dl.x;
                        q.y += dl.y;
                    }
                }
                deltas.iter_mut().for_each(|dl| *dl = Pt::default());
            }
            for i in 0..num_deltas {
                let pi = if apply_to_all { i } else { indices[i] as usize };
                if pi >= count {
                    continue;
                }
                let dl = &mut deltas[pi];
                dl.flag = 1;
                dl.x += xd[i] as f32 * scalar;
                dl.y += yd[i] as f32 * scalar;
            }
            if !apply_to_all {
                iup(points, orig.as_deref().unwrap(), deltas);
            }
            flush = true;
        }
        if flush {
            if let Some(deltas) = &deltas {
                for (q, dl) in points.iter_mut().zip(deltas.iter()) {
                    q.x += dl.x;
                    q.y += dl.y;
                }
            }
        }
        true
    }

    /// GDEF glyph class (1 base, 2 ligature, 3 mark, 4 component; 0 unclassified).
    pub fn glyph_class(&self, gid: u16) -> u16 {
        let off = u16_at(&self.d, self.gdef + 4) as usize;
        if off == 0 {
            return 0;
        }
        class_of(&self.d, self.gdef + off, gid)
    }

    /// The GDEF ItemVariationStore (VariationDevice deltas in GPOS point into it).
    pub fn gdef_var_store(&self) -> Option<usize> {
        let d = &self.d;
        if u16_at(d, self.gdef + 2) < 3 {
            return None;
        }
        let off = u32_at(d, self.gdef + 14) as usize;
        (off != 0).then_some(self.gdef + off)
    }
}

fn pt_count_simple(g: &[u8], n_contours: i16) -> usize {
    if n_contours <= 0 {
        return 0;
    }
    u16_at(g, 10 + 2 * (n_contours as usize - 1)) as usize + 1
}

/// SimpleGlyph::get_contour_points.
fn read_simple(g: &[u8], nc: usize, out: &mut Vec<Pt>) -> bool {
    let n = pt_count_simple(g, nc as i16);
    let base = out.len();
    out.resize(base + n, Pt::default());
    let pts = &mut out[base..];
    for i in 0..nc {
        let e = u16_at(g, 10 + 2 * i) as usize;
        if e < n {
            pts[e].end = true;
        }
    }
    let ins_len = u16_at(g, 10 + 2 * nc) as usize;
    let mut p = 12 + 2 * nc + ins_len;
    let mut i = 0;
    while i < n {
        if p >= g.len() {
            return false;
        }
        let f = g[p];
        p += 1;
        pts[i].flag = f;
        i += 1;
        if f & FLAG_REPEAT != 0 {
            let r = g[p] as usize;
            p += 1;
            for _ in 0..r {
                if i < n {
                    pts[i].flag = f;
                    i += 1;
                }
            }
        }
    }
    for (short, same, is_x) in [
        (FLAG_X_SHORT, FLAG_X_SAME, true),
        (FLAG_Y_SHORT, FLAG_Y_SAME, false),
    ] {
        let mut v = 0i32;
        for q in pts.iter_mut() {
            if q.flag & short != 0 {
                let b = g[p] as i32;
                p += 1;
                v += if q.flag & same != 0 { b } else { -b };
            } else if q.flag & same == 0 {
                v += i16_at(g, p) as i32;
                p += 2;
            }
            if is_x {
                q.x = v as f32;
            } else {
                q.y = v as f32;
            }
        }
    }
    true
}

/// VarRegionAxis::evaluate.
fn region_axis(start: i32, peak: i32, end: i32, coord: i32) -> f32 {
    if peak == 0 || coord == peak {
        return 1.0;
    }
    if coord == 0 {
        return 0.0;
    }
    if start > peak || peak > end || (start < 0 && end > 0) {
        return 1.0;
    }
    if coord <= start || end <= coord {
        return 0.0;
    }
    if coord < peak {
        (coord - start) as f32 / (peak - start) as f32
    } else {
        (end - coord) as f32 / (end - peak) as f32
    }
}

/// DeltaSetIndexMap::map.
fn delta_set_index_map(d: &[u8], m: usize, v: u32) -> u32 {
    let format = d[m];
    let entry_format = d[m + 1];
    let (map_count, data) = if format == 0 {
        (u16_at(d, m + 2) as u32, m + 4)
    } else {
        (u32_at(d, m + 2), m + 6)
    };
    if map_count == 0 {
        return v;
    }
    let v = v.min(map_count - 1) as usize;
    let width = (((entry_format >> 4) & 3) + 1) as usize;
    let inner_bits = ((entry_format & 0xF) + 1) as u32;
    let mut u = 0u32;
    for k in 0..width {
        u = (u << 8) | d[data + v * width + k] as u32;
    }
    ((u >> inner_bits) << 16) | (u & ((1 << inner_bits) - 1))
}

/// TupleVariationHeader::calculate_scalar (double, as HarfBuzz).
fn tuple_scalar(
    d: &[u8],
    h: usize,
    idx: u16,
    axes: usize,
    shared: usize,
    shared_count: usize,
    coords: &[i32],
) -> f64 {
    let has_peak = idx & 0x8000 != 0;
    let has_interm = idx & 0x4000 != 0;
    let peak_at = if has_peak {
        h + 4
    } else {
        let i = (idx & 0x0FFF) as usize;
        if i >= shared_count {
            return 0.0;
        }
        shared + 2 * axes * i
    };
    let tuples = h + 4;
    let start_at = tuples + 2 * axes * has_peak as usize;
    let end_at = start_at + 2 * axes;
    let mut scalar = 1.0f64;
    for i in 0..axes {
        let peak = i16_at(d, peak_at + 2 * i) as i32;
        if peak == 0 {
            continue;
        }
        let v = coords.get(i).copied().unwrap_or(0);
        if v == 0 {
            return 0.0;
        }
        if v == peak {
            continue;
        }
        if has_interm {
            let start = i16_at(d, start_at + 2 * i) as i32;
            let end = i16_at(d, end_at + 2 * i) as i32;
            if start > peak || peak > end || (start < 0 && end > 0) {
                continue;
            }
            if v < start || v > end {
                return 0.0;
            }
            if v < peak {
                if peak != start {
                    scalar *= (v - start) as f64 / (peak - start) as f64;
                }
            } else if peak != end {
                scalar *= (end - v) as f64 / (end - peak) as f64;
            }
        } else if v < peak.min(0) || v > peak.max(0) {
            return 0.0;
        } else {
            scalar *= v as f64 / peak as f64;
        }
    }
    scalar
}

/// Packed point numbers; returns the position after them. Empty = all points.
fn decompile_points(d: &[u8], mut p: usize, out: &mut Vec<u32>) -> usize {
    out.clear();
    let mut n = d[p] as usize;
    p += 1;
    if n & 0x80 != 0 {
        n = ((n & 0x7F) << 8) | d[p] as usize;
        p += 1;
    }
    let mut v = 0u32;
    while out.len() < n {
        let control = d[p];
        p += 1;
        let run = (control & 0x7F) as usize + 1;
        for _ in 0..run {
            if out.len() >= n {
                break;
            }
            if control & 0x80 != 0 {
                v = v.wrapping_add(u16_at(d, p) as u32);
                p += 2;
            } else {
                v = v.wrapping_add(d[p] as u32);
                p += 1;
            }
            out.push(v);
        }
    }
    p
}

/// Packed deltas (TupleValues): fills `out`, returns the position after them.
fn decompile_deltas(d: &[u8], mut p: usize, out: &mut [i32]) -> usize {
    let mut i = 0;
    while i < out.len() {
        let control = d[p];
        p += 1;
        let run = (control & 0x3F) as usize + 1;
        let stop = (i + run).min(out.len());
        match control & 0xC0 {
            0x80 => {
                out[i..stop].iter_mut().for_each(|v| *v = 0);
                i = stop;
            }
            0x40 => {
                while i < stop {
                    out[i] = i16_at(d, p) as i32;
                    p += 2;
                    i += 1;
                }
            }
            0xC0 => {
                while i < stop {
                    out[i] = i32_at(d, p);
                    p += 4;
                    i += 1;
                }
            }
            _ => {
                while i < stop {
                    out[i] = d[p] as i8 as i32;
                    p += 1;
                    i += 1;
                }
            }
        }
    }
    p
}

/// Interpolation of untouched points (the "infer deltas" block of apply_deltas_to_points).
fn iup(points: &[Pt], orig: &[Pt], deltas: &mut [Pt]) {
    let count = points.len();
    let next = |i: usize, s: usize, e: usize| if i >= e { s } else { i + 1 };
    let mut start = 0usize;
    let mut end;
    loop {
        end = start;
        while end < count && !points[end].end {
            end += 1;
        }
        if end == count {
            break;
        }
        let referenced = deltas[start..=end].iter().filter(|q| q.flag != 0).count();
        let mut unref = (end - start + 1) - referenced;
        if unref != 0 && unref <= end - start {
            let mut j = start;
            'gaps: loop {
                let mut i;
                loop {
                    i = j;
                    j = next(i, start, end);
                    if deltas[i].flag != 0 && deltas[j].flag == 0 {
                        break;
                    }
                }
                let prev = i;
                j = i;
                loop {
                    i = j;
                    j = next(i, start, end);
                    if deltas[i].flag == 0 && deltas[j].flag != 0 {
                        break;
                    }
                }
                let nxt = j;
                i = prev;
                loop {
                    i = next(i, start, end);
                    if i == nxt {
                        break;
                    }
                    let dx = infer(
                        orig[i].x,
                        orig[prev].x,
                        orig[nxt].x,
                        deltas[prev].x,
                        deltas[nxt].x,
                    );
                    let dy = infer(
                        orig[i].y,
                        orig[prev].y,
                        orig[nxt].y,
                        deltas[prev].y,
                        deltas[nxt].y,
                    );
                    deltas[i].x = dx;
                    deltas[i].y = dy;
                    unref -= 1;
                    if unref == 0 {
                        break 'gaps;
                    }
                }
            }
        }
        start = end + 1;
    }
}

fn infer(target: f32, prev: f32, next: f32, prev_d: f32, next_d: f32) -> f32 {
    if prev == next {
        return if prev_d == next_d { prev_d } else { 0.0 };
    } else if target <= prev.min(next) {
        return if prev < next { prev_d } else { next_d };
    } else if target >= prev.max(next) {
        return if prev > next { prev_d } else { next_d };
    }
    let r = (target - prev) / (next - prev);
    r.mul_add(next_d - prev_d, prev_d) // FMA: `prev_delta + r * (next_delta - prev_delta)`
}

/// ClassDef formats 1 and 2.
pub(crate) fn class_of(d: &[u8], cd: usize, gid: u16) -> u16 {
    match u16_at(d, cd) {
        1 => {
            let start = u16_at(d, cd + 2);
            let n = u16_at(d, cd + 4);
            if gid >= start && gid - start < n {
                u16_at(d, cd + 6 + 2 * (gid - start) as usize)
            } else {
                0
            }
        }
        2 => {
            let n = u16_at(d, cd + 2) as usize;
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let r = cd + 4 + 6 * mid;
                if gid < u16_at(d, r) {
                    hi = mid;
                } else if gid > u16_at(d, r + 2) {
                    lo = mid + 1;
                } else {
                    return u16_at(d, r + 4);
                }
            }
            0
        }
        _ => 0,
    }
}

/// Coverage formats 1 and 2: the coverage index.
pub(crate) fn coverage(d: &[u8], c: usize, gid: u16) -> Option<usize> {
    match u16_at(d, c) {
        1 => {
            let n = u16_at(d, c + 2) as usize;
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let g = u16_at(d, c + 4 + 2 * mid);
                match g.cmp(&gid) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Some(mid),
                }
            }
            None
        }
        2 => {
            let n = u16_at(d, c + 2) as usize;
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let r = c + 4 + 6 * mid;
                if gid < u16_at(d, r) {
                    hi = mid;
                } else if gid > u16_at(d, r + 2) {
                    lo = mid + 1;
                } else {
                    return Some(u16_at(d, r + 4) as usize + (gid - u16_at(d, r)) as usize);
                }
            }
            None
        }
        _ => None,
    }
}

/// A font instance as an `hb_font_t` after `hb_font_set_scale(s, s)` and `hb_font_set_variations(wght)`.
pub(crate) struct Instance {
    pub font: &'static Font,
    pub coords: [i32; 1],
    x_mult: i64,
    pub x_multf: f32,
}

impl Instance {
    pub fn new(scale: i32, weight: i32) -> Instance {
        let font = font();
        // hb_ot_var_normalize_coords(wght) through fvar (300..900, default 300) and avar, rounded to 2.14,
        // as HarfBuzz computes them for the two weights FONT_HERSHEY_SIMPLEX uses.
        let coord = match weight {
            400 => 3072,
            600 => 8397,
            _ => panic!("weight {weight}: only 400 and 600 (FONT_HERSHEY_SIMPLEX) are supported"),
        };
        let upem = font.upem as i64;
        let x_mult = if scale < 0 {
            -((-(scale as i64)) << 16) / upem
        } else {
            ((scale as i64) << 16) / upem
        };
        Instance {
            font,
            coords: [coord],
            x_mult,
            x_multf: scale as f32 / font.upem as f32,
        }
    }

    pub fn em_scale(&self, v: i16) -> i32 {
        ((v as i64 * self.x_mult + 32768) >> 16) as i32
    }

    pub fn em_scalef(&self, v: f32) -> i32 {
        hb_roundf(v * self.x_multf) as i32
    }

    pub fn advance(&self, gid: u16) -> i32 {
        self.em_scale(self.font.advance_unscaled(gid, &self.coords) as i16)
    }

    /// hb_font_get_h_extents: (ascender, descender, line gap).
    pub fn h_extents(&self) -> (i32, i32, i32) {
        let f = self.font;
        (
            self.em_scalef(f.ascender as f32),
            self.em_scalef(f.descender as f32),
            self.em_scalef(f.line_gap as f32),
        )
    }

    /// hb_font_get_glyph_extents: (x_bearing, y_bearing, width, height) in scaled units.
    pub fn glyph_extents(&self, pts: &[Pt]) -> (i32, i32, i32, i32) {
        let contour = &pts[..pts.len() - 4];
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, -f32::MAX, -f32::MAX);
        for q in contour {
            min_x = min_x.min(q.x);
            min_y = min_y.min(q.y);
            max_x = max_x.max(q.x);
            max_y = max_y.max(q.y);
        }
        if min_x >= max_x || min_y >= max_y {
            return (0, 0, 0, 0);
        }
        let xb = hb_roundf(min_x) as i32;
        let w = hb_roundf(max_x - xb as f32) as i32;
        let yb = hb_roundf(max_y) as i32;
        let h = hb_roundf(min_y - yb as f32) as i32;
        let m = self.x_multf;
        let x1 = (xb as i16) as f32 * m;
        let y1 = (yb as i16) as f32 * m;
        let x2 = ((xb + w) as i16) as f32 * m;
        let y2 = ((yb + h) as i16) as f32 * m;
        let xb = x1.floor() as i32;
        let yb = y1.floor() as i32;
        (xb, yb, x2.ceil() as i32 - xb, y2.ceil() as i32 - yb)
    }

    /// glyf path_builder_t over the glyph points (glyf.hh contour walk), scaled by `em_fscalef`.
    pub fn draw(&self, pts: &[Pt], pen: &mut impl Pen) {
        let contour = &pts[..pts.len() - 4];
        let mut b = PathBuilder::new(self.x_multf);
        let mut i = 0;
        let count = contour.len();
        while i < count {
            if contour[i].flag & FLAG_ON_CURVE != 0 {
                while i < count {
                    b.consume(&contour[i], pen);
                    if contour[i].end {
                        b.contour_end(pen);
                        break;
                    }
                    i += 1;
                }
            } else {
                let start = i;
                while i < count && !contour[i].end {
                    i += 1;
                }
                let end = i;
                if end < count {
                    b.consume(&contour[end], pen);
                }
                for q in &contour[start..end] {
                    b.consume(q, pen);
                }
                b.contour_end(pen);
            }
            i += 1;
        }
        pen.close_path();
    }
}

/// The draw session: hb_draw_funcs_t's state machine (implicit move_to, closing line_to) in front of a sink.
pub(crate) trait Pen {
    fn move_to(&mut self, x: f32, y: f32);
    fn line_to(&mut self, x: f32, y: f32);
    fn quadratic_to(&mut self, cx: f32, cy: f32, x: f32, y: f32);
    fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32);
    fn close_path(&mut self);
}

type OptPt = Option<(f32, f32)>;

fn mid(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5)
}

struct PathBuilder {
    mult: f32,
    first_on: OptPt,
    first_off: OptPt,
    first_off2: OptPt,
    last_off: OptPt,
    last_off2: OptPt,
}

impl PathBuilder {
    fn new(mult: f32) -> Self {
        PathBuilder {
            mult,
            first_on: None,
            first_off: None,
            first_off2: None,
            last_off: None,
            last_off2: None,
        }
    }

    fn consume(&mut self, q: &Pt, pen: &mut impl Pen) {
        let on = q.flag & FLAG_ON_CURVE != 0;
        let cubic = !on && (q.flag & FLAG_CUBIC != 0);
        let p = (q.x * self.mult, q.y * self.mult);
        if self.first_on.is_none() {
            if on {
                self.first_on = Some(p);
                pen.move_to(p.0, p.1);
            } else if cubic && self.first_off2.is_none() {
                self.first_off2 = self.first_off;
                self.first_off = Some(p);
            } else if let Some(fo) = self.first_off {
                let m = mid(fo, p);
                self.first_on = Some(m);
                self.last_off = Some(p);
                pen.move_to(m.0, m.1);
            } else {
                self.first_off = Some(p);
            }
        } else if let Some(lo) = self.last_off {
            if on {
                if let Some(lo2) = self.last_off2.take() {
                    pen.cubic_to(lo2.0, lo2.1, lo.0, lo.1, p.0, p.1);
                } else {
                    pen.quadratic_to(lo.0, lo.1, p.0, p.1);
                }
                self.last_off = None;
            } else if cubic && self.last_off2.is_none() {
                self.last_off2 = self.last_off;
                self.last_off = Some(p);
            } else {
                let m = mid(lo, p);
                if cubic {
                    let lo2 = self.last_off2.take().unwrap_or(lo);
                    pen.cubic_to(lo2.0, lo2.1, lo.0, lo.1, m.0, m.1);
                } else {
                    pen.quadratic_to(lo.0, lo.1, m.0, m.1);
                }
                self.last_off = Some(p);
            }
        } else if on {
            pen.line_to(p.0, p.1);
        } else {
            self.last_off = Some(p);
        }
    }

    fn contour_end(&mut self, pen: &mut impl Pen) {
        if let (Some(_), Some(lo)) = (self.first_off, self.last_off) {
            let m = mid(lo, self.first_off2.or(self.first_off).unwrap());
            if let Some(lo2) = self.last_off2 {
                pen.cubic_to(lo2.0, lo2.1, lo.0, lo.1, m.0, m.1);
            } else {
                pen.quadratic_to(lo.0, lo.1, m.0, m.1);
            }
            self.last_off = None;
        }
        if let (Some(fo), Some(fon)) = (self.first_off, self.first_on) {
            if let Some(fo2) = self.first_off2 {
                pen.cubic_to(fo2.0, fo2.1, fo.0, fo.1, fon.0, fon.1);
            } else {
                pen.quadratic_to(fo.0, fo.1, fon.0, fon.1);
            }
        } else if let (Some(lo), Some(fon)) = (self.last_off, self.first_on) {
            if let Some(lo2) = self.last_off2 {
                pen.cubic_to(lo2.0, lo2.1, lo.0, lo.1, fon.0, fon.1);
            } else {
                pen.quadratic_to(lo.0, lo.1, fon.0, fon.1);
            }
        } else if let Some(fon) = self.first_on {
            pen.line_to(fon.0, fon.1);
        } else if let Some(fo) = self.first_off {
            pen.move_to(fo.0, fo.1);
            pen.quadratic_to(fo.0, fo.1, fo.0, fo.1);
        }
        // HarfBuzz leaves first_offcurve2 set across contours; so do we.
        self.first_on = None;
        self.first_off = None;
        self.last_off = None;
        self.last_off2 = None;
        pen.close_path();
    }
}
