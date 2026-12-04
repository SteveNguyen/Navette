//! A small 2-D room simulator for closed-loop navigation tests: port of tests/sim2d.py (read side by side).
//! It gives scans as the core's Scan and takes (v, w) commands.
//!
//! The range noise is numpy's: `Rng` replicates `np.random.default_rng(seed)` bit for bit, so a run computes
//! what the Python computes, noise included (up to the libm and summation order, the same here).
#![allow(dead_code)]

use std::f64::consts::PI;

use navette_core::scan::Scan;

pub const N_SECTORS: usize = 180;
/// rays of a sector, from its centre
pub const SUB_RAYS_DEG: [f64; 3] = [-2.0 / 3.0, 0.0, 2.0 / 3.0];

pub fn bearing_deg() -> Vec<f64> {
    (0..N_SECTORS).map(|k| (k as f64 + 0.5) * 2.0 - 180.0).collect()
}

pub type Segment = [f64; 4];

/// Wall segments [x1, y1, x2, y2] of a closed polygon.
pub fn polygon(points: &[(f64, f64)]) -> Vec<Segment> {
    let n = points.len();
    (0..n)
        .map(|k| {
            [
                points[k].0,
                points[k].1,
                points[(k + 1) % n].0,
                points[(k + 1) % n].1,
            ]
        })
        .collect()
}

pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Segment> {
    polygon(&[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
}

/// (wall segments, start pose) of a named test room.
pub fn room(name: &str) -> (Vec<Segment>, [f64; 3]) {
    match name {
        "open" => (rect(0.0, 0.0, 4.0, 3.0), [1.0, 1.5, 0.0]),
        "wall" => (rect(0.0, 0.0, 4.0, 3.0), [0.4, 1.5, PI]),
        "small" => (rect(0.0, 0.0, 2.2, 2.0), [1.1, 1.0, 0.0]),
        "doorway" => (
            polygon(&[
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 0.2),
                (4.1, 0.2),
                (4.1, -1.0),
                (7.0, -1.0),
                (7.0, 2.2),
                (4.1, 2.2),
                (4.1, 1.0),
                (4.0, 1.0),
                (4.0, 1.2),
                (0.0, 1.2),
            ]),
            [0.6, 0.6, 0.0],
        ),
        "clutter" => {
            let mut w = rect(0.0, 0.0, 5.0, 4.0);
            w.extend(rect(1.8, 1.0, 2.3, 1.5));
            w.extend(rect(3.2, 2.4, 3.6, 3.0));
            w.extend(rect(1.0, 2.8, 1.4, 3.2));
            w.extend(polygon(&[(3.5, 0.8), (4.0, 1.0), (3.8, 1.5), (3.3, 1.3)]));
            (w, [0.7, 0.7, 0.3])
        }
        "box" => {
            let mut w = rect(0.0, 0.0, 5.0, 3.0);
            w.extend(rect(3.0, 1.2, 3.4, 1.8));
            (w, [0.8, 1.5, 0.0])
        }
        "side_box" => {
            let mut w = rect(0.0, 0.0, 4.0, 3.0);
            w.extend(rect(1.36, 1.75, 1.56, 1.95));
            (w, [1.0, 1.5, 0.0])
        }
        other => panic!("{other}"),
    }
}

/// The scan whose sectors `seen_idx` are in view, with the floor visible from `closest` up to the range
/// `floor` (one per sector in view, at most max_range).
pub fn scan_arrays(seen_idx: &[usize], floor: &[f64], closest: f64, max_range: f64, near_tol: f64) -> Scan {
    let mut seen = vec![false; N_SECTORS];
    let mut obstacle = vec![f64::INFINITY; N_SECTORS];
    let mut full_floor = vec![0.0; N_SECTORS];
    for (j, &k) in seen_idx.iter().enumerate() {
        seen[k] = true;
        obstacle[k] = if floor[j] < max_range {
            floor[j]
        } else {
            f64::INFINITY
        };
        full_floor[k] = floor[j];
    }
    let near = obstacle
        .iter()
        .map(|o| o.is_finite() && *o <= closest + near_tol)
        .collect();
    let closest = seen
        .iter()
        .map(|s| if *s { closest } else { f64::INFINITY })
        .collect();
    Scan {
        bearing_deg: bearing_deg(),
        seen,
        obstacle,
        near,
        floor: full_floor,
        closest,
    }
}

/// numpy's `np.random.default_rng(seed)`, bit for bit: SeedSequence(seed) -> PCG64 (XSL-RR 128/64), and the
/// generator's `standard_normal` (numpy's 256-layer ziggurat, distributions.c), `random` and `uniform`.
/// Checked against numpy 2 on 300 000 normals for each of the golden sequences' seeds (and others): 0
/// differences. The ziggurat's widths `WI` are numpy's table (recovered exactly from its samples; the
/// textbook constants differ from it in the last bits); its `KI` and `FI` follow from them as numpy's
/// generator computed them.
pub struct Rng {
    state: u128,
    inc: u128,
    ki: [u64; 256],
    fi: [f64; 256],
}

const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;
// numpy's ziggurat constants, as written in its source
#[allow(clippy::excessive_precision)]
const ZIG_R: f64 = 3.654_152_885_361_008_8;
#[allow(clippy::excessive_precision)]
const ZIG_INV_R: f64 = 0.273_661_237_329_758_28;
/// numpy's wi_double, as f64 bits
const WI: [u64; 256] = [
    0x3ccf493b7815d979,
    0x3c8b8d0be3fdf6c6,
    0x3c9250af3c2c5bb4,
    0x3c957cb938443b61,
    0x3c9801fce82fa70c,
    0x3c9a230c2e4cd0bc,
    0x3c9c004d2f3861f7,
    0x3c9dac2f5a747274,
    0x3c9f32482d4cd5c3,
    0x3ca04d32278ebbad,
    0x3ca0f5053b025d43,
    0x3ca192a697413677,
    0x3ca227a28f7a1af5,
    0x3ca2b52e3863d880,
    0x3ca33c3fc05791f5,
    0x3ca3bd9ec1a2b12f,
    0x3ca439ef8dff9b55,
    0x3ca4b1bb363dfea7,
    0x3ca52575621ad374,
    0x3ca59580a707ce96,
    0x3ca60231cfd97eea,
    0x3ca66bd261a37c3d,
    0x3ca6d2a292000570,
    0x3ca736dad346f8a6,
    0x3ca798ad10b32a77,
    0x3ca7f845ad46f543,
    0x3ca855cc53430a77,
    0x3ca8b1649e7b769a,
    0x3ca90b2ea94ecf98,
    0x3ca96347822c1eea,
    0x3ca9b9c98e38c546,
    0x3caa0eccdca4a72c,
    0x3caa62676d77cd59,
    0x3caab4ad6e101630,
    0x3cab05b16d136c9c,
    0x3cab558487427a29,
    0x3caba4368e529f3a,
    0x3cabf1d62abf8232,
    0x3cac3e70f9594ef3,
    0x3cac8a13a5323b61,
    0x3cacd4c9fe72268b,
    0x3cad1e9f0e80b748,
    0x3cad679d29e41f10,
    0x3cadafce0023b8c3,
    0x3cadf73aa9f17653,
    0x3cae3debb5d2edfe,
    0x3cae83e9337a6f00,
    0x3caec93abdf982ce,
    0x3caf0de784f06226,
    0x3caf51f654d8f688,
    0x3caf956d9e87d7ae,
    0x3cafd8537dfa2eac,
    0x3cb00d56e04234ec,
    0x3cb02e40f5398f9a,
    0x3cb04eea9e16a5fc,
    0x3cb06f565b72a010,
    0x3cb08f869071f40b,
    0x3cb0af7d84bc6113,
    0x3cb0cf3d664bcc7f,
    0x3cb0eec84b16086b,
    0x3cb10e20329515ee,
    0x3cb12d4707310fbe,
    0x3cb14c3e9f8e9141,
    0x3cb16b08bfc4201e,
    0x3cb189a71a78da34,
    0x3cb1a81b51ee6d88,
    0x3cb1c666f8f82acb,
    0x3cb1e48b93e0d42e,
    0x3cb2028a9940a09f,
    0x3cb2206572c4c6e9,
    0x3cb23e1d7de9c31f,
    0x3cb25bb40ca96bfb,
    0x3cb2792a661dd37f,
    0x3cb29681c719d71b,
    0x3cb2b3bb62b82eda,
    0x3cb2d0d862e1b853,
    0x3cb2edd9e8cba98e,
    0x3cb30ac10d6e48d7,
    0x3cb3278ee1f4b930,
    0x3cb3444470265ea1,
    0x3cb360e2baca52d5,
    0x3cb37d6abe05586a,
    0x3cb399dd6fb2b264,
    0x3cb3b63bbfb83d03,
    0x3cb3d28698561de0,
    0x3cb3eebede725a83,
    0x3cb40ae571e09e74,
    0x3cb426fb2da6745d,
    0x3cb44300e83c30a4,
    0x3cb45ef773cac75d,
    0x3cb47adf9e66c336,
    0x3cb496ba32488f2f,
    0x3cb4b287f602415d,
    0x3cb4ce49acb311dc,
    0x3cb4ea001638a605,
    0x3cb505abef5e5562,
    0x3cb5214df20a8b5a,
    0x3cb53ce6d56a664f,
    0x3cb558774e1bb2c8,
    0x3cb574000e555f78,
    0x3cb58f81c60e8514,
    0x3cb5aafd23241b59,
    0x3cb5c672d17d733d,
    0x3cb5e1e37b2f8cd3,
    0x3cb5fd4fc89f5e38,
    0x3cb618b860a31fc3,
    0x3cb6341de8a2b0a2,
    0x3cb64f8104b7260b,
    0x3cb66ae257c99672,
    0x3cb6864283b13137,
    0x3cb6a1a22950b2b1,
    0x3cb6bd01e8b343bb,
    0x3cb6d8626128d352,
    0x3cb6f3c43161f854,
    0x3cb70f27f78b68eb,
    0x3cb72a8e516914c6,
    0x3cb745f7dc70eedc,
    0x3cb7616535e5731f,
    0x3cb77cd6faeff449,
    0x3cb7984dc8babd93,
    0x3cb7b3ca3c8b1409,
    0x3cb7cf4cf3db22fb,
    0x3cb7ead68c73dee7,
    0x3cb80667a486ea1f,
    0x3cb82200dac88676,
    0x3cb83da2ce899f15,
    0x3cb8594e1fd1f5bd,
    0x3cb875036f7a7ec5,
    0x3cb890c35f47f72d,
    0x3cb8ac8e9205c043,
    0x3cb8c865aba10c9c,
    0x3cb8e44951446a27,
    0x3cb9003a2973b58f,
    0x3cb91c38dc288347,
    0x3cb9384612ef0afc,
    0x3cb954627903a28a,
    0x3cb9708ebb70d5ee,
    0x3cb98ccb892e2a31,
    0x3cb9a919933f99bf,
    0x3cb9c5798cd5d92c,
    0x3cb9e1ec2b6f7411,
    0x3cb9fe7226fad24a,
    0x3cba1b0c39f93692,
    0x3cba37bb21a2c85b,
    0x3cba547f9e0bbb88,
    0x3cba715a724aa9a4,
    0x3cba8e4c64a0313d,
    0x3cbaab563e9ff108,
    0x3cbac878cd5af5ce,
    0x3cbae5b4e18bb336,
    0x3cbb030b4fc3a11a,
    0x3cbb207cf09a985b,
    0x3cbb3e0aa0e00c00,
    0x3cbb5bb541ce3d03,
    0x3cbb797db93f8927,
    0x3cbb9764f1e5f73c,
    0x3cbbb56bdb85256e,
    0x3cbbd3936b2ec0a2,
    0x3cbbf1dc9b81ae83,
    0x3cbc10486cec16a0,
    0x3cbc2ed7e5f07a2d,
    0x3cbc4d8c136e0d1c,
    0x3cbc6c6608ec8705,
    0x3cbc8b66e0eba617,
    0x3cbcaa8fbd36a2ab,
    0x3cbcc9e1c73bd690,
    0x3cbce95e3068e037,
    0x3cbd0906328b8f6e,
    0x3cbd28db1037ef20,
    0x3cbd48de1533c647,
    0x3cbd691096e7f123,
    0x3cbd8973f4d7fba5,
    0x3cbdaa0999206e70,
    0x3cbdcad2f8fc490e,
    0x3cbdebd195522e37,
    0x3cbe0d06fb49d21c,
    0x3cbe2e74c4ea46f6,
    0x3cbe501c99c1d188,
    0x3cbe72002f97fe25,
    0x3cbe94214b2abf0a,
    0x3cbeb681c0f76f08,
    0x3cbed9237610a73a,
    0x3cbefc086101eca9,
    0x3cbf1f328ac25321,
    0x3cbf42a40fb74d6d,
    0x3cbf665f20c90168,
    0x3cbf8a6604899782,
    0x3cbfaebb187122bf,
    0x3cbfd360d22fe785,
    0x3cbff859c118f60b,
    0x3cc00ed447d3a075,
    0x3cc021a8028fc947,
    0x3cc034a983a902ab,
    0x3cc047da4e3ef5c7,
    0x3cc05b3bf6adb37e,
    0x3cc06ed023a72668,
    0x3cc082988f632e17,
    0x3cc0969708e8a254,
    0x3cc0aacd7571c0c4,
    0x3cc0bf3dd1eed448,
    0x3cc0d3ea34aa3d30,
    0x3cc0e8d4cf116593,
    0x3cc0fdffefa69fb6,
    0x3cc1136e04207041,
    0x3cc129219bbb5d35,
    0x3cc13f1d69c4096d,
    0x3cc1556448602e3b,
    0x3cc16bf93b9deef3,
    0x3cc182df74d21261,
    0x3cc19a1a564eebac,
    0x3cc1b1ad777f2f8e,
    0x3cc1c99ca971a694,
    0x3cc1e1ebfbe4ae39,
    0x3cc1fa9fc2e2d901,
    0x3cc213bc9d04cc81,
    0x3cc22d477a6fd3ee,
    0x3cc24745a4ac9c24,
    0x3cc261bcc77658e0,
    0x3cc27cb2faa8592e,
    0x3cc2982ecd770e78,
    0x3cc2b437532a0a52,
    0x3cc2d0d43196db97,
    0x3cc2ee0db1a978f5,
    0x3cc30becd256aeee,
    0x3cc32a7b5e68a4a3,
    0x3cc349c405ae12a3,
    0x3cc369d27a33a840,
    0x3cc38ab39256410a,
    0x3cc3ac7570ae88fa,
    0x3cc3cf27b31704a6,
    0x3cc3f2dbaa60f475,
    0x3cc417a49cb9e5da,
    0x3cc43d9815545e94,
    0x3cc464ce44a73a15,
    0x3cc48d62759c43bc,
    0x3cc4b7739d6b5a27,
    0x3cc4e3250dcd8902,
    0x3cc5109f53e9ac41,
    0x3cc54011523a7e42,
    0x3cc571b1a94ae41b,
    0x3cc5a5c08b718dd9,
    0x3cc5dc8a243ad0fe,
    0x3cc61669cf861e4c,
    0x3cc653ce7b006aea,
    0x3cc69540be9fe5c3,
    0x3cc6db6b8d09e232,
    0x3cc72728f05f7a34,
    0x3cc7799556090673,
    0x3cc7d42df4d6ce8c,
    0x3cc839030529f234,
    0x3cc8ab0fbfaa7c14,
    0x3cc92ee0946f4496,
    0x3cc9cbee014057ab,
    0x3cca8fdc7894775a,
    0x3ccb981f3878fdb1,
    0x3ccd3bb48209ad33,
];

/// numpy's SeedSequence(entropy=seed).generate_state(n_words, uint32).
fn seed_sequence(seed: u64, n_words: usize) -> Vec<u32> {
    let mut entropy = vec![seed as u32];
    if seed >> 32 != 0 {
        entropy.push((seed >> 32) as u32);
    }
    seed_sequence_entropy(&entropy, n_words)
}

/// numpy's SeedSequence(entropy=words).generate_state(n_words, uint32), the entropy as its uint32 words (a list
/// of small ints, e.g. default_rng([seed, 1]): [seed, 1]).
fn seed_sequence_entropy(entropy: &[u32], n_words: usize) -> Vec<u32> {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_L: u32 = 0xca01_f9dd;
    const MIX_R: u32 = 0x4973_f715;
    let mut hc = INIT_A;
    let mut hashmix = |v: u32| {
        let mut v = v ^ hc;
        hc = hc.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hc);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let h = hashmix(pool[src]);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    let mut hb = INIT_B;
    (0..n_words)
        .map(|i| {
            let mut d = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            d = d.wrapping_mul(hb);
            d ^ (d >> 16)
        })
        .collect()
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self::from_words(seed_sequence(seed, 8))
    }

    /// np.random.default_rng(list_of_small_ints), e.g. default_rng([seed, 1]): the list as entropy words.
    pub fn from_entropy(entropy: &[u32]) -> Self {
        Self::from_words(seed_sequence_entropy(entropy, 8))
    }

    fn from_words(w: Vec<u32>) -> Self {
        let v: Vec<u64> = (0..4)
            .map(|i| w[2 * i] as u64 | (w[2 * i + 1] as u64) << 32)
            .collect();
        let (initstate, initseq) = (
            (v[0] as u128) << 64 | v[1] as u128,
            (v[2] as u128) << 64 | v[3] as u128,
        );
        let mut r = Self {
            state: 0,
            inc: initseq << 1 | 1,
            ki: [0; 256],
            fi: [0.0; 256],
        };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        // the ziggurat's ki and fi from its widths (dn_i = wi_i * 2^52)
        let m = 2f64.powi(52);
        let dn: Vec<f64> = WI.iter().map(|b| f64::from_bits(*b) * m).collect();
        r.ki[0] = ((ZIG_R / dn[0]) * m) as u64;
        for i in (1..=254).rev() {
            r.ki[i + 1] = ((dn[i] / dn[i + 1]) * m) as u64;
            r.fi[i] = (-0.5 * dn[i] * dn[i]).exp();
        }
        r.fi[0] = 1.0;
        r.fi[255] = (-0.5 * ZIG_R * ZIG_R).exp();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    /// bit_generator.random_raw()
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let (hi, lo) = ((self.state >> 64) as u64, self.state as u64);
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    /// rng.random(): [0, 1)
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// rng.uniform(low, high)
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    /// rng.standard_normal()
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let r = self.next_u64();
            let idx = (r & 0xff) as usize;
            let r = r >> 8;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * f64::from_bits(WI[idx]);
            if r & 1 == 1 {
                x = -x;
            }
            if rabs < self.ki[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIG_INV_R * (-self.random()).ln_1p();
                    let yy = -(-self.random()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 {
                            -(ZIG_R + xx)
                        } else {
                            ZIG_R + xx
                        };
                    }
                }
            } else if (self.fi[idx - 1] - self.fi[idx]) * self.random() + self.fi[idx] < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }
}

pub struct Sim {
    pub walls: Vec<Segment>,
    pub pose: [f64; 3],
    pub v: f64,
    pub w: f64,
    pub rng: Rng,
    pub noise: f64,
    pub radius: f64,
    pub lag_s: f64,
    pub w_lag_s: f64,
    pub fov_deg: f64,
    pub closest: f64,
    pub max_range: f64,
    pub near_tol: f64,
}

impl Sim {
    /// Python's Sim(walls, pose, seed, noise) with the other defaults.
    pub fn new(walls: Vec<Segment>, pose: [f64; 3], seed: u64, noise: f64) -> Self {
        Self {
            walls,
            pose,
            v: 0.0,
            w: 0.0,
            rng: Rng::new(seed),
            noise,
            radius: 0.13,
            lag_s: 0.15,
            w_lag_s: 0.15,
            fov_deg: 35.0,
            closest: 0.47,
            max_range: 2.5,
            near_tol: 0.05,
        }
    }

    /// Distance from the robot centre to the nearest wall along a fixed-frame direction (rad); inf if none.
    pub fn ray_range(&self, angle: f64) -> f64 {
        // separate cos / sin calls, as numpy (see navette_runtime::numpy::cos_sin)
        let (c, s) = navette_runtime::numpy::cos_sin(angle);
        let d = [c, s];
        let mut best = f64::INFINITY;
        for wl in &self.walls {
            let a = [wl[0] - self.pose[0], wl[1] - self.pose[1]];
            let e = [wl[2] - wl[0], wl[3] - wl[1]];
            let den = d[0] * e[1] - d[1] * e[0];
            let t = (a[0] * e[1] - a[1] * e[0]) / den;
            let u = (a[0] * d[1] - a[1] * d[0]) / den;
            if den != 0.0 && t > 0.0 && (0.0..=1.0).contains(&u) && t < best {
                best = t;
            }
        }
        best
    }

    /// The scan from the current pose; closest, max_range: this frame's instead of the simulator's.
    pub fn scan_with(&mut self, closest: Option<f64>, max_range: Option<f64>) -> Scan {
        let closest = closest.unwrap_or(self.closest);
        let max_range = max_range.unwrap_or(self.max_range);
        let b = bearing_deg();
        let k: Vec<usize> = (0..N_SECTORS).filter(|&i| b[i].abs() < self.fov_deg).collect();
        let mut d: Vec<f64> = k
            .iter()
            .map(|&i| {
                SUB_RAYS_DEG
                    .iter()
                    .map(|s| self.ray_range(self.pose[2] + (b[i] + s).to_radians()))
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        if self.noise != 0.0 {
            for x in d.iter_mut() {
                let z = self.rng.standard_normal();
                *x = (*x + self.noise * *x * *x * z).max(0.02);
            }
        }
        let floor: Vec<f64> = d.iter().map(|x| x.max(closest).min(max_range)).collect();
        scan_arrays(&k, &floor, closest, max_range, self.near_tol)
    }

    pub fn scan(&mut self) -> Scan {
        self.scan_with(None, None)
    }

    /// Advance by dt (s) under the command. Returns the forward acceleration (m/s^2).
    pub fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        let k = 1.0 - (-dt / self.lag_s).exp();
        let k_w = if self.w_lag_s == self.lag_s {
            k
        } else {
            1.0 - (-dt / self.w_lag_s).exp()
        };
        let v_old = self.v;
        self.v += k * (v_cmd - self.v);
        self.w += k_w * (w_cmd - self.w);
        self.pose[2] += self.w * dt;
        let (c, s) = navette_runtime::numpy::cos_sin(self.pose[2]);
        self.pose[0] += self.v * dt * c;
        self.pose[1] += self.v * dt * s;
        (self.v - v_old) / dt
    }

    /// Distance from the robot centre to the nearest wall (m).
    pub fn clearance(&self) -> f64 {
        let p = self.pose;
        let mut best = f64::INFINITY;
        for wl in &self.walls {
            let (a, e) = ([wl[0], wl[1]], [wl[2] - wl[0], wl[3] - wl[1]]);
            let u =
                (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
            let d = ((a[0] + u * e[0]) - p[0]).hypot((a[1] + u * e[1]) - p[1]);
            best = best.min(d);
        }
        best
    }

    pub fn collided(&self) -> bool {
        self.clearance() < self.radius
    }
}

pub const DT: f64 = 1.0 / 8.7;
pub const CAM_H: f64 = 0.35;
pub const GLANCE_CAM_H: f64 = 0.33;
pub const GLANCE_CLOSEST: f64 = 0.15;
pub const GLANCE_RANGE: f64 = 0.6;
pub const GLANCE_FRAMES: usize = 2;
pub const GLANCE_AGAIN_M: f64 = 0.2;

/// What a step function returns.
#[derive(Clone, Copy, Debug)]
pub struct StepOut {
    pub v: f64,
    pub w: f64,
    pub finished: bool,
    pub blind_stop: bool,
}

#[derive(Clone, Debug)]
pub struct SimFrame {
    /// "step" or "observe"
    pub op: &'static str,
    pub t: f64,
    pub pose: [f64; 3],
    pub scan: Scan,
    pub closest: f64,
    pub max_range: f64,
    pub cam_h: f64,
    pub out: Option<StepOut>,
}

#[derive(Clone, Copy, Debug)]
pub struct Summary {
    pub min_clearance: f64,
    pub travelled: f64,
    pub finished_at: Option<usize>,
    pub collided: bool,
}

/// step(t, dt, pose, scan, cam_h, a, v, w, v_prev)
pub type StepFn<'a> = dyn FnMut(f64, f64, [f64; 3], &Scan, f64, f64, f64, f64, f64) -> StepOut + 'a;
/// observe(t, pose, scan, cam_h)
pub type ObserveFn<'a> = dyn FnMut(f64, [f64; 3], &Scan, f64) + 'a;

/// What `run` drives: a Sim, or a Sim with its scan or its motion changed (Python: a subclass of Sim
/// overriding scan() or step()).
pub trait World {
    fn sim(&self) -> &Sim;
    fn sim_mut(&mut self) -> &mut Sim;
    fn scan_with(&mut self, closest: Option<f64>, max_range: Option<f64>) -> Scan {
        self.sim_mut().scan_with(closest, max_range)
    }
    fn step(&mut self, v_cmd: f64, w_cmd: f64, dt: f64) -> f64 {
        self.sim_mut().step(v_cmd, w_cmd, dt)
    }
}

impl World for Sim {
    fn sim(&self) -> &Sim {
        self
    }
    fn sim_mut(&mut self) -> &mut Sim {
        self
    }
}

/// The closed loop (Python's `run`): see sim2d.py.
pub fn run(
    world: &mut dyn World,
    step: &mut StepFn,
    mut observe: Option<&mut ObserveFn>,
    steps: usize,
    dt: f64,
    extra_steps: usize,
    delay: usize,
) -> (Vec<SimFrame>, Summary) {
    let mut frames = Vec::new();
    let mut k = 0usize;
    let (mut a, mut v_prev) = (0.0, 0.0);
    let (mut glanced_at, mut finished_at, mut stop_at): (Option<[f64; 2]>, Option<usize>, usize) =
        (None, None, steps);
    let (mut min_clearance, mut travelled) = (world.sim().clearance(), 0.0);
    let mut late: std::collections::VecDeque<(f64, f64)> = std::iter::repeat_n((0.0, 0.0), delay).collect();
    let mut advance = |world: &mut dyn World, a: &mut f64, v: f64, w: f64| {
        late.push_back((v, w));
        let (vc, wc) = late.pop_front().expect("one at least");
        *a = world.step(vc, wc, dt);
        let sim = world.sim();
        min_clearance = min_clearance.min(sim.clearance());
        travelled += sim.v.abs() * dt;
    };
    let mut n = 0;
    while n < stop_at {
        let (pose, scan) = (world.sim().pose, world.scan_with(None, None));
        let sim = world.sim();
        let t = k as f64 * dt;
        let out = step(t, dt, pose, &scan, CAM_H, a, sim.v, sim.w, v_prev);
        frames.push(SimFrame {
            op: "step",
            t,
            pose,
            scan,
            closest: sim.closest,
            max_range: sim.max_range,
            cam_h: CAM_H,
            out: Some(out),
        });
        k += 1;
        n += 1;
        if out.finished && finished_at.is_none() {
            finished_at = Some(n - 1);
            stop_at = steps.min(n + extra_steps);
        }
        let moved = glanced_at.is_none_or(|g| (g[0] - pose[0]).hypot(g[1] - pose[1]) >= GLANCE_AGAIN_M);
        if let (Some(obs), true, true) = (observe.as_mut(), out.blind_stop, moved) {
            glanced_at = Some([pose[0], pose[1]]);
            for _ in 0..GLANCE_FRAMES {
                advance(world, &mut a, 0.0, 0.0);
                let (pose, scan) = (
                    world.sim().pose,
                    world.scan_with(Some(GLANCE_CLOSEST), Some(GLANCE_RANGE)),
                );
                obs(k as f64 * dt, pose, &scan, GLANCE_CAM_H);
                frames.push(SimFrame {
                    op: "observe",
                    t: k as f64 * dt,
                    pose,
                    scan,
                    closest: GLANCE_CLOSEST,
                    max_range: GLANCE_RANGE,
                    cam_h: GLANCE_CAM_H,
                    out: None,
                });
                k += 1;
            }
            v_prev = 0.0;
            advance(world, &mut a, 0.0, 0.0);
        } else {
            v_prev = out.v;
            advance(world, &mut a, out.v, out.w);
        }
    }
    let collided = min_clearance < world.sim().radius;
    (
        frames,
        Summary {
            min_clearance,
            travelled,
            finished_at,
            collided,
        },
    )
}
