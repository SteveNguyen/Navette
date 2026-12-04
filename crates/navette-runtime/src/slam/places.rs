//! Port of slam/places.py: place recognition from camera images (docs/SLAM.md, version 2): ORB features, a
//! binary bag-of-words vocabulary (DBoW-like), TF-IDF retrieval, geometric verification, and multi-view voting.
//! See the Python module's docstring for the why and the measured settings.
//!
//! OpenCV's calls are navette-vision's (`orb`, `matcher`, `fundamental`, `homography`, `kmeans`) and
//! `rays::undistort_points`. The TF-IDF index is computed as numpy does in float32 (its pairwise sums), except
//! the two BLAS products (the query vector's norm and the similarity matrix-vector product), summed here in f64
//! and rounded: a few float32 ulps from numpy's (DIFFERENCES.md, "Image relocalisation").

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use navette_vision::image::Gray;
use navette_vision::matcher::{bf_match, knn_match2};
use navette_vision::orb::{detect_and_compute, OrbParams};

use crate::numpy::{argsort_quick, median, pairwise_sum, py_hypot, Generator};
use crate::rays::{undistort_points, DEFAULT_CRITERIA};
use crate::slam::{wrap, Pose3};

pub use navette_vision::orb::{Desc, Kp};

pub const N_FEATURES: usize = 500;
pub const DESC_BYTES: usize = 32;
/// XFeat descriptors (slam::xfeat).
pub const XDESC_DIM: usize = 64;

/// An XFeat descriptor, int8 (unit descriptor x 127).
pub type XDesc = [i8; XDESC_DIM];

/// An image's XFeat features (slam::xfeat): keypoints (px) and int8 descriptors, best first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XFeatures {
    pub kps: Vec<[f32; 2]>,
    pub descs: Vec<XDesc>,
}

impl XFeatures {
    pub fn len(&self) -> usize {
        self.kps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kps.is_empty()
    }
}

/// A camera at capture (PlaceDB.atts): its 'up' in the camera frame (3), its height above the floor (m), its
/// horizontal offset from the base pose (forward, left m).
pub type Attitude = [f64; 6];

#[derive(Clone, Debug, PartialEq)]
pub struct PlaceParams {
    /// candidates verified per view
    pub top_k: usize,
    /// descriptor ratio test
    pub ratio: f64,
    /// fundamental matrix RANSAC threshold (px)
    pub ransac_px: f64,
    /// a view's candidate counts as a vote from this many inliers
    pub min_inliers: usize,
    /// votes of one place: within this distance ...
    pub cluster_m: f64,
    /// ... and heading
    pub cluster_deg: f64,
    /// an accepted place: at least this many agreeing views (offline measures: places.py)
    pub min_votes: usize,
    /// the best cluster must have MORE than this many times the votes of the next
    pub min_margin: f64,
}

impl Default for PlaceParams {
    fn default() -> Self {
        Self {
            top_k: 10,
            ratio: 0.8,
            ransac_px: 2.0,
            min_inliers: 30,
            cluster_m: 1.0,
            cluster_deg: 25.0,
            min_votes: 4,
            min_margin: 2.0,
        }
    }
}

/// A vote (places.py's tuple (x, y, theta, inliers, entry, view index)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vote {
    pub x: f64,
    pub y: f64,
    pub theta: f64,
    pub weight: f64,
    pub entry: usize,
    pub view: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaceResult {
    pub accepted: bool,
    pub reason: String,
    /// anchor pose (x, y, theta) in the map frame
    pub pose: Option<Pose3>,
    /// views with a verified candidate
    pub votes: usize,
    /// votes in the best cluster
    pub cluster: usize,
    /// votes in the next one
    pub second: usize,
    /// database entries of the best cluster's votes
    pub entries: Vec<usize>,
    /// every vote
    pub all_votes: Vec<Vote>,
}

fn orb_params(n_features: usize) -> OrbParams {
    OrbParams {
        n_features,
        scale_factor: 1.2,
        n_levels: 8,
        fast_threshold: 10,
        ..OrbParams::default()
    }
}

/// (keypoints (N, 2) px, descriptors (N, 32)) of a grayscale image (N may be 0): cv2.ORB_create(nfeatures,
/// scaleFactor=1.2, nlevels=8, fastThreshold=10).detectAndCompute.
pub fn orb_features(gray: &Gray, n_features: usize) -> (Vec<Kp>, Vec<Desc>) {
    detect_and_compute(gray, &orb_params(n_features))
}

/// np.unpackbits(d, axis=1) of one descriptor, as float32 (bit order: most significant first).
fn unpack_bits(d: &Desc) -> Vec<f32> {
    d.iter()
        .flat_map(|&b| (0..8).rev().map(move |k| ((b >> k) & 1) as f32))
        .collect()
}

/// np.packbits(c >= 0.5) of a centre of 256 values.
fn pack_bits(c: &[f32]) -> Desc {
    let mut out = [0u8; DESC_BYTES];
    for (i, &v) in c.iter().enumerate().take(8 * DESC_BYTES) {
        if v >= 0.5 {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

/// Binary vocabulary (k, 32) from ORB descriptors: k-means on the unpacked bits (k-means++ start, 2 attempts),
/// centres rounded to bits (k-majority). The 60000-descriptor sample is numpy's (default_rng(seed).choice).
pub fn train_vocabulary(descriptors: &[Desc], k: usize, iters: usize, seed: u64) -> Vec<Desc> {
    let mut rng = Generator::new(seed as u128);
    let idx = rng.choice_without_replacement(descriptors.len(), descriptors.len().min(60000));
    let x: Vec<Vec<f32>> = idx.iter().map(|&i| unpack_bits(&descriptors[i])).collect();
    let centres = navette_vision::kmeans::kmeans_pp(&x, k, iters, 1e-3, 2, seed);
    centres.iter().map(|c| pack_bits(c)).collect()
}

/// The vocabulary training CLI (`python -m navette.slam.places`), offline: the images' paths already listed
/// and sorted (the CLI's recursive glob of .jpg / .png), masks excluded here (a name ending in _<letters>), at
/// most max_images of them (numpy's default_rng(0) sample), read with `read_gray`. Returns (the vocabulary,
/// descriptors used, images used).
pub fn train_from_images(
    files: &[String],
    k: usize,
    max_images: usize,
    read_gray: impl Fn(&str) -> Option<Gray>,
) -> Result<(Vocabulary, usize, usize), String> {
    let files: Vec<&String> = files
        .iter()
        .filter(|f| {
            let base = Path::new(f.as_str())
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let stem = base.rsplit_once('.').map(|(a, _)| a).unwrap_or(&base);
            let last = stem.rsplit('_').next().unwrap_or(stem);
            // Python's str.isalpha(): not empty, letters only
            !(!last.is_empty() && last.chars().all(char::is_alphabetic))
        })
        .collect();
    let mut rng = Generator::new(0);
    let mut pick = rng.choice_without_replacement(files.len(), files.len().min(max_images));
    pick.sort_unstable();
    let mut d = Vec::new();
    for &i in &pick {
        let g = read_gray(files[i]).ok_or_else(|| format!("{}: not an image", files[i]))?;
        d.extend(orb_features(&g, N_FEATURES).1);
    }
    let n = d.len();
    Ok((Vocabulary::new(train_vocabulary(&d, k, 10, 0)), n, pick.len()))
}

/// The binary vocabulary: K words (32-byte bit patterns); a descriptor's word = the nearest by Hamming distance.
#[derive(Clone, Debug, PartialEq)]
pub struct Vocabulary {
    pub words: Vec<Desc>,
    pub k: usize,
}

impl Vocabulary {
    pub fn new(words: Vec<Desc>) -> Self {
        let k = words.len();
        Self { words, k }
    }

    /// np.load(path)["words"].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let a = npy::read_npz_array(path.as_ref(), "words")?;
        let (shape, data) = a.to_u8()?;
        if shape.len() != 2 || shape[1] != DESC_BYTES {
            return Err(format!(
                "{}: words of shape {shape:?}, not (k, 32)",
                path.as_ref().display()
            ));
        }
        Ok(Self::new(
            data.chunks(DESC_BYTES)
                .map(|c| c.try_into().expect("32 bytes"))
                .collect(),
        ))
    }

    /// np.savez_compressed(path, words=words).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let data: Vec<u8> = self.words.iter().flatten().copied().collect();
        let a = NdArray::new(vec![self.k, DESC_BYTES], ArrayData::U8(data));
        npy::write_npz(path.as_ref(), &[("words", &a)], true)
    }

    /// Word counts (k,) float32 of the descriptors (nearest word by Hamming distance).
    pub fn histogram(&self, descriptors: &[Desc]) -> Vec<f32> {
        let mut h = vec![0f32; self.k];
        if descriptors.is_empty() {
            return h;
        }
        for m in bf_match(descriptors, &self.words) {
            h[m.train] += 1.0;
        }
        h
    }
}

/// The good matches (query, train) of a ratio test (places.py: `a.distance < ratio * b.distance` over the
/// knnMatch pairs).
fn ratio_matches(d1: &[Desc], d2: &[Desc], ratio: f64) -> Vec<(usize, usize)> {
    knn_match2(d1, d2)
        .into_iter()
        .filter(|x| x.len() == 2 && (x[0].distance as f64) < ratio * x[1].distance as f64)
        .map(|x| (x[0].query, x[0].train))
        .collect()
}

/// Inliers of a RANSAC fundamental matrix over the ratio-test descriptor matches of two images.
pub fn verify(kp1: &[Kp], d1: &[Desc], kp2: &[Kp], d2: &[Desc], p: &PlaceParams) -> usize {
    if d1.len() < 8 || d2.len() < 8 {
        return 0;
    }
    let good = ratio_matches(d1, d2, p.ratio);
    if good.len() < 8 {
        return 0;
    }
    let a: Vec<[f32; 2]> = good.iter().map(|&(q, _)| kp1[q]).collect();
    let b: Vec<[f32; 2]> = good.iter().map(|&(_, t)| kp2[t]).collect();
    match navette_vision::fundamental::find_fundamental_ransac(&a, &b, p.ransac_px, 0.99) {
        Some((_, mask)) => mask.iter().filter(|&&m| m).count(),
        None => 0,
    }
}

/// The normalised TF-IDF matrix (n x k, row-major) and the idf (k,).
#[derive(Clone, Debug)]
struct Index {
    m: Vec<f32>,
    idf: Vec<f32>,
}

/// Map keyframe images: pose (x, y, camera heading) in the map frame, ORB keypoints / descriptors, word
/// histograms, and optionally XFeat features, the camera attitude at capture and the landmarks
/// (slam::georeloc). add() at any time; query() after.
#[derive(Clone, Debug)]
pub struct PlaceDB {
    pub vocab: Arc<Vocabulary>,
    pub poses: Vec<Pose3>,
    pub kps: Vec<Vec<Kp>>,
    pub descs: Vec<Vec<Desc>>,
    /// shared with the database extended from (Python reuses the arrays)
    pub hists: Vec<Arc<Vec<f32>>>,
    pub tags: Vec<f64>,
    /// per entry: its XFeat features, or None
    pub xfs: Vec<Option<XFeatures>>,
    /// per entry: the camera at capture, or None
    pub atts: Vec<Option<Attitude>>,
    /// per entry: the world point of each XFeat keypoint (NaN: none), or None
    pub lms: Vec<Option<Vec<[f32; 3]>>>,
    index: OnceLock<Index>,
}

/// One entry of a PlaceDB, for `add` (places.py's add() arguments).
#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub pose: Pose3,
    pub kp: Vec<Kp>,
    pub desc: Vec<Desc>,
    /// a number to find the image again (its capture time); NaN: none
    pub tag: f64,
    /// its word histogram if already known
    pub hist: Option<Arc<Vec<f32>>>,
    pub xf: Option<XFeatures>,
    pub att: Option<Attitude>,
    pub lm: Option<Vec<[f32; 3]>>,
}

impl Entry {
    pub fn new(pose: Pose3, kp: Vec<Kp>, desc: Vec<Desc>) -> Self {
        Self {
            pose,
            kp,
            desc,
            tag: f64::NAN,
            ..Self::default()
        }
    }
}

impl PlaceDB {
    pub fn new(vocab: Arc<Vocabulary>) -> Self {
        Self {
            vocab,
            poses: Vec::new(),
            kps: Vec::new(),
            descs: Vec::new(),
            hists: Vec::new(),
            tags: Vec::new(),
            xfs: Vec::new(),
            atts: Vec::new(),
            lms: Vec::new(),
            index: OnceLock::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.poses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.poses.is_empty()
    }

    /// Every entry has its XFeat features (a map saved before them has none).
    pub fn has_xfeat(&self) -> bool {
        !self.is_empty() && self.xfs.iter().all(Option::is_some)
    }

    /// Some entry has landmarks (georeloc::build_landmarks): the PnP relocalisation can run.
    pub fn has_landmarks(&self) -> bool {
        self.lms.iter().any(Option::is_some)
    }

    /// Adds an entry; returns its index.
    pub fn add(&mut self, e: Entry) -> usize {
        let hist = e.hist.unwrap_or_else(|| Arc::new(self.vocab.histogram(&e.desc)));
        self.poses.push(e.pose);
        self.kps.push(e.kp);
        self.descs.push(e.desc);
        self.hists.push(hist);
        self.tags.push(e.tag);
        self.xfs.push(e.xf);
        self.atts.push(e.att);
        self.lms.push(e.lm);
        self.index = OnceLock::new();
        self.poses.len() - 1
    }

    /// Append another database's entries, their poses and landmarks moved by T (map <- its frame); histograms
    /// reused.
    pub fn extend(&mut self, other: &PlaceDB, t: Pose3) {
        let (c, s) = (t[2].cos(), t[2].sin());
        for i in 0..other.len() {
            let [x, y, h] = other.poses[i];
            let lm = other.lms[i].as_ref().map(|lm| {
                // np.c_ of float64 columns, stored back as float32 by add()
                lm.iter()
                    .map(|p| {
                        let (px, py) = (p[0] as f64, p[1] as f64);
                        [
                            (t[0] + c * px - s * py) as f32,
                            (t[1] + s * px + c * py) as f32,
                            p[2],
                        ]
                    })
                    .collect()
            });
            self.add(Entry {
                pose: [t[0] + c * x - s * y, t[1] + s * x + c * y, h + t[2]],
                kp: other.kps[i].clone(),
                desc: other.descs[i].clone(),
                tag: other.tags[i],
                hist: Some(other.hists[i].clone()),
                xf: other.xfs[i].clone(),
                att: other.atts[i],
                lm,
            });
        }
    }

    /// The TF-IDF index, as numpy computes it in float32: idf = float32(log(n / max(df, 1))) (log in f64),
    /// m = h * idf, rows divided by max(their norm, 1e-9) (numpy's pairwise sums: bit for bit).
    fn tfidf(&self) -> &Index {
        self.index.get_or_init(|| {
            let (n, k) = (self.len(), self.vocab.k);
            let mut idf = vec![0f32; k];
            for (j, w) in idf.iter_mut().enumerate() {
                let df = self.hists.iter().filter(|h| h[j] > 0.0).count().max(1);
                *w = ((n.max(1) as f64) / df as f64).ln() as f32;
            }
            let mut m = Vec::with_capacity(n * k);
            for h in &self.hists {
                let row: Vec<f32> = h.iter().zip(&idf).map(|(&a, &b)| a * b).collect();
                let sq: Vec<f32> = row.iter().map(|&x| x * x).collect();
                let norm = pairwise_sum(&sq).sqrt().max(1e-9f32);
                m.extend(row.iter().map(|&x| x / norm));
            }
            Index { m, idf }
        })
    }

    /// The similarity (float32) of every entry to the descriptors' words (places.py's `sim` before the mask).
    pub fn similarities(&self, desc: &[Desc]) -> Vec<f32> {
        let ix = self.tfidf();
        let k = self.vocab.k;
        let mut v: Vec<f32> = self
            .vocab
            .histogram(desc)
            .iter()
            .zip(&ix.idf)
            .map(|(&a, &b)| a * b)
            .collect();
        // np.linalg.norm of a vector: BLAS sdot; here summed in f64, rounded to float32 (DIFFERENCES.md)
        let norm = ((v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() as f32).sqrt() as f64).max(1e-9);
        let d = norm as f32;
        for x in v.iter_mut() {
            *x /= d;
        }
        // m @ v: BLAS sgemv; here summed in f64, rounded to float32
        (0..self.len())
            .map(|i| {
                ix.m[i * k..(i + 1) * k]
                    .iter()
                    .zip(&v)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32
            })
            .collect()
    }

    /// The top_k entries by TF-IDF similarity of the ORB descriptors' words (mask: usable entries), most similar
    /// first (numpy's argsort order: its quicksort, ties included).
    pub fn retrieve(&self, desc: &[Desc], top_k: usize, mask: Option<&[bool]>) -> Vec<usize> {
        if self.is_empty() || desc.is_empty() {
            return Vec::new();
        }
        let neg: Vec<f32> = self
            .similarities(desc)
            .into_iter()
            .enumerate()
            .map(|(i, s)| match mask {
                Some(mk) if !mk[i] => f32::INFINITY, // -(-inf)
                _ => -s,
            })
            .collect();
        argsort_quick(&neg)
            .into_iter()
            .take(top_k)
            .filter(|&i| neg[i].is_finite())
            .collect()
    }

    /// [(entry, inliers)] of the top_k entries by TF-IDF similarity (mask: usable entries), best verified first.
    pub fn query(
        &self,
        kp: &[Kp],
        desc: &[Desc],
        p: &PlaceParams,
        mask: Option<&[bool]>,
    ) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self
            .retrieve(desc, p.top_k, mask)
            .into_iter()
            .map(|i| (i, verify(kp, desc, &self.kps[i], &self.descs[i], p)))
            .collect();
        out.sort_by_key(|e| std::cmp::Reverse(e.1)); // stable, as Python's sorted
        out
    }

    /// The database as flat arrays (map save), with places.py's names and dtypes: place_poses (n, 3) f64,
    /// place_counts (n,) i64, place_kps (sum, 2) f32, place_descs (sum, 32) u8, place_tags (n,) f64; with XFeat
    /// features place_xcounts (n,) i64 (-1: none), place_xkps f32, place_xdescs i8, with landmarks place_xlms
    /// (one row per XFeat keypoint, NaN: none) f32; with attitudes place_atts (n, 6) f64 (NaN rows: unknown).
    pub fn arrays(&self) -> BTreeMap<String, NdArray> {
        let n = self.len();
        let mut out = BTreeMap::new();
        out.insert(
            "place_poses".into(),
            NdArray::new(
                vec![n, 3],
                ArrayData::F64(self.poses.iter().flatten().copied().collect()),
            ),
        );
        out.insert(
            "place_counts".into(),
            NdArray::new(
                vec![n],
                ArrayData::I64(self.kps.iter().map(|k| k.len() as i64).collect()),
            ),
        );
        let nk: usize = self.kps.iter().map(Vec::len).sum();
        out.insert(
            "place_kps".into(),
            NdArray::new(
                vec![nk, 2],
                ArrayData::F32(self.kps.iter().flatten().flatten().copied().collect()),
            ),
        );
        out.insert(
            "place_descs".into(),
            NdArray::new(
                vec![nk, DESC_BYTES],
                ArrayData::U8(self.descs.iter().flatten().flatten().copied().collect()),
            ),
        );
        out.insert(
            "place_tags".into(),
            NdArray::new(vec![n], ArrayData::F64(self.tags.clone())),
        );
        if self.xfs.iter().any(Option::is_some) {
            let xs: Vec<&XFeatures> = self.xfs.iter().flatten().collect();
            let nx: usize = xs.iter().map(|x| x.len()).sum();
            out.insert(
                "place_xcounts".into(),
                NdArray::new(
                    vec![n],
                    ArrayData::I64(
                        self.xfs
                            .iter()
                            .map(|x| x.as_ref().map_or(-1, |x| x.len() as i64))
                            .collect(),
                    ),
                ),
            );
            out.insert(
                "place_xkps".into(),
                NdArray::new(
                    vec![nx, 2],
                    ArrayData::F32(xs.iter().flat_map(|x| x.kps.iter().flatten()).copied().collect()),
                ),
            );
            out.insert(
                "place_xdescs".into(),
                NdArray::new(
                    vec![nx, XDESC_DIM],
                    ArrayData::I8(
                        xs.iter()
                            .flat_map(|x| x.descs.iter().flatten())
                            .copied()
                            .collect(),
                    ),
                ),
            );
            if self.has_landmarks() {
                let mut lms = Vec::with_capacity(3 * nx);
                for (x, lm) in self.xfs.iter().zip(&self.lms) {
                    let Some(x) = x else { continue };
                    match lm {
                        Some(lm) => lms.extend(lm.iter().flatten().copied()),
                        None => lms.extend(std::iter::repeat_n(f32::NAN, 3 * x.len())),
                    }
                }
                out.insert(
                    "place_xlms".into(),
                    NdArray::new(vec![nx, 3], ArrayData::F32(lms)),
                );
            }
        }
        if self.atts.iter().any(Option::is_some) {
            out.insert(
                "place_atts".into(),
                NdArray::new(
                    vec![n, 6],
                    ArrayData::F64(
                        self.atts
                            .iter()
                            .flat_map(|a| a.unwrap_or([f64::NAN; 6]))
                            .collect(),
                    ),
                ),
            );
        }
        out
    }

    /// The database of a map's arrays (`arrays`' names; any numeric dtype; histograms recomputed with vocab).
    pub fn from_arrays(vocab: Arc<Vocabulary>, a: &BTreeMap<String, NdArray>) -> Result<Self, String> {
        let get = |k: &str| a.get(k).ok_or_else(|| format!("map arrays: no {k}"));
        let poses = get("place_poses")?.to_f64()?;
        let n_img = poses.len() / 3;
        let counts = get("place_counts")?.to_i64()?;
        let kps = get("place_kps")?.to_f32()?;
        let (_, descs) = get("place_descs")?.to_u8()?;
        let tags = match a.get("place_tags") {
            Some(t) => t.to_f64()?,
            None => vec![f64::NAN; n_img],
        };
        let has_x = a.contains_key("place_xcounts");
        let xcounts = if has_x {
            get("place_xcounts")?.to_i64()?
        } else {
            vec![-1; n_img]
        };
        let (xkps, xdescs) = if has_x {
            (get("place_xkps")?.to_f32()?, get("place_xdescs")?.to_i8()?)
        } else {
            (Vec::new(), Vec::new())
        };
        let xlms = match a.get("place_xlms") {
            Some(x) => Some(x.to_f32()?),
            None => None,
        };
        let atts = match a.get("place_atts") {
            Some(x) => x.to_f64()?,
            None => vec![f64::NAN; 6 * n_img],
        };
        let mut db = Self::new(vocab);
        let (mut start, mut xstart) = (0usize, 0usize);
        for i in 0..n_img {
            let n = counts[i] as usize;
            let xn = xcounts[i];
            let (mut xf, mut lm) = (None, None);
            if xn >= 0 {
                let xn = xn as usize;
                xf = Some(XFeatures {
                    kps: (xstart..xstart + xn)
                        .map(|r| [xkps[2 * r], xkps[2 * r + 1]])
                        .collect(),
                    descs: (xstart..xstart + xn)
                        .map(|r| {
                            xdescs[XDESC_DIM * r..XDESC_DIM * (r + 1)]
                                .try_into()
                                .expect("64 values")
                        })
                        .collect(),
                });
                if let Some(xl) = &xlms {
                    if (xstart..xstart + xn).any(|r| xl[3 * r].is_finite()) {
                        lm = Some(
                            (xstart..xstart + xn)
                                .map(|r| [xl[3 * r], xl[3 * r + 1], xl[3 * r + 2]])
                                .collect(),
                        );
                    }
                }
                xstart += xn;
            }
            let att: Attitude = atts[6 * i..6 * i + 6].try_into().expect("6 values");
            db.add(Entry {
                pose: [poses[3 * i], poses[3 * i + 1], poses[3 * i + 2]],
                kp: (start..start + n).map(|r| [kps[2 * r], kps[2 * r + 1]]).collect(),
                desc: (start..start + n)
                    .map(|r| {
                        descs[DESC_BYTES * r..DESC_BYTES * (r + 1)]
                            .try_into()
                            .expect("32 bytes")
                    })
                    .collect(),
                tag: tags[i],
                hist: None,
                xf,
                att: att.iter().all(|v| v.is_finite()).then_some(att),
                lm,
            });
            start += n;
        }
        Ok(db)
    }
}

/// What relocalise_views needs of a database (a PlaceDB; a test's fake answers preset queries).
pub trait VoteSource {
    fn query(&self, kp: &[Kp], desc: &[Desc], p: &PlaceParams, mask: Option<&[bool]>) -> Vec<(usize, usize)>;
    fn pose(&self, e: usize) -> Pose3;
    /// The entry's ORB keypoints and descriptors (floor_relpose).
    fn orb(&self, e: usize) -> (&[Kp], &[Desc]);
}

impl VoteSource for PlaceDB {
    fn query(&self, kp: &[Kp], desc: &[Desc], p: &PlaceParams, mask: Option<&[bool]>) -> Vec<(usize, usize)> {
        PlaceDB::query(self, kp, desc, p, mask)
    }
    fn pose(&self, e: usize) -> Pose3 {
        self.poses[e]
    }
    fn orb(&self, e: usize) -> (&[Kp], &[Desc]) {
        (&self.kps[e], &self.descs[e])
    }
}

/// A view's place in its look: its camera heading relative to the look's anchor (rad; a look: all views from
/// one spot), or its full camera pose (dx, dy, dheading) in the anchor's frame (views taken while driving).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rel {
    Heading(f64),
    Pose(Pose3),
}

impl Rel {
    /// (dx, dy, dheading).
    pub fn as_pose(&self) -> Pose3 {
        match *self {
            Rel::Heading(h) => [0.0, 0.0, h],
            Rel::Pose(p) => p,
        }
    }
}

/// One view of a look: its ORB features (kp None: not computed), rel, and for slam::georeloc its XFeat
/// features and its camera attitude (places.py's tuples (kp, desc, rel[, xf[, att]])).
#[derive(Clone, Debug)]
pub struct View {
    pub kp: Option<Vec<Kp>>,
    pub desc: Vec<Desc>,
    pub rel: Rel,
    pub xf: Option<XFeatures>,
    pub att: Option<Attitude>,
}

impl View {
    pub fn new(kp: Vec<Kp>, desc: Vec<Desc>, rel: Rel) -> Self {
        Self {
            kp: Some(kp),
            desc,
            rel,
            xf: None,
            att: None,
        }
    }
}

/// (best cluster, size of the next one): a vote's cluster = the votes within cluster_m and cluster_deg of it;
/// the largest wins (the first of equal ones), the next is the largest among the rest.
pub fn cluster_votes(votes: &[Vote], p: &PlaceParams) -> (Vec<Vote>, usize) {
    let around = |a: &Vote, pool: &[Vote]| -> Vec<Vote> {
        pool.iter()
            .filter(|b| {
                py_hypot(b.x - a.x, b.y - a.y) <= p.cluster_m
                    && wrap(b.theta - a.theta).to_degrees().abs() <= p.cluster_deg
            })
            .copied()
            .collect()
    };
    let mut best: Vec<Vote> = Vec::new();
    for (i, a) in votes.iter().enumerate() {
        let c = around(a, votes);
        if i == 0 || c.len() > best.len() {
            best = c;
        }
    }
    let rest: Vec<Vote> = votes.iter().filter(|v| !best.contains(v)).copied().collect();
    let second = rest.iter().map(|a| around(a, &rest).len()).max().unwrap_or(0);
    (best, second)
}

/// What floor_relpose needs of the camera: calibration K, D at calib_width px wide (images may be smaller:
/// their pixels are scaled), pitch (deg, down +) and height (m) over the floor at the navigation pose.
#[derive(Clone, Debug, PartialEq)]
pub struct FloorCamera {
    pub k: [[f64; 3]; 3],
    pub d: Vec<f64>,
    pub calib_width: usize,
    pub pitch_deg: f64,
    pub height_m: f64,
    /// floor homography inliers to use the relative pose
    pub min_inliers: usize,
    pub ransac_px: f64,
}

impl FloorCamera {
    pub fn new(k: [[f64; 3]; 3], d: Vec<f64>, calib_width: usize) -> Self {
        Self {
            k,
            d,
            calib_width,
            pitch_deg: 15.0,
            height_m: 0.273,
            min_inliers: 30,
            ransac_px: 2.5,
        }
    }

    /// A calibration JSON file ({"K", "D", "image_resolution"}), the other fields at their defaults.
    pub fn from_calib(path: impl AsRef<Path>) -> Result<Self, String> {
        let c = crate::rays::Calib::load(path.as_ref()).map_err(|e| e.to_string())?;
        Ok(Self::new(c.k, c.d.clone(), c.image_resolution[0] as usize))
    }

    /// Image pixels -> normalised coordinates: cv2.undistortPoints of the pixels (as float64) scaled to the
    /// calibration's width.
    pub fn undistort(&self, px: &[[f32; 2]], image_width: usize) -> Vec<[f64; 2]> {
        let sc = self.calib_width as f64 / image_width as f64;
        let uv: Vec<[f64; 2]> = px.iter().map(|p| [p[0] as f64 * sc, p[1] as f64 * sc]).collect();
        undistort_points(&uv, &self.k, &self.d, DEFAULT_CRITERIA)
            .expect("calibration distortion coefficients")
    }
}

/// Pose of camera 2 relative to camera 1 from the FLOOR plane seen in both (homography of the matches below the
/// horizon, decomposed with the floor's known normal and the camera height: metric). Returns (forward m, left m,
/// yaw rad (left +), inliers) in camera 1's level frame, or None. Python's defaults: image_width 640, ratio 0.8.
pub fn floor_relpose(
    kp1: &[Kp],
    d1: &[Desc],
    kp2: &[Kp],
    d2: &[Desc],
    cam: &FloorCamera,
    image_width: usize,
    ratio: f64,
) -> Option<(f64, f64, f64, usize)> {
    if d1.len() < 12 || d2.len() < 12 {
        return None;
    }
    let good = ratio_matches(d1, d2, ratio);
    if good.len() < 12 {
        return None;
    }
    let sc = cam.calib_width as f64 / image_width as f64;
    let n1 = cam.undistort(
        &good.iter().map(|&(q, _)| kp1[q]).collect::<Vec<_>>(),
        image_width,
    );
    let n2 = cam.undistort(
        &good.iter().map(|&(_, t)| kp2[t]).collect::<Vec<_>>(),
        image_width,
    );
    let p = cam.pitch_deg.to_radians();
    let lim = -p.tan() + 0.05; // below both horizons
    let below: Vec<usize> = (0..n1.len())
        .filter(|&i| n1[i][1] > lim && n2[i][1] > lim)
        .collect();
    if below.len() < 12 {
        return None;
    }
    let a: Vec<[f64; 2]> = below.iter().map(|&i| n1[i]).collect();
    let b: Vec<[f64; 2]> = below.iter().map(|&i| n2[i]).collect();
    let (h, inl) =
        navette_vision::homography::find_homography_ransac(&a, &b, cam.ransac_px / (cam.k[0][0] / sc))?;
    let n_inl = inl.iter().filter(|&&m| m).count();
    if n_inl < 12 {
        return None;
    }
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let sols = navette_vision::homography::decompose_homography(&h, &eye);
    if sols.is_empty() {
        return None;
    }
    let right = [1.0, 0.0, 0.0];
    let fwd = [0.0, -p.sin(), p.cos()];
    let down = [0.0, p.cos(), p.sin()];
    let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut k = 0;
    for i in 1..sols.len() {
        if dot(&sols[i].2, &down) > dot(&sols[k].2, &down) {
            k = i;
        }
    }
    if dot(&sols[k].2, &down) < 0.9 {
        return None; // no solution with the floor's normal
    }
    let (r, t, _) = &sols[k];
    let t = [t[0] * cam.height_m, t[1] * cam.height_m, t[2] * cam.height_m];
    // camera 2's centre -R^T t and axis R^T z in camera 1's frame
    let rt = |v: &[f64; 3]| -> [f64; 3] {
        [
            r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
            r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
            r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
        ]
    };
    let c2 = rt(&t).map(|v| -v);
    let f2 = rt(&[0.0, 0.0, 1.0]);
    Some((
        dot(&c2, &fwd),
        -dot(&c2, &right),
        (-dot(&f2, &right)).atan2(dot(&f2, &fwd)),
        n_inl,
    ))
}

/// The anchor pose of a look in the map frame (places.py `relocalise_views`; see its docstring), or not
/// accepted. camera: a vote whose floor relative pose solves (>= camera.min_inliers) puts the camera there
/// instead of at the keyframe's.
pub fn relocalise_views(
    db: &dyn VoteSource,
    views: &[View],
    p: &PlaceParams,
    mask: Option<&[bool]>,
    camera: Option<&FloorCamera>,
) -> PlaceResult {
    let mut votes = Vec::new();
    for (vi, v) in views.iter().enumerate() {
        let kp = v.kp.as_deref().unwrap_or(&[]);
        let cands = db.query(kp, &v.desc, p, mask);
        if cands.is_empty() || cands[0].1 < p.min_inliers {
            continue;
        }
        let (e, n) = cands[0];
        let [mut x, mut y, mut cam] = db.pose(e);
        if let Some(camera) = camera {
            let (ekp, edesc) = db.orb(e);
            if let Some((fw, lf, yaw, ni)) = floor_relpose(ekp, edesc, kp, &v.desc, camera, 640, 0.8) {
                if ni >= camera.min_inliers {
                    (x, y, cam) = (
                        x + fw * cam.cos() - lf * cam.sin(),
                        y + fw * cam.sin() + lf * cam.cos(),
                        cam + yaw,
                    );
                }
            }
        }
        let vote = match v.rel {
            Rel::Heading(rel) => Vote {
                x,
                y,
                theta: wrap(cam - rel),
                weight: n as f64,
                entry: e,
                view: vi,
            },
            Rel::Pose([dx, dy, dth]) => {
                // the anchor = this camera pose o rel^-1
                let a = cam - dth;
                Vote {
                    x: x - dx * a.cos() + dy * a.sin(),
                    y: y - dx * a.sin() - dy * a.cos(),
                    theta: wrap(a),
                    weight: n as f64,
                    entry: e,
                    view: vi,
                }
            }
        };
        votes.push(vote);
    }
    let (best, second) = cluster_votes(&votes, p);
    let mut res = PlaceResult {
        votes: votes.len(),
        cluster: best.len(),
        second,
        entries: best.iter().map(|v| v.entry).collect(),
        all_votes: votes.clone(),
        ..PlaceResult::default()
    };
    if best.len() < p.min_votes {
        res.reason = format!("{} agreeing views < {}", best.len(), p.min_votes);
        return res;
    }
    if second > 0 && best.len() as f64 <= p.min_margin * second as f64 {
        res.reason = format!(
            "ambiguous: {} vs {} views (margin {}x)",
            best.len(),
            second,
            fmt_g(p.min_margin)
        );
        return res;
    }
    res.pose = Some(median_pose(best.iter().map(|v| (v.x, v.y, v.theta))));
    res.accepted = true;
    res.reason = "ok".into();
    res
}

/// A cluster's median (robust to a stray vote): position per axis, heading as the median of the offsets from
/// the circular mean (sums left to right, as Python's sum()).
pub(crate) fn median_pose(v: impl Iterator<Item = (f64, f64, f64)> + Clone) -> Pose3 {
    let (mut ss, mut sc) = (0.0, 0.0);
    for (_, _, h) in v.clone() {
        ss += h.sin();
        sc += h.cos();
    }
    let h0 = f64::atan2(ss, sc);
    let xs: Vec<f64> = v.clone().map(|a| a.0).collect();
    let ys: Vec<f64> = v.clone().map(|a| a.1).collect();
    let off: Vec<f64> = v.map(|a| wrap(a.2 - h0)).collect();
    [median(&xs), median(&ys), wrap(h0 + median(&off))]
}

/// Python's f"{x:g}" for the margins printed in reasons (6 significant digits, no trailing zeros).
pub(crate) fn fmt_g(x: f64) -> String {
    if x == x.trunc() && x.abs() < 1e16 {
        return format!("{}", x as i64);
    }
    let s = format!("{:.6}", x);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

// --- the map file's place arrays: a simple n-d array until the map store's npz type is merged

/// The data of an n-d array (the numpy dtypes of the place arrays).
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayData {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    I8(Vec<i8>),
}

/// A row-major n-d array.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArray {
    pub shape: Vec<usize>,
    pub data: ArrayData,
}

macro_rules! convert {
    ($name:ident, $t:ty) => {
        /// The values converted to this type (numpy's astype).
        pub fn $name(&self) -> Result<Vec<$t>, String> {
            Ok(match &self.data {
                ArrayData::F64(v) => v.iter().map(|&x| x as $t).collect(),
                ArrayData::F32(v) => v.iter().map(|&x| x as $t).collect(),
                ArrayData::I64(v) => v.iter().map(|&x| x as $t).collect(),
                ArrayData::U8(v) => v.iter().map(|&x| x as $t).collect(),
                ArrayData::I8(v) => v.iter().map(|&x| x as $t).collect(),
            })
        }
    };
}

impl NdArray {
    pub fn new(shape: Vec<usize>, data: ArrayData) -> Self {
        Self { shape, data }
    }

    pub fn len(&self) -> usize {
        match &self.data {
            ArrayData::F64(v) => v.len(),
            ArrayData::F32(v) => v.len(),
            ArrayData::I64(v) => v.len(),
            ArrayData::U8(v) => v.len(),
            ArrayData::I8(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    convert!(to_f64, f64);
    convert!(to_f32, f32);
    convert!(to_i64, i64);
    convert!(to_i8, i8);

    /// (shape, bytes) of a uint8 array.
    pub fn to_u8(&self) -> Result<(Vec<usize>, Vec<u8>), String> {
        match &self.data {
            ArrayData::U8(v) => Ok((self.shape.clone(), v.clone())),
            _ => Err("expected a uint8 array".into()),
        }
    }
}

/// The .npy / .npz reading and writing of the vocabulary file (np.load / np.savez_compressed).
pub mod npy {
    use super::*;

    fn descr(a: &ArrayData) -> &'static str {
        match a {
            ArrayData::F64(_) => "<f8",
            ArrayData::F32(_) => "<f4",
            ArrayData::I64(_) => "<i8",
            ArrayData::U8(_) => "|u1",
            ArrayData::I8(_) => "|i1",
        }
    }

    /// The .npy bytes of an array (format 1.0, header padded to 64 bytes as numpy).
    pub fn to_npy(a: &NdArray) -> Vec<u8> {
        let shape = match a.shape.len() {
            1 => format!("({},)", a.shape[0]),
            _ => format!(
                "({})",
                a.shape
                    .iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
            descr(&a.data),
            shape
        );
        let total = 10 + header.len() + 1;
        header.push_str(&" ".repeat((64 - total % 64) % 64));
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        match &a.data {
            ArrayData::F64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            ArrayData::F32(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            ArrayData::I64(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            ArrayData::U8(v) => out.extend(v),
            ArrayData::I8(v) => out.extend(v.iter().map(|&x| x as u8)),
        }
        out
    }

    /// An array of .npy bytes (format 1.0 / 2.0, little-endian, C order).
    pub fn from_npy(b: &[u8]) -> Result<NdArray, String> {
        if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
            return Err("not a .npy array".into());
        }
        let (hlen, start) = if b[6] == 1 {
            (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        };
        let header = std::str::from_utf8(&b[start..start + hlen]).map_err(|e| e.to_string())?;
        let field = |name: &str| -> Result<&str, String> {
            let i = header
                .find(&format!("'{name}'"))
                .ok_or_else(|| format!(".npy header without {name}"))?;
            Ok(header[i + name.len() + 2..].trim_start_matches([':', ' ']))
        };
        let d = field("descr")?;
        let d = &d[1..d[1..].find('\'').ok_or("bad descr")? + 1];
        if field("fortran_order")?.starts_with("True") {
            return Err("fortran order arrays are not supported".into());
        }
        let s = field("shape")?;
        let s = &s[1..s.find(')').ok_or("bad shape")?];
        let shape: Vec<usize> = s
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| x.parse::<usize>().map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let n: usize = shape.iter().product();
        let raw = &b[start + hlen..];
        let take = |w: usize| -> Result<&[u8], String> {
            raw.get(..n * w).ok_or_else(|| "truncated .npy".to_string())
        };
        let data = match d {
            "<f8" => ArrayData::F64(
                take(8)?
                    .chunks(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            "<f4" => ArrayData::F32(
                take(4)?
                    .chunks(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            "<i8" => ArrayData::I64(
                take(8)?
                    .chunks(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            "|u1" | "<u1" => ArrayData::U8(take(1)?.to_vec()),
            "|i1" | "<i1" => ArrayData::I8(take(1)?.iter().map(|&x| x as i8).collect()),
            other => return Err(format!("unsupported dtype {other}")),
        };
        Ok(NdArray::new(shape, data))
    }

    /// One array of an .npz file (stored or deflated).
    pub fn read_npz_array(path: &Path, name: &str) -> Result<NdArray, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut z = zip::ZipArchive::new(f).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut entry = z
            .by_name(&format!("{name}.npy"))
            .map_err(|_| format!("{}: no array {name}", path.display()))?;
        let mut b = Vec::new();
        entry.read_to_end(&mut b).map_err(|e| e.to_string())?;
        from_npy(&b)
    }

    /// np.savez / np.savez_compressed of named arrays.
    pub fn write_npz(path: &Path, arrays: &[(&str, &NdArray)], compressed: bool) -> Result<(), String> {
        let f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut z = zip::ZipWriter::new(f);
        let method = if compressed {
            zip::CompressionMethod::Deflated
        } else {
            zip::CompressionMethod::Stored
        };
        let opts = zip::write::SimpleFileOptions::default().compression_method(method);
        for (name, a) in arrays {
            z.start_file(format!("{name}.npy"), opts)
                .map_err(|e| e.to_string())?;
            z.write_all(&to_npy(a)).map_err(|e| e.to_string())?;
        }
        z.finish().map_err(|e| e.to_string())?;
        Ok(())
    }
}
