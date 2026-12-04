//! Port of slam/xfeat.py: XFeat local features (Potje et al., CVPR 2024, github.com/verlab/accelerated_features,
//! Apache-2.0) for the relocalisation (slam::georeloc). See the Python module's docstring for the why and the
//! measured settings.
//!
//! The network (the CNN only, an ONNX file: input "image" 1x1xHxW in [0, 1], outputs "feats" 1x64xH/8xW/8,
//! "keypoints" 1x65xH/8xW/8, "heatmap" 1x1xH/8xW/8) runs through onnxruntime (the `ort` crate, feature
//! "xfeat", the library loaded at run time: [`init_onnxruntime`] or `ORT_DYLIB_PATH`), where the Python runs
//! it through OpenCV's dnn module: the two give slightly different floats (DIFFERENCES.md). The rest (the
//! keypoints from the outputs, the descriptors, the int8 matching) is numpy's arithmetic step by step.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use navette_vision::image::Gray;

use crate::numpy::{argsort_stable, npy_less, pairwise_sum};
use crate::slam::places::{PlaceDB, XDesc, XFeatures, XDESC_DIM};

/// A map image's tag vs its recorded frame's time (seen: 38 ms constant; frames every ~117 ms).
pub const MAX_DT_S: f64 = 0.06;
pub const DESC_DIM: usize = XDESC_DIM;
/// int8 descriptors = round(unit descriptor x SCALE)
pub const SCALE: f32 = 127.0;

/// Something that gives an image's XFeat features (XFeat; a test's fake).
pub trait FeatureExtractor {
    fn features(&mut self, gray: &Gray) -> Result<XFeatures, String>;
}

/// The network's input of a grey image (xfeat.py `XFeat.features`' preprocessing): resized to `width` (keeping
/// its aspect, INTER_AREA), then to the network's W x H (multiples of 32, INTER_LINEAR), / 255 in float32.
/// Returns (the 1x1xHxW input, W, H).
pub fn preprocess(gray: &Gray, width: usize) -> (Vec<f32>, usize, usize) {
    let (h0, w0) = (gray.h, gray.w);
    let sw = width;
    let sh = ((h0 * width) as f64 / w0 as f64).round_ties_even() as usize;
    let (nw, nh) = ((sw / 32) * 32, (sh / 32) * 32);
    let small = navette_vision::resize::resize_area(gray, sw, sh);
    let x = navette_vision::resize::resize_linear(&small, nw, nh);
    (x.data.iter().map(|&v| v as f32 / 255.0f32).collect(), nw, nh)
}

/// The network's outputs (batch 1): feats (64, h, w), keypoint logits (65, h, w), reliability (h, w), row-major,
/// at h = H / 8, w = W / 8.
#[derive(Clone, Debug, PartialEq)]
pub struct NetOutputs {
    pub feats: Vec<f32>,
    pub kp_logits: Vec<f32>,
    pub rel: Vec<f32>,
    pub h: usize,
    pub w: usize,
}

/// The features of an image from its network outputs (xfeat.py `XFeat.features` after the network): keypoints in
/// the grey image's pixels (x w0 / W, h0 / H in float32), int8 descriptors.
pub fn postprocess(
    out: &NetOutputs,
    top_k: usize,
    threshold: f32,
    gray_w: usize,
    gray_h: usize,
) -> XFeatures {
    let (kps, desc) = keypoints(
        &out.feats,
        &out.kp_logits,
        &out.rel,
        out.h,
        out.w,
        top_k,
        threshold,
    );
    let (nw, nh) = (out.w * 8, out.h * 8);
    let (sx, sy) = (
        (gray_w as f64 / nw as f64) as f32,
        (gray_h as f64 / nh as f64) as f32,
    );
    XFeatures {
        kps: kps.iter().map(|p| [p[0] * sx, p[1] * sy]).collect(),
        descs: quantise(&desc),
    }
}

/// Loads onnxruntime from this library file (libonnxruntime.so / .dylib / onnxruntime.dll), before any XFeat is
/// made. Without it, the first XFeat loads `ORT_DYLIB_PATH` (or the system's libonnxruntime). The Python
/// package `onnxruntime` ships one in its `capi` folder (what the Python bindings pass). A second call does
/// nothing (the first library stays).
#[cfg(feature = "xfeat")]
pub fn init_onnxruntime(dylib: impl AsRef<Path>) -> Result<(), String> {
    ort::init_from(dylib.as_ref())
        .map_err(|e| format!("{}: {e}", dylib.as_ref().display()))?
        .commit();
    Ok(())
}

/// XFeat: the ONNX network (H and W multiples of 32) and the extraction settings. width: the frame is resized
/// to this width first (keeping its aspect), then to the network's size (height down to a multiple of 32, as
/// XFeat's preprocessing).
#[cfg(feature = "xfeat")]
pub struct XFeat {
    session: ort::session::Session,
    pub model: PathBuf,
    pub width: usize,
    pub top_k: usize,
    pub threshold: f32,
    pub threads: usize,
}

#[cfg(feature = "xfeat")]
impl XFeat {
    /// xfeat.py `XFeat(model, width=320, top_k=500, threshold=0.05, threads=1)`; onnxruntime as loaded
    /// already ([`init_onnxruntime`]) or from `ORT_DYLIB_PATH`.
    pub fn new(
        model: impl AsRef<Path>,
        width: usize,
        top_k: usize,
        threshold: f32,
        threads: usize,
    ) -> Result<Self, String> {
        let model = model.as_ref();
        let err = |e: ort::Error| format!("{}: {e}", model.display());
        let session = ort::session::Session::builder()
            .map_err(err)?
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("{}: {e}", model.display()))?
            .commit_from_file(model)
            .map_err(err)?;
        Ok(Self {
            session,
            model: model.to_path_buf(),
            width,
            top_k,
            threshold,
            threads,
        })
    }

    /// As `new`, onnxruntime loaded from this library file first (see [`init_onnxruntime`]).
    pub fn with_dylib(
        dylib: impl AsRef<Path>,
        model: impl AsRef<Path>,
        width: usize,
        top_k: usize,
        threshold: f32,
        threads: usize,
    ) -> Result<Self, String> {
        init_onnxruntime(dylib)?;
        Self::new(model, width, top_k, threshold, threads)
    }

    /// The network's outputs for an input (1x1xHxW float32, row-major).
    pub fn run(&mut self, x: &[f32], nw: usize, nh: usize) -> Result<NetOutputs, String> {
        let input =
            ort::value::TensorRef::from_array_view(([1usize, 1, nh, nw], x)).map_err(|e| e.to_string())?;
        let outs = self
            .session
            .run(ort::inputs!["image" => input])
            .map_err(|e| e.to_string())?;
        let get = |name: &str| -> Result<Vec<f32>, String> {
            let v = outs
                .get(name)
                .ok_or_else(|| format!("{}: no output {name}", self.model.display()))?;
            let (_, data) = v.try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            Ok(data.to_vec())
        };
        let (h, w) = (nh / 8, nw / 8);
        let out = NetOutputs {
            feats: get("feats")?,
            kp_logits: get("keypoints")?,
            rel: get("heatmap")?,
            h,
            w,
        };
        if out.feats.len() != 64 * h * w || out.kp_logits.len() != 65 * h * w || out.rel.len() != h * w {
            return Err(format!(
                "{}: outputs not of XFeat's shapes at {nw} x {nh}",
                self.model.display()
            ));
        }
        Ok(out)
    }

    /// gray -> keypoints (n, 2) in gray's pixels, descriptors (n, 64) int8; n <= top_k, best first.
    pub fn features(&mut self, gray: &Gray) -> Result<XFeatures, String> {
        let (x, nw, nh) = preprocess(gray, self.width);
        let out = self.run(&x, nw, nh)?;
        Ok(postprocess(&out, self.top_k, self.threshold, gray.w, gray.h))
    }
}

#[cfg(feature = "xfeat")]
impl FeatureExtractor for XFeat {
    fn features(&mut self, gray: &Gray) -> Result<XFeatures, String> {
        XFeat::features(self, gray)
    }
}

/// XFeat's sparse extraction from its network outputs at an H x W input (H = 8 h, W = 8 w): feats (64, h, w),
/// kp_logits (65, h, w), rel (h, w), row-major. -> keypoints (n, 2) (x, y) in network pixels, unit descriptors
/// (n, 64) float32, best score first. numpy's float32 / float64 arithmetic step by step.
pub fn keypoints(
    feats: &[f32],
    kp_logits: &[f32],
    rel: &[f32],
    h: usize,
    w: usize,
    top_k: usize,
    threshold: f32,
) -> (Vec<[f32; 2]>, Vec<[f32; DESC_DIM]>) {
    let hw = h * w;
    let (nh, nw) = (h * 8, w * 8);
    // softmax over the 65 channels (max, exp, sum along axis 0: one by one in channel order, as numpy)
    let mut mx = kp_logits[..hw].to_vec();
    for c in 1..65 {
        for (j, m) in mx.iter_mut().enumerate() {
            let v = kp_logits[c * hw + j];
            // np.max: NaN propagates
            if v > *m || v.is_nan() {
                *m = v;
            }
        }
    }
    let e: Vec<f32> = (0..65 * hw).map(|i| (kp_logits[i] - mx[i % hw]).exp()).collect();
    let mut sum = e[..hw].to_vec();
    for c in 1..65 {
        for (j, s) in sum.iter_mut().enumerate() {
            *s += e[c * hw + j];
        }
    }
    // 64 channels of a cell -> its 8 x 8 pixels: channel 8 i + j = pixel row i, column j
    let mut heat = vec![0f32; nh * nw];
    for i in 0..8 {
        for j in 0..8 {
            let c = 8 * i + j;
            for cy in 0..h {
                for cx in 0..w {
                    let k = cy * w + cx;
                    heat[(cy * 8 + i) * nw + cx * 8 + j] = e[c * hw + k] / sum[k];
                }
            }
        }
    }
    let local_max = navette_vision::morph::dilate_f32(&heat, nw, nh, 5);
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for y in 0..nh {
        for x in 0..nw {
            let v = heat[y * nw + x];
            if v == local_max[y * nw + x] && v > threshold {
                xs.push(x as i64);
                ys.push(y as i64);
            }
        }
    }
    let srel = sample(rel, 1, h, w, &xs, &ys, nh, nw);
    let score: Vec<f64> = (0..xs.len())
        .map(|i| heat[ys[i] as usize * nw + xs[i] as usize] as f64 * srel[i][0])
        .collect();
    let neg: Vec<f64> = score.iter().map(|&s| -s).collect();
    let keep: Vec<usize> = argsort_stable(&neg)
        .into_iter()
        .take(top_k)
        .filter(|&i| score[i] > 0.0)
        .collect();
    let xs: Vec<i64> = keep.iter().map(|&i| xs[i]).collect();
    let ys: Vec<i64> = keep.iter().map(|&i| ys[i]).collect();
    // feats / max(norm over the 64 channels, 1e-12) (float32; channel sums one by one)
    let mut ss = vec![0f32; hw];
    for c in 0..64 {
        for (j, s) in ss.iter_mut().enumerate() {
            let v = feats[c * hw + j];
            *s = if c == 0 { v * v } else { *s + v * v };
        }
    }
    let nrm: Vec<f32> = ss.iter().map(|s| s.sqrt().max(1e-12f32)).collect();
    let m: Vec<f32> = (0..64 * hw).map(|i| feats[i] / nrm[i % hw]).collect();
    let d = sample(&m, 64, h, w, &xs, &ys, nh, nw);
    let desc = d
        .iter()
        .map(|r| {
            let sq: Vec<f64> = r.iter().map(|&v| v * v).collect();
            let n = pairwise_sum(&sq).sqrt().max(1e-12);
            let mut out = [0f32; DESC_DIM];
            for (o, &v) in out.iter_mut().zip(r) {
                *o = (v / n) as f32;
            }
            out
        })
        .collect();
    let kps = xs.iter().zip(&ys).map(|(&x, &y)| [x as f32, y as f32]).collect();
    (kps, desc)
}

/// Bilinear samples (n, C) in float64 of m (C, h, w) float32 at input pixels (xs, ys) of an H x W input, as
/// XFeat's InterpolateSparse2d: map coordinate u = x w / (W - 1) - 0.5, zero padding outside the map.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    m: &[f32],
    c: usize,
    h: usize,
    w: usize,
    xs: &[i64],
    ys: &[i64],
    nh: usize,
    nw: usize,
) -> Vec<Vec<f64>> {
    let hw = h * w;
    let at = |ch: usize, yy: i64, xx: i64| -> f64 {
        let (yy, xx) = (yy.clamp(-1, h as i64), xx.clamp(-1, w as i64));
        if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
            0.0
        } else {
            m[ch * hw + yy as usize * w + xx as usize] as f64
        }
    };
    xs.iter()
        .zip(ys)
        .map(|(&x, &y)| {
            let u = (x * w as i64) as f64 / (nw as i64 - 1) as f64 - 0.5;
            let v = (y * h as i64) as f64 / (nh as i64 - 1) as f64 - 0.5;
            let (x0, y0) = (u.floor() as i64, v.floor() as i64);
            let (ax, ay) = (u - x0 as f64, v - y0 as f64);
            (0..c)
                .map(|ch| {
                    at(ch, y0, x0) * (1.0 - ax) * (1.0 - ay)
                        + at(ch, y0, x0 + 1) * ax * (1.0 - ay)
                        + at(ch, y0 + 1, x0) * (1.0 - ax) * ay
                        + at(ch, y0 + 1, x0 + 1) * ax * ay
                })
                .collect()
        })
        .collect()
}

/// Unit float descriptors -> int8 (x SCALE in float32, rounded half to even, clipped to +-127).
pub fn quantise(desc: &[[f32; DESC_DIM]]) -> Vec<XDesc> {
    desc.iter()
        .map(|d| {
            let mut out = [0i8; DESC_DIM];
            for (o, &v) in out.iter_mut().zip(d) {
                *o = (v * SCALE).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            out
        })
        .collect()
}

/// Mutual nearest neighbours of two int8 descriptor sets with cosine > min_cos -> (i1, i2) index arrays. The
/// similarities are numpy's exactly: integer dot products (exact in float32) / 127^2; argmax ties: the first.
pub fn mutual_matches(d1: &[XDesc], d2: &[XDesc], min_cos: f64) -> (Vec<usize>, Vec<usize>) {
    if d1.is_empty() || d2.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (n1, n2) = (d1.len(), d2.len());
    let mut s = vec![0i32; n1 * n2];
    for (i, a) in d1.iter().enumerate() {
        for (j, b) in d2.iter().enumerate() {
            s[i * n2 + j] = a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum();
        }
    }
    // the cosine (float32) is monotonic in the integer dot product: argmax on the integers is numpy's argmax
    let mut m12 = vec![0usize; n1];
    for (i, m) in m12.iter_mut().enumerate() {
        let row = &s[i * n2..(i + 1) * n2];
        for j in 1..n2 {
            if row[j] > row[*m] {
                *m = j;
            }
        }
    }
    let mut m21 = vec![0usize; n2];
    for (j, m) in m21.iter_mut().enumerate() {
        for i in 1..n1 {
            if s[i * n2 + j] > s[*m * n2 + j] {
                *m = i;
            }
        }
    }
    let thr = min_cos as f32;
    let (mut i1, mut i2) = (Vec::new(), Vec::new());
    for i in 0..n1 {
        let cos = s[i * n2 + m12[i]] as f32 / (SCALE * SCALE);
        if m21[m12[i]] == i && cos > thr {
            i1.push(i);
            i2.push(m12[i]);
        }
    }
    (i1, i2)
}

/// The rows of a small CSV file with a header (Python's csv.DictReader of the run files: no quoting).
fn read_csv(path: &Path) -> Result<Vec<HashMap<String, String>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.is_empty());
    let header: Vec<String> = match lines.next() {
        Some(h) => h.split(',').map(|s| s.trim().to_string()).collect(),
        None => return Ok(Vec::new()),
    };
    Ok(lines
        .map(|l| {
            header
                .iter()
                .cloned()
                .zip(l.split(',').map(|s| s.trim().to_string()))
                .collect()
        })
        .collect())
}

fn num<T: std::str::FromStr>(r: &HashMap<String, String>, k: &str, path: &Path) -> Result<T, String> {
    r.get(k)
        .and_then(|v| v.parse::<T>().ok())
        .ok_or_else(|| format!("{}: bad or missing {k}", path.display()))
}

/// {frame idx: (up in the camera frame, camera height m)} of a recorded run (its steps.csv's attitude columns:
/// runs recorded since they exist), or {} (the first row per frame).
pub fn frame_attitudes(run: &Path) -> Result<HashMap<i64, ([f64; 3], f64)>, String> {
    let path = run.join("steps.csv");
    let mut out = HashMap::new();
    for r in read_csv(&path)? {
        if r.get("up_x").is_none_or(|v| v.is_empty()) {
            return Ok(HashMap::new());
        }
        let frame: i64 = num(&r, "frame", &path)?;
        let a = (
            [
                num(&r, "up_x", &path)?,
                num(&r, "up_y", &path)?,
                num(&r, "up_z", &path)?,
            ],
            num(&r, "cam_h", &path)?,
        );
        out.entry(frame).or_insert(a);
    }
    Ok(out)
}

/// XFeat features for the entries of db that have none (redo: all of them), from the runs' recorded frames (run
/// folders with frames.csv (idx, t) and frames/<idx:06d>.jpg): each image found by its tag (the capture time)
/// within MAX_DT_S. With cam_forward (the camera's offset ahead of the base pose, m): also each entry's camera
/// attitude from the frame's steps.csv row. Returns the number of entries still without features.
pub fn add_to_map(
    db: &mut PlaceDB,
    xf: &mut dyn FeatureExtractor,
    runs: &[PathBuf],
    log: &mut dyn FnMut(&str),
    redo: bool,
    cam_forward: Option<f64>,
) -> Result<usize, String> {
    // (t, path, run, idx) of every recorded frame
    let mut frames: Vec<(f64, PathBuf, usize, i64)> = Vec::new();
    let mut atts: HashMap<usize, HashMap<i64, ([f64; 3], f64)>> = HashMap::new();
    for (ri, run) in runs.iter().enumerate() {
        let path = run.join("frames.csv");
        for r in read_csv(&path)? {
            let idx: i64 = num(&r, "idx", &path)?;
            frames.push((
                num(&r, "t", &path)?,
                run.join("frames").join(format!("{idx:06}.jpg")),
                ri,
                idx,
            ));
        }
        if cam_forward.is_some() && run.join("steps.csv").exists() {
            atts.insert(ri, frame_attitudes(run)?);
        }
    }
    if frames.is_empty() {
        return Ok(db.xfs.iter().filter(|x| x.is_none()).count());
    }
    frames.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| runs[a.2].cmp(&runs[b.2]))
            .then_with(|| a.3.cmp(&b.3))
    });
    let ts: Vec<f64> = frames.iter().map(|f| f.0).collect();
    let n = ts.len() as i64;
    let (mut missing, mut n_att) = (0usize, 0usize);
    for k in 0..db.len() {
        let tag = db.tags[k];
        if db.xfs[k].is_some() && !redo && (cam_forward.is_none() || db.atts[k].is_some()) {
            continue;
        }
        // np.searchsorted (NaN sorts last), clipped to [1, n - 1]; Python's negative index for n = 1
        let at = |i: i64| ts[i.rem_euclid(n) as usize];
        let s = ts.partition_point(|&t| npy_less(t, tag)) as i64;
        let mut i = s.max(1).min(n - 1);
        if (at(i - 1) - tag).abs() <= (at(i) - tag).abs() {
            i -= 1;
        }
        let i = i.rem_euclid(n) as usize;
        let dt = (ts[i] - tag).abs();
        if dt.is_nan() || dt > MAX_DT_S {
            missing += (db.xfs[k].is_none() || redo) as usize;
            continue;
        }
        let (_, path, run, idx) = &frames[i];
        if db.xfs[k].is_none() || redo {
            let gray = std::fs::read(path)
                .ok()
                .and_then(|b| navette_vision::jpeg::decode_gray(&b));
            let Some(gray) = gray else {
                missing += 1;
                continue;
            };
            db.xfs[k] = Some(xf.features(&gray)?);
        }
        if let Some((up, h)) = atts.get(run).and_then(|a| a.get(idx)) {
            db.atts[k] = Some([up[0], up[1], up[2], *h, cam_forward.unwrap_or(0.0), 0.0]);
            n_att += 1;
        }
    }
    let mut msg = format!(
        "{} of {} map images with XFeat features",
        db.len() - missing,
        db.len()
    );
    if cam_forward.is_some() {
        msg += &format!(", {n_att} with their camera attitude");
    }
    log(&msg);
    Ok(missing)
}
