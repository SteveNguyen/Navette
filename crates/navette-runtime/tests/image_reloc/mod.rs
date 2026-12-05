//! Synthetic data of the image relocalisation tests (slam_places.rs, slam_xfeat.rs, slam_georeloc.rs): the
//! Python tests' generators (tests/test_slam_places.py, test_slam_georeloc.py) on numpy's generator
//! (numpy::Generator: PCG64, uniform, the ziggurat normal, integers, choice). The georeloc ones (room, project,
//! features, map_ref, look, drive_views) draw what the Python's draw, in the same order: the same seeds make
//! the Python tests' scenarios (up to the last bits of the projections, numpy's matrix products).
#![allow(dead_code)]

use std::f64::consts::PI;

use navette_runtime::numpy::{pairwise_sum, Generator, Pcg64};
use navette_runtime::slam::georeloc::GeoSource;
use navette_runtime::slam::places::{Attitude, Desc, FloorCamera, Rel, View, XDesc, XFeatures};
use navette_runtime::slam::xfeat::quantise;
use navette_runtime::slam::Pose3;
use navette_vision::image::Gray;

#[derive(Clone)]
pub struct Rng {
    pub g: Generator,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            g: Generator::new(seed as u128),
        }
    }
    fn bits(&mut self) -> &mut Pcg64 {
        &mut self.g.bitgen
    }
    /// numpy's random(): 53 bits.
    pub fn random(&mut self) -> f64 {
        self.g.random()
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.g.uniform(lo, hi)
    }
    /// numpy's standard_normal().
    pub fn normal(&mut self) -> f64 {
        self.g.standard_normal()
    }
    pub fn int(&mut self, n: usize) -> usize {
        self.g.integers(0, n as i64, 1)[0] as usize
    }
    pub fn choice(&mut self, n: usize, k: usize) -> Vec<usize> {
        self.g.choice_without_replacement(n, k)
    }
    pub fn desc(&mut self) -> Desc {
        std::array::from_fn(|_| self.int(256) as u8)
    }
    /// A random unit descriptor, quantised (numpy: standard_normal(64) as float32, divided by its float32 norm).
    pub fn xdesc(&mut self) -> XDesc {
        unit_xdesc(&std::array::from_fn(|_| self.normal() as f32))
    }
}

/// `xfeat.quantise(d / np.linalg.norm(d, axis=1, keepdims=True))` of a float32 row.
pub fn unit_xdesc(d: &[f32; 64]) -> XDesc {
    let sq: Vec<f32> = d.iter().map(|v| v * v).collect();
    let n = pairwise_sum(&sq).sqrt();
    quantise(&[d.map(|v| v / n)])[0]
}

pub fn camera() -> FloorCamera {
    let mut c = FloorCamera::new(
        [[400.0, 0.0, 320.0], [0.0, 400.0, 180.0], [0.0, 0.0, 1.0]],
        vec![0.0; 5],
        640,
    );
    c.pitch_deg = 15.0;
    c
}

pub const CAM_H: f64 = 0.27;

/// The synthetic camera's attitude: 'up' in the camera frame for 15 deg down, CAM_H high, no offset.
pub fn att() -> Attitude {
    let p = 15f64.to_radians();
    [0.0, -p.cos(), -p.sin(), CAM_H, 0.0, 0.0]
}

/// Points on the walls of a 10 x 8 m room, 0.05-1.5 m high, and on 20 boxes of clutter, each with its own
/// descriptor.
pub fn room(seed: u64, n: usize, n_clutter: usize) -> (Vec<[f64; 3]>, Vec<XDesc>) {
    let mut r = Rng::new(seed);
    let s: Vec<f64> = (0..n).map(|_| r.uniform(0.0, 36.0)).collect();
    let xy: Vec<[f64; 2]> = s
        .iter()
        .map(|&s| {
            if s < 10.0 {
                [s, 0.0]
            } else if s < 18.0 {
                [10.0, s - 10.0]
            } else if s < 28.0 {
                [38.0 - s, 8.0]
            } else {
                [0.0, 36.0 - s]
            }
        })
        .collect();
    let boxes: Vec<[f64; 2]> = (0..20)
        .map(|_| [r.uniform(0.5, 9.5), r.uniform(0.5, 7.5)])
        .collect();
    let which = r.g.integers(0, 20, n_clutter);
    let clutter: Vec<[f64; 2]> = which
        .iter()
        .map(|&b| {
            let b = boxes[b as usize];
            [b[0] + r.uniform(-0.3, 0.3), b[1] + r.uniform(-0.3, 0.3)]
        })
        .collect();
    let mut pts: Vec<[f64; 3]> = xy.iter().map(|p| [p[0], p[1], r.uniform(0.05, 1.5)]).collect();
    pts.extend(clutter.iter().map(|p| [p[0], p[1], r.uniform(0.05, 0.8)]));
    let desc = (0..pts.len()).map(|_| r.xdesc()).collect();
    (pts, desc)
}

/// Pixels and visibility of world points from a camera at pose, CAM_H high, pitched down 15 deg (and rolled
/// by tilt_deg).
pub fn project(pts: &[[f64; 3]], pose: Pose3, tilt_deg: f64) -> (Vec<[f32; 2]>, Vec<bool>) {
    let [x, y, h] = pose;
    let p = 15f64.to_radians();
    let (r, k) = (tilt_deg.to_radians(), camera().k);
    pts.iter()
        .map(|q| {
            let d = [q[0] - x, q[1] - y];
            let (fw, lf) = (d[0] * h.cos() + d[1] * h.sin(), -d[0] * h.sin() + d[1] * h.cos());
            let lev = [-lf, -(q[2] - CAM_H), fw]; // x right, y down, z forward
                                                  // camera = level^T applied: c = lev @ level
            let level = [[1.0, 0.0, 0.0], [0.0, p.cos(), p.sin()], [0.0, -p.sin(), p.cos()]];
            let mut c = [0.0; 3];
            for j in 0..3 {
                c[j] = lev[0] * level[0][j] + lev[1] * level[1][j] + lev[2] * level[2][j];
            }
            if tilt_deg != 0.0 {
                let m = [[r.cos(), -r.sin(), 0.0], [r.sin(), r.cos(), 0.0], [0.0, 0.0, 1.0]];
                let c0 = c;
                for j in 0..3 {
                    c[j] = c0[0] * m[0][j] + c0[1] * m[1][j] + c0[2] * m[2][j];
                }
            }
            let z = c[2];
            let zz = z.max(1e-9);
            let px = [k[0][0] * c[0] / zz + k[0][2], k[1][1] * c[1] / zz + k[1][2]];
            let ok = z > 0.3 && px[0] >= 0.0 && px[0] < 640.0 && px[1] >= 0.0 && px[1] < 360.0;
            ([px[0] as f32, px[1] as f32], ok)
        })
        .unzip()
}

/// Up to n visible points' noisy pixels, descriptors and indices.
pub fn features_idx(
    pts: &[[f64; 3]],
    desc: &[XDesc],
    pose: Pose3,
    r: &mut Rng,
    tilt_deg: f64,
    n: usize,
) -> (XFeatures, Vec<usize>) {
    let (px, ok) = project(pts, pose, tilt_deg);
    let vis: Vec<usize> = (0..pts.len()).filter(|&i| ok[i]).collect();
    let pick: Vec<usize> = r
        .choice(vis.len(), n.min(vis.len()))
        .iter()
        .map(|&i| vis[i])
        .collect();
    // (px[i] + rng.normal(0, 0.5, (m, 2))).astype(float32): float64 sums
    let kps = pick
        .iter()
        .map(|&i| {
            [
                (px[i][0] as f64 + r.g.normal(0.0, 0.5)) as f32,
                (px[i][1] as f64 + r.g.normal(0.0, 0.5)) as f32,
            ]
        })
        .collect();
    (
        XFeatures {
            kps,
            descs: pick.iter().map(|&i| desc[i]).collect(),
        },
        pick,
    )
}

pub fn features_at(pts: &[[f64; 3]], desc: &[XDesc], pose: Pose3, r: &mut Rng, tilt_deg: f64) -> XFeatures {
    features_idx(pts, desc, pose, r, tilt_deg, 300).0
}

/// The tests' `Ref` / `LmRef`: map images whose retrieve gives every usable image.
pub struct Ref {
    pub poses: Vec<Pose3>,
    pub xfs: Vec<Option<XFeatures>>,
    pub atts: Vec<Option<Attitude>>,
    pub lms: Vec<Option<Vec<[f32; 3]>>>,
    /// the true world point of each keypoint (LmRef)
    pub idx: Vec<Vec<usize>>,
}

impl GeoSource for Ref {
    fn len(&self) -> usize {
        self.poses.len()
    }
    fn pose(&self, e: usize) -> Pose3 {
        self.poses[e]
    }
    fn xf(&self, e: usize) -> Option<&XFeatures> {
        self.xfs[e].as_ref()
    }
    fn att(&self, e: usize) -> Option<Attitude> {
        self.atts[e]
    }
    fn lm(&self, e: usize) -> Option<&[[f32; 3]]> {
        self.lms[e].as_deref()
    }
    fn set_lm(&mut self, e: usize, lm: Vec<[f32; 3]>) {
        self.lms[e] = Some(lm);
    }
    fn retrieve(&self, _d: &[Desc], _k: usize, mask: Option<&[bool]>) -> Vec<usize> {
        (0..self.poses.len())
            .filter(|&i| mask.is_none_or(|m| m[i]))
            .collect()
    }
}

/// The map spots of the tests: every 1.5 m on a grid inside the room.
pub fn grid_spots() -> Vec<[f64; 2]> {
    let mut s = Vec::new();
    for i in 0..5 {
        for j in 0..4 {
            s.push([1.5 + 1.5 * i as f64, 1.5 + 1.5 * j as f64]);
        }
    }
    s
}

/// Map images at spots, 8 headings each (with_att: the synthetic attitude, for the landmarks).
pub fn map_ref(pts: &[[f64; 3]], desc: &[XDesc], r: &mut Rng, spots: &[[f64; 2]], with_att: bool) -> Ref {
    let mut m = Ref {
        poses: Vec::new(),
        xfs: Vec::new(),
        atts: Vec::new(),
        lms: Vec::new(),
        idx: Vec::new(),
    };
    for s in spots {
        for k in 0..8 {
            let pose = [s[0], s[1], k as f64 * PI / 4.0];
            let (xf, idx) = features_idx(pts, desc, pose, r, 0.0, 300);
            m.poses.push(pose);
            m.xfs.push(Some(xf));
            m.atts.push(with_att.then(att));
            m.lms.push(None);
            m.idx.push(idx);
        }
    }
    m
}

/// A turn in place at anchor: n views every 30 deg.
pub fn look(pts: &[[f64; 3]], desc: &[XDesc], anchor: Pose3, r: &mut Rng, n: usize) -> Vec<View> {
    (0..n)
        .map(|k| {
            let rel = k as f64 * 30f64.to_radians();
            let xf = features_at(pts, desc, [anchor[0], anchor[1], anchor[2] + rel], r, 0.0);
            View {
                kp: None,
                desc: vec![[0u8; 32]],
                rel: Rel::Heading(rel),
                xf: Some(xf),
                att: None,
            }
        })
        .collect()
}

/// Views along a drive ending at anchor (rel: each camera pose in the anchor's frame).
pub fn drive_views(pts: &[[f64; 3]], desc: &[XDesc], anchor: Pose3, r: &mut Rng, n: usize) -> Vec<View> {
    (0..n)
        .map(|k| {
            let k = k as f64;
            let rel = [-0.4 * k, 0.05 * k, -0.25 * k];
            let (c, s) = (anchor[2].cos(), anchor[2].sin());
            let pose = [
                anchor[0] + c * rel[0] - s * rel[1],
                anchor[1] + s * rel[0] + c * rel[1],
                anchor[2] + rel[2],
            ];
            View {
                kp: None,
                desc: vec![[0u8; 32]],
                rel: Rel::Pose(rel),
                xf: Some(features_at(pts, desc, pose, r, 0.0)),
                att: None,
            }
        })
        .collect()
}

/// A textured synthetic image: box-blurred random noise (distinctive corners) with random rectangles on it.
pub fn scene(seed: u64, w: usize, h: usize) -> Gray {
    let mut r = Rng::new(seed);
    let noise: Vec<f64> = (0..w * h).map(|_| r.uniform(0.0, 255.0)).collect();
    // two passes of a 5 x 5 box blur, then stretched to 0..255
    let blur = |src: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let (mut s, mut n) = (0.0, 0.0);
                for dy in -2i64..=2 {
                    for dx in -2i64..=2 {
                        let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                            s += src[yy as usize * w + xx as usize];
                            n += 1.0;
                        }
                    }
                }
                out[y * w + x] = s / n;
            }
        }
        out
    };
    let b = blur(&blur(&noise));
    let (lo, hi) = b
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, c), &v| (a.min(v), c.max(v)));
    let mut img: Vec<u8> = b.iter().map(|v| ((v - lo) / (hi - lo) * 255.0) as u8).collect();
    for _ in 0..30 {
        let c = r.int(255) as u8;
        let (x0, y0) = (r.int(w), r.int(h));
        let (rw, rh) = (10 + r.int(70), 10 + r.int(70));
        for y in y0..(y0 + rh).min(h) {
            for x in x0..(x0 + rw).min(w) {
                img[y * w + x] = c;
            }
        }
    }
    Gray::new(w, h, img)
}

/// The same scene from a slightly different viewpoint (shift + rotation about the centre, bilinear, edges
/// reflected) with sensor noise.
pub fn moved(img: &Gray, dx: f64, dy: f64, deg: f64, seed: u64) -> Gray {
    let (w, h) = (img.w as f64, img.h as f64);
    let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
    let mut r = Rng::new(seed + 1000);
    let refl = |v: f64, n: f64| -> f64 {
        let m = v.rem_euclid(2.0 * n);
        if m < n {
            m
        } else {
            2.0 * n - m - 1.0
        }
    };
    let mut out = vec![0u8; img.w * img.h];
    for y in 0..img.h {
        for x in 0..img.w {
            // the source pixel of (x, y): the inverse of the rotation (counter-clockwise in the image) + shift
            let (u, v) = (x as f64 - dx - w / 2.0, y as f64 - dy - h / 2.0);
            let (sx, sy) = (c * u - s * v + w / 2.0, s * u + c * v + h / 2.0);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (ax, ay) = (sx - x0, sy - y0);
            let at = |xx: f64, yy: f64| img.at(refl(xx, w) as usize, refl(yy, h) as usize) as f64;
            let val = at(x0, y0) * (1.0 - ax) * (1.0 - ay)
                + at(x0 + 1.0, y0) * ax * (1.0 - ay)
                + at(x0, y0 + 1.0) * (1.0 - ax) * ay
                + at(x0 + 1.0, y0 + 1.0) * ax * ay;
            out[y * img.w + x] = (val + 4.0 * r.normal()).clamp(0.0, 255.0) as u8;
        }
    }
    Gray::new(img.w, img.h, out)
}
