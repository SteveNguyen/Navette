//! Saved maps and the map tools, synthetic data only. Ports of: tests/test_slam_shadow.py (trim, MapCheck's
//! free_fraction and consistent_part), tests/test_goto.py (prior_layers), tests/test_slam_places.py (reloc
//! `local` fits, the map file round trip). The place database is a small test one ([`TagDb`]): the places port
//! is not this module's.
mod common;

use common::sim2d::Rng;
use common::sim_slam::scenario_default;
use navette_runtime::slam::frontend::{SlamFrontEnd, Submap};
use navette_runtime::slam::mapstore::{self, MapPlaces, PlaceEdit, RawPlaces, SavedMap};
use navette_runtime::slam::maptools::{self, MapCheck, CELL_M, PRIOR_WALL_FRAC};
use navette_runtime::slam::metrics::mean_rows;
use navette_runtime::slam::npz::{load_npz, save_npz, NpyArray};
use navette_runtime::slam::reloc::{local, map_layers};
use navette_runtime::slam::{compose, Pose3};
use serde_json::json;

type P2 = [f64; 2];

/// A place database reduced to what the map code sees: one pose and one tag per image.
#[derive(Clone, Debug, PartialEq, Default)]
struct TagDb {
    poses: Vec<Pose3>,
    tags: Vec<f64>,
}

impl MapPlaces for TagDb {
    fn len(&self) -> usize {
        self.poses.len()
    }
    fn arrays(&self) -> Vec<(String, NpyArray)> {
        vec![
            ("place_poses".into(), NpyArray::f64_rows(&self.poses)),
            ("place_tags".into(), NpyArray::f64_1d(self.tags.clone())),
        ]
    }
    fn vocab_k(&self) -> i64 {
        7
    }
}

impl PlaceEdit for TagDb {
    fn empty_like(&self) -> Self {
        Self::default()
    }
    fn extend_from(&mut self, other: &Self) {
        self.poses.extend(&other.poses);
        self.tags.extend(&other.tags);
    }
    fn push_entry(&mut self, src: &Self, j: usize) {
        self.poses.push(src.poses[j]);
        self.tags.push(src.tags[j]);
    }
}

fn submap(points: Vec<P2>, observed: Vec<P2>, first: i64, last: i64) -> Submap {
    Submap {
        index: 0,
        kind: "travel".into(),
        first,
        anchor_odom: [0.0; 3],
        last: Some(last),
        points: Some(points),
        observed: Some(observed),
    }
}

fn shifted(v: &[P2], dx: f64, dy: f64) -> Vec<P2> {
    v.iter().map(|p| [p[0] + dx, p[1] + dy]).collect()
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|k| a + (b - a) * k as f64 / (n - 1) as f64).collect()
}

// ---------------------------------------------------------------- trim (test_slam_shadow.py)

#[test]
fn trim_drops_the_old_submaps_whose_walls_the_new_ones_confirm() {
    let wall = |x0: f64, y0: f64, y1: f64| {
        let pts: Vec<P2> = linspace(y0, y1, 41).into_iter().map(|y| [x0, y]).collect();
        submap(pts.clone(), shifted(&pts, -0.3, 0.0), -1, -1)
    };
    let old = [
        (wall(1.25, 0.0, 2.0), "a"),
        (wall(5.0, 0.0, 2.0), "a"),
        (wall(1.2, 0.0, 2.0), "b"),
        (wall(1.0, 0.0, 6.0), "a"),
    ];
    let mut saved: SavedMap = SavedMap::new(
        old.iter().map(|(s, _)| s.clone()).collect(),
        vec![[0.0; 3]; 4],
        None,
        json!({}),
    );
    saved.sub_runs = Some(old.iter().map(|(_, r)| r.to_string()).collect());
    let new = [wall(1.0, 0.0, 2.0)];
    let z = [[0.0; 3]];
    assert_eq!(maptools::trim(&saved, &new, &z, &[]), vec![1, 3]);
    assert_eq!(maptools::trim(&saved, &new, &z, &["b"]), vec![1, 2, 3]);
    let unknown: SavedMap = SavedMap::new(saved.submaps.clone(), saved.poses.clone(), None, json!({}));
    assert_eq!(maptools::trim(&unknown, &new, &z, &["b"]), vec![1, 3]);
}

// ---------------------------------------------------------------- MapCheck (test_slam_shadow.py)

/// Walls of a side x side room at (x0, y0) and its floor (cell centres).
fn square(x0: f64, y0: f64, side: f64, step: f64) -> (Vec<P2>, Vec<P2>) {
    let s: Vec<f64> = (0..)
        .map(|k| k as f64 * step)
        .take_while(|&v| v < side + 1e-9)
        .collect();
    let mut walls: Vec<P2> = s.iter().map(|&v| [x0 + v, y0]).collect();
    walls.extend(s.iter().map(|&v| [x0 + v, y0 + side]));
    walls.extend(s.iter().map(|&v| [x0, y0 + v]));
    walls.extend(s.iter().map(|&v| [x0 + side, y0 + v]));
    let g: Vec<f64> = (1..)
        .map(|k| k as f64 * step)
        .take_while(|&v| v < side - 1e-9)
        .collect();
    let floor = g
        .iter()
        .flat_map(|&a| g.iter().map(move |&b| [x0 + a, y0 + b]))
        .collect();
    (walls, floor)
}

fn room_map(subs: Vec<Submap>) -> SavedMap {
    let n = subs.len();
    SavedMap::new(subs, vec![[0.0; 3]; n], None, json!({}))
}

#[test]
fn a_submap_whose_walls_lie_on_the_saved_floor_disagrees() {
    let (walls, floor) = square(0.0, 0.0, 3.0, 0.05);
    let check = MapCheck::new(&room_map(vec![submap(walls.clone(), floor.clone(), -1, -1)]));
    let same = submap(shifted(&walls, 0.05, 0.0), floor.clone(), -1, -1);
    let across_pts = linspace(0.5, 2.5, 41).into_iter().map(|x| [x, 1.5]).collect();
    let across = submap(across_pts, floor.clone(), -1, -1);
    let new_area = submap(shifted(&walls, 10.0, 0.0), shifted(&floor, 10.0, 0.0), -1, -1);
    assert!(check.free_fraction(&same, [0.0; 3]) < 0.05);
    assert!(check.free_fraction(&across, [0.0; 3]) > 0.9);
    assert_eq!(check.free_fraction(&new_area, [0.0; 3]), 0.0);
}

#[test]
fn a_good_submap_agrees_with_a_smeared_saved_map() {
    let (walls, floor) = square(0.0, 0.0, 3.0, 0.05);
    let on_x0: Vec<bool> = walls.iter().map(|p| p[0].abs() < 1e-9).collect();
    let moved = |dx: f64| -> Vec<P2> {
        walls
            .iter()
            .zip(&on_x0)
            .map(|(p, &o)| if o { [p[0] + dx, p[1]] } else { *p })
            .collect()
    };
    let subs = [0.0, 0.0, 0.15, 0.15, 0.3]
        .iter()
        .map(|&dx| submap(moved(dx), floor.clone(), -1, -1))
        .collect();
    let check = MapCheck::new(&room_map(subs));
    let x0_wall: Vec<P2> = walls
        .iter()
        .zip(&on_x0)
        .filter(|(_, &o)| o)
        .map(|(p, _)| [p[0] + 0.15, p[1]])
        .collect();
    let good = submap(x0_wall, floor.clone(), -1, -1);
    let across = submap(
        linspace(0.5, 2.5, 41).into_iter().map(|y| [1.5, y]).collect(),
        floor,
        -1,
        -1,
    );
    assert!(check.free_fraction(&good, [0.0; 3]) < 0.05);
    assert!(check.free_fraction(&across, [0.0; 3]) > 0.9);
}

#[test]
fn a_disagreeing_submap_is_held_out_with_its_images() {
    let (walls, floor) = square(0.0, 0.0, 3.0, 0.05);
    let check = MapCheck::new(&room_map(vec![submap(walls.clone(), floor.clone(), -1, -1)]));
    let db = TagDb {
        poses: (0..6).map(|j| [0.1 * j as f64, 0.0, 0.0]).collect(),
        tags: (0..6).map(|j| j as f64).collect(),
    };
    let good = submap(walls.clone(), floor.clone(), 0, 9);
    let bad_pts = linspace(0.5, 2.5, 41).into_iter().map(|x| [x, 1.5]).collect();
    let bad = submap(bad_pts, floor.clone(), 10, 19);
    let good2 = submap(walls, floor, 20, 29);
    let mut m = SavedMap::new(
        vec![good.clone(), bad, good2.clone()],
        vec![[0.0; 3]; 3],
        Some(db.clone()),
        json!({}),
    );
    m.sub_runs = Some(vec!["r".into(); 3]);
    let kf_frames = [2, 8, 12, 18, 22, 28]; // images 2 and 3 taken during the bad submap
    let (out, kept, n_bad) = check.consistent_part(m, &kf_frames);
    assert_eq!(n_bad, 1);
    assert_eq!(out.submaps, vec![good.clone(), good2]);
    assert_eq!(out.sub_runs, Some(vec!["r".to_string(); 2]));
    assert_eq!(kept, vec![0, 1, 4, 5]);
    assert_eq!(out.places.unwrap().tags, vec![0.0, 1.0, 4.0, 5.0]);
    let one = SavedMap::new(vec![good], vec![[0.0; 3]], Some(db.clone()), json!({}));
    let (same, kept_all, n0) = check.consistent_part(one, &kf_frames);
    assert_eq!(n0, 0);
    assert_eq!(same.places, Some(db));
    assert_eq!(kept_all, (0..6).collect::<Vec<_>>());
}

// ---------------------------------------------------------------- prior_layers (test_goto.py)

#[test]
fn the_prior_keeps_the_walls_most_submaps_saw_and_opens_a_smeared_doorway() {
    let ax: Vec<f64> = (0..40).map(|k| k as f64 * 0.05 + 0.025).collect();
    let ay: Vec<f64> = (0..40).map(|k| -1.0 + k as f64 * 0.05 + 0.025).collect();
    let area: Vec<P2> = ay.iter().flat_map(|&y| ax.iter().map(move |&x| [x, y])).collect();
    let wall: Vec<P2> = ay.iter().map(|&y| [1.025, y]).collect();
    let with_door: Vec<P2> = wall.iter().copied().filter(|p| p[1].abs() > 0.4).collect();
    let mut subs: Vec<Submap> = (0..3)
        .map(|_| submap(with_door.clone(), area.clone(), -1, -1))
        .collect();
    subs.push(submap(wall, area.clone(), -1, -1)); // the drifted one: the doorway shut
    let (walls, seen) = maptools::prior_layers(&subs, [[0.0; 3]; 4], CELL_M, PRIOR_WALL_FRAC);
    assert_eq!(seen.len(), area.len());
    assert!(walls.iter().all(|p| (p[0] - 1.025).abs() < 1e-6));
    assert!(walls.iter().all(|p| p[1].abs() > 0.4));
    assert_eq!(walls.len(), with_door.len());
}

// ---------------------------------------------------------------- reloc.local (test_slam_places.py)

/// Obstacle points of an L-shaped room with a few pieces of furniture (map frame), and observed cells.
fn room(n: usize, seed: u64) -> (Vec<P2>, Vec<P2>) {
    let mut rng = Rng::new(seed);
    let walls = [
        ((0.0, 0.0), (5.0, 0.0)),
        ((5.0, 0.0), (5.0, 3.0)),
        ((5.0, 3.0), (2.0, 3.0)),
        ((2.0, 3.0), (2.0, 5.0)),
        ((2.0, 5.0), (0.0, 5.0)),
        ((0.0, 5.0), (0.0, 0.0)),
        ((1.0, 1.0), (1.6, 1.0)),
        ((3.5, 1.5), (3.5, 2.2)),
        ((0.5, 3.8), (1.2, 3.8)),
    ];
    let mut pts = Vec::new();
    for ((x0, y0), (x1, y1)) in walls {
        for _ in 0..n / walls.len() {
            let t = rng.random();
            pts.push([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]);
        }
    }
    let mut obs = Vec::new();
    for j in 0..100 {
        for i in 0..100 {
            let (x, y) = (i as f64 * 0.05, j as f64 * 0.05);
            if !(x > 2.0 && y > 3.0) {
                obs.push([x, y]);
            }
        }
    }
    (pts, obs)
}

/// Map-frame points seen from an anchor at pose: in the anchor frame.
fn to_anchor(points: &[P2], pose: Pose3) -> Vec<P2> {
    let (c, s) = (pose[2].cos(), pose[2].sin());
    points
        .iter()
        .map(|p| {
            let (dx, dy) = (p[0] - pose[0], p[1] - pose[1]);
            [c * dx + s * dy, -s * dx + c * dy]
        })
        .collect()
}

#[test]
fn local_scan_refinement_recovers_an_offset() {
    let (pts, obs) = room(400, 0);
    let truth = [1.5, 1.8, 20f64.to_radians()];
    let near: Vec<P2> = pts
        .iter()
        .copied()
        .filter(|p| (p[0] - truth[0]).hypot(p[1] - truth[1]) < 2.5)
        .collect();
    let q = to_anchor(&near, truth);
    let guess = [truth[0] + 0.3, truth[1] - 0.2, truth[2] + 10f64.to_radians()];
    let r = local(&pts, &obs, &q, guess, None, false).unwrap();
    let p = r.pose.expect("a fit");
    assert!((p[0] - truth[0]).hypot(p[1] - truth[1]) < 0.06);
    assert!((p[2] - truth[2]).to_degrees().abs() < 2.0);
}

#[test]
fn local_fit_with_the_anchor_far_from_its_points() {
    let (pts, obs) = room(400, 0);
    let anchor = [-9.0, -7.0, 35f64.to_radians()];
    let near: Vec<P2> = pts
        .iter()
        .copied()
        .filter(|p| (p[0] - 2.5).hypot(p[1] - 2.0) < 2.5)
        .collect();
    let q = to_anchor(&near, anchor);
    let centre = mean_rows(&near);
    // the guess: the truth turned 8 deg about the points' centre, then shifted (0.3, -0.2)
    let turn = compose(
        [centre[0], centre[1], 8f64.to_radians()],
        compose([-centre[0], -centre[1], 0.0], anchor),
    );
    let r = local(
        &pts,
        &obs,
        &q,
        [turn[0] + 0.3, turn[1] - 0.2, turn[2]],
        None,
        false,
    )
    .unwrap();
    let p = r.pose.expect("a fit");
    assert!((p[2] - anchor[2]).to_degrees().abs() < 1.0);
    let c = mean_rows(&q);
    let placed = compose(p, [c[0], c[1], 0.0]);
    assert!((placed[0] - centre[0]).hypot(placed[1] - centre[1]) < 0.06);
}

// ---------------------------------------------------------------- map files (test_slam_places.py)

fn random_rows(rng: &mut Rng, n: usize) -> Vec<P2> {
    (0..n).map(|_| [rng.random(), rng.random()]).collect()
}

#[test]
fn map_file_round_trip() {
    let mut rng = Rng::new(1);
    let subs: Vec<Submap> = (0..3)
        .map(|k| Submap {
            index: k,
            kind: if k % 2 == 1 { "spin" } else { "travel" }.into(),
            first: 0,
            anchor_odom: [0.0; 3],
            last: Some(1),
            points: Some(random_rows(&mut rng, 20 + k)),
            observed: Some(random_rows(&mut rng, 50 + k)),
        })
        .collect();
    let poses = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [2.0, 1.0, -0.5]];
    let db = TagDb {
        poses: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        tags: vec![1.0, 2.0],
    };
    let dir = common::tmp_dir("maps");
    let path = dir.join("home.npz");
    mapstore::save(
        &path,
        &SavedMap::new(
            subs.clone(),
            poses.clone(),
            Some(db.clone()),
            json!({"home": "test"}),
        ),
    )
    .unwrap();
    assert!(!dir.join("home.npz.tmp.npz").exists());
    let m = mapstore::load(&path).unwrap();
    assert_eq!(m.meta, json!({"home": "test"}));
    assert_eq!(m.poses, poses);
    for (a, b) in m.submaps.iter().zip(&subs) {
        assert_eq!(
            (&a.kind, &a.points, &a.observed),
            (&b.kind, &b.points, &b.observed)
        );
        assert_eq!((a.first, a.last), (-1, Some(-1))); // frames are not kept
    }
    assert_eq!(m.sub_runs, Some(vec![String::new(); 3]));
    let raw = m.places.clone().expect("places");
    assert_eq!(raw.len(), 2);
    assert_eq!(raw.stored_vocab_k(), Some(7));
    assert_eq!(raw.arrays["place_poses"].to_rows::<3>().unwrap(), db.poses);
    assert_eq!(raw.arrays["place_tags"].to_f64().unwrap(), db.tags);
    let (pts, _) = map_layers(&m.submaps, m.poses.iter().copied());
    assert_eq!(
        pts.len(),
        subs.iter()
            .map(|s| s.points.as_ref().unwrap().len())
            .sum::<usize>()
    );
    // the places port builds its database from the raw arrays
    let back = m
        .clone()
        .map_places(|r: RawPlaces| -> Result<TagDb, String> {
            Ok(TagDb {
                poses: r.arrays["place_poses"].to_rows::<3>()?,
                tags: r.arrays["place_tags"].to_f64().ok_or("tags")?,
            })
        })
        .unwrap();
    assert_eq!(back.places, Some(db));
    // a raw database saves back unchanged
    let again = dir.join("again.npz");
    mapstore::save(&again, &m).unwrap();
    assert_eq!(std::fs::read(&again).unwrap(), std::fs::read(&path).unwrap());
    // a map written compressed (before 2026-11-28) loads the same
    let old = dir.join("old.npz");
    let a = load_npz(&path).unwrap();
    save_npz(&old, a.iter().map(|(k, v)| (k.as_str(), v)), true).unwrap();
    assert_eq!(mapstore::load(&old).unwrap(), m);
    // a map without places loads without
    let bare = dir.join("bare.npz");
    mapstore::save(&bare, &SavedMap::<RawPlaces>::new(subs, poses, None, json!({}))).unwrap();
    assert!(mapstore::load(&bare).unwrap().places.is_none());
}

#[test]
fn a_front_end_map_saves_its_corrected_submaps() {
    let seq = scenario_default(0, 1);
    let mut fe = SlamFrontEnd::new(None, true).unwrap();
    for i in 0..seq.len() {
        fe.add(
            seq.t[i],
            seq.odom[i],
            &seq.scan(i),
            seq.cam_h[i],
            seq.cam_heading[i],
            seq.glance[i],
        )
        .unwrap();
    }
    fe.finish().unwrap();
    let m: SavedMap<RawPlaces> = mapstore::from_frontend(&fe, None, Some(json!({"runs": ["a"]})));
    assert!(!m.submaps.is_empty() && m.submaps.len() == m.poses.len());
    let nodes = fe.graph.poses();
    for (s, p) in m.submaps.iter().zip(&m.poses) {
        assert_eq!(*p, [nodes[s.index].x, nodes[s.index].y, nodes[s.index].theta]);
    }
    let path = common::tmp_dir("maps").join("fe.npz");
    mapstore::save(&path, &m).unwrap();
    let l = mapstore::load(&path).unwrap();
    assert_eq!(l.poses, m.poses);
    assert!(l
        .submaps
        .iter()
        .zip(&m.submaps)
        .all(|(a, b)| a.points == b.points && a.observed == b.observed));
}

// ---------------------------------------------------------------- merge (slam_shadow.py)

#[test]
fn merge_appends_submaps_images_and_runs() {
    let (walls, floor) = square(0.0, 0.0, 1.0, 0.1);
    let s = |first| submap(walls.clone(), floor.clone(), first, first + 5);
    let db = |t: f64| TagDb {
        poses: vec![[t, 0.0, 0.0]],
        tags: vec![t],
    };
    let mut a = SavedMap::new(
        vec![s(0), s(6)],
        vec![[0.0; 3], [1.0, 0.0, 0.0]],
        Some(db(1.0)),
        json!({"home": "h", "runs": ["a"]}),
    );
    a.sub_runs = Some(vec!["a".into(); 2]);
    let b = SavedMap::new(
        vec![s(0)],
        vec![[2.0, 0.0, 0.0]],
        Some(db(2.0)),
        json!({"runs": ["b"]}),
    );
    let m = maptools::merge(&a, &b);
    assert_eq!(
        m.submaps.iter().map(|s| s.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(m.poses, vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
    assert_eq!(m.meta, json!({"home": "h", "runs": ["a", "b"]}));
    assert_eq!(m.sub_runs, Some(vec!["a".into(), "a".into(), String::new()]));
    assert_eq!(m.places.unwrap().tags, vec![1.0, 2.0]);
    let no_a = SavedMap::new(a.submaps.clone(), a.poses.clone(), None, json!({}));
    assert_eq!(maptools::merge(&no_a, &b).places.unwrap().tags, vec![2.0]);
    let no_b = SavedMap::<TagDb>::new(vec![], vec![], None, json!({}));
    assert!(maptools::merge(&no_a, &no_b).places.is_none());
}
