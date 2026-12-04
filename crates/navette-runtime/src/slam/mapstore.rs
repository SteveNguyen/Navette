//! Port of slam/mapstore.py: persistent maps (docs/SLAM.md, version 2, item 2), one `.npz` file per home.
//!
//! A saved map holds, in the map frame: the submaps (kind, map pose of the anchor, obstacle points and observed
//! cell centres in the anchor frame, the run that made each), the place database (keyframe images), and meta
//! (free JSON: home name, runs merged). Format [`FORMAT`] 1: one npz, uncompressed (compressed ones still load),
//! written to a temporary file then renamed (a crash never leaves half a map). The arrays are numpy's (see
//! [`super::npz`]): a map written here loads in Python's `mapstore.load` and the other way round.
//!
//! The place database (`places` here) is the seam with the port of places.py (slam/places.rs): this module
//! does not know its layout. A map's places are any type implementing [`MapPlaces`] (what `save` writes: the
//! arrays of Python's `PlaceDB.arrays()` and the vocabulary size `vocab_k`). [`load`] returns them raw
//! ([`RawPlaces`]: every array of the file but the submaps' and meta's, `vocab_k` included), and the places
//! port builds its database from them (Python's `PlaceDB.from_arrays(vocab, a)` after checking `vocab_k`
//! against its vocabulary: `mapstore.load(path, vocab)`), e.g. with [`SavedMap::map_places`]. A raw database
//! saves back unchanged, so a map passes through without a vocabulary. The editing that slam_shadow's merge
//! and MapCheck do on a database is the [`PlaceEdit`] trait (slam/maptools.rs).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use super::data::py_json_dumps;
use super::frontend::{SlamFrontEnd, Submap};
use super::npz::{load_npz, save_npz, NpyArray, NpyData};
use super::Pose3;

pub const FORMAT: i64 = 1;

/// What a saved map needs of a place database: Python's `PlaceDB.arrays()` and its vocabulary size.
pub trait MapPlaces {
    /// Number of keyframe images.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The database as named arrays (`place_poses`, `place_counts`, ...), in the order to write them.
    fn arrays(&self) -> Vec<(String, NpyArray)>;
    /// Words of the vocabulary that made its histograms (written as `vocab_k`).
    fn vocab_k(&self) -> i64;
}

/// The editing slam_shadow does on a map's database (merge, MapCheck.consistent_part): implemented by the
/// places port's PlaceDB.
pub trait PlaceEdit: MapPlaces + Sized {
    /// An empty database with the same vocabulary (Python: `PlaceDB(db.vocab)`).
    fn empty_like(&self) -> Self;
    /// Append other's entries (Python: `db.extend(other)`, T = identity).
    fn extend_from(&mut self, other: &Self);
    /// Append src's entry j (Python: `db.add(src.poses[j], src.kps[j], ..., src.lms[j])`).
    fn push_entry(&mut self, src: &Self, j: usize);
}

/// A map's place arrays as read from its file, not interpreted (see the module doc): every array but the
/// submaps' (`sub_*`), `format` and `meta`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RawPlaces {
    pub arrays: BTreeMap<String, NpyArray>,
}

impl RawPlaces {
    /// The `vocab_k` the map was made with, if written.
    pub fn stored_vocab_k(&self) -> Option<i64> {
        self.arrays
            .get("vocab_k")
            .and_then(|a| a.to_i64())
            .and_then(|v| v.first().copied())
    }
}

impl MapPlaces for RawPlaces {
    fn len(&self) -> usize {
        self.arrays.get("place_poses").map_or(0, |a| a.rows())
    }

    fn arrays(&self) -> Vec<(String, NpyArray)> {
        self.arrays
            .iter()
            .filter(|(k, _)| k.as_str() != "vocab_k")
            .map(|(k, a)| (k.clone(), a.clone()))
            .collect()
    }

    fn vocab_k(&self) -> i64 {
        self.stored_vocab_k().unwrap_or(0)
    }
}

/// mapstore.py `SavedMap`. submaps: front-end submaps (first / last -1 in a loaded map: frames are not
/// kept); poses: the map pose of each submap's anchor; sub_runs: per submap, the run that made it (None:
/// unknown, maps before 2026-11-29).
#[derive(Clone, Debug, PartialEq)]
pub struct SavedMap<P = RawPlaces> {
    pub submaps: Vec<Submap>,
    pub poses: Vec<Pose3>,
    pub places: Option<P>,
    pub meta: Value,
    pub sub_runs: Option<Vec<String>>,
}

impl<P> SavedMap<P> {
    pub fn new(submaps: Vec<Submap>, poses: Vec<Pose3>, places: Option<P>, meta: Value) -> Self {
        Self {
            submaps,
            poses,
            places,
            meta,
            sub_runs: None,
        }
    }

    /// sub_runs, or "" for each submap when unknown.
    pub fn runs_of_submaps(&self) -> Vec<String> {
        match &self.sub_runs {
            Some(r) => r.clone(),
            None => vec![String::new(); self.submaps.len()],
        }
    }

    /// The same map with its places converted (e.g. RawPlaces -> the places port's PlaceDB; None stays None).
    pub fn map_places<Q, E>(self, f: impl FnOnce(P) -> Result<Q, E>) -> Result<SavedMap<Q>, E> {
        Ok(SavedMap {
            submaps: self.submaps,
            poses: self.poses,
            places: self.places.map(f).transpose()?,
            meta: self.meta,
            sub_runs: self.sub_runs,
        })
    }
}

fn empty_meta() -> Value {
    Value::Object(Default::default())
}

/// The closed submaps of a SlamFrontEnd at their corrected poses (its graph's nodes).
pub fn from_frontend<P>(fe: &SlamFrontEnd, places: Option<P>, meta: Option<Value>) -> SavedMap<P> {
    let nodes = fe.graph.poses();
    let subs: Vec<Submap> = fe
        .submaps
        .iter()
        .filter(|s| s.points.is_some())
        .cloned()
        .collect();
    let poses = subs
        .iter()
        .map(|s| [nodes[s.index].x, nodes[s.index].y, nodes[s.index].theta])
        .collect();
    SavedMap::new(subs, poses, places, meta.unwrap_or_else(empty_meta))
}

/// The arrays of a map file, in mapstore.py's order (dtypes as numpy makes them: `sub_kind` of no submap is
/// numpy's empty float64 array, as `np.array([])`).
pub fn map_arrays<P: MapPlaces>(m: &SavedMap<P>) -> Vec<(String, NpyArray)> {
    let counts: Vec<i64> = m
        .submaps
        .iter()
        .flat_map(|s| {
            [
                s.points.as_ref().map_or(0, |v| v.len()) as i64,
                s.observed.as_ref().map_or(0, |v| v.len()) as i64,
            ]
        })
        .collect();
    let n = m.submaps.len();
    let kinds: Vec<String> = m.submaps.iter().map(|s| s.kind.clone()).collect();
    let sub_kind = if kinds.is_empty() {
        NpyArray::new(vec![0], NpyData::F64(vec![]))
    } else {
        NpyArray::strs(kinds)
    };
    let points: Vec<[f64; 2]> = m
        .submaps
        .iter()
        .flat_map(|s| s.points.iter().flatten().copied())
        .collect();
    let observed: Vec<[f64; 2]> = m
        .submaps
        .iter()
        .flat_map(|s| s.observed.iter().flatten().copied())
        .collect();
    let mut a = vec![
        ("format".to_string(), NpyArray::scalar_i64(FORMAT)),
        ("meta".into(), NpyArray::scalar_str(&py_json_dumps(&m.meta))),
        ("sub_kind".into(), sub_kind),
        ("sub_run".into(), NpyArray::strs(m.runs_of_submaps())),
        ("sub_pose".into(), NpyArray::f64_rows(&m.poses)),
        (
            "sub_counts".into(),
            NpyArray::new(vec![n, 2], NpyData::I64(counts)),
        ),
        ("sub_points".into(), NpyArray::f64_rows(&points)),
        ("sub_observed".into(), NpyArray::f64_rows(&observed)),
    ];
    if let Some(p) = &m.places {
        a.extend(p.arrays());
        a.push(("vocab_k".into(), NpyArray::scalar_i64(p.vocab_k())));
    }
    a
}

/// Write the map: to `<path>.tmp.npz`, then renamed over path. Not compressed (robot 1, 2026-11-28: zlib took
/// 11.6 s on the CM4 for 40 -> 29 MB; uncompressed 0.23 s).
pub fn save<P: MapPlaces>(path: impl AsRef<Path>, m: &SavedMap<P>) -> Result<(), String> {
    let path = path.as_ref();
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp.npz");
    let a = map_arrays(m);
    save_npz(&tmp, a.iter().map(|(k, v)| (k.as_str(), v)), false)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn str_of(a: &NpyArray, what: &str) -> Result<String, String> {
    a.strings()
        .and_then(|s| s.first().cloned())
        .ok_or_else(|| format!("{what}: not a string"))
}

/// The saved map, its place arrays raw (None when the file has none: Python's `"place_poses" in a`).
pub fn load(path: impl AsRef<Path>) -> Result<SavedMap<RawPlaces>, String> {
    let path = path.as_ref();
    let mut a = load_npz(path)?;
    let get = |a: &BTreeMap<String, NpyArray>, k: &str| {
        a.get(k)
            .cloned()
            .ok_or_else(|| format!("{}: no {k} in the map", path.display()))
    };
    let format = get(&a, "format")?
        .to_i64()
        .and_then(|v| v.first().copied())
        .ok_or("format: not an integer")?;
    if format != FORMAT {
        return Err(format!(
            "{}: map format {format}, this code reads {FORMAT}",
            path.display()
        ));
    }
    let kinds: Vec<String> = match get(&a, "sub_kind")? {
        k if k.is_empty() => Vec::new(),
        k => k.strings().ok_or("sub_kind: not strings")?.to_vec(),
    };
    let counts = get(&a, "sub_counts")?
        .to_i64()
        .ok_or("sub_counts: not integers")?;
    let poses = get(&a, "sub_pose")?.to_rows::<3>()?;
    let pts = get(&a, "sub_points")?.to_rows::<2>()?;
    let obs = get(&a, "sub_observed")?.to_rows::<2>()?;
    let (mut ip, mut io) = (0usize, 0usize);
    let mut subs = Vec::new();
    for (k, kind) in kinds.iter().enumerate() {
        let (np_, no) = (counts[2 * k] as usize, counts[2 * k + 1] as usize);
        let slice = |v: &[[f64; 2]], a: usize, n: usize| v[a.min(v.len())..(a + n).min(v.len())].to_vec();
        subs.push(Submap {
            index: k,
            kind: kind.clone(),
            first: -1,
            last: Some(-1),
            anchor_odom: poses[k],
            points: Some(slice(&pts, ip, np_)),
            observed: Some(slice(&obs, io, no)),
        });
        ip += np_;
        io += no;
    }
    let meta: Value = serde_json::from_str(&str_of(&get(&a, "meta")?, "meta")?).map_err(|e| e.to_string())?;
    let runs = match a.get("sub_run") {
        Some(r) if r.is_empty() => Some(Vec::new()),
        Some(r) => Some(r.strings().ok_or("sub_run: not strings")?.to_vec()),
        None => None,
    };
    let has_places = a.contains_key("place_poses");
    for k in [
        "format",
        "meta",
        "sub_kind",
        "sub_run",
        "sub_pose",
        "sub_counts",
        "sub_points",
        "sub_observed",
    ] {
        a.remove(k);
    }
    Ok(SavedMap {
        submaps: subs,
        poses,
        places: has_places.then_some(RawPlaces { arrays: a }),
        meta,
        sub_runs: runs,
    })
}
