//! Port of slam/data.py: offline SLAM data, a sequence of frames (time, odometry pose, scan, camera height,
//! optional ground truth) saved as one `.npz` of plain arrays (see the Python module for the frames).
//!
//! A scan is navette-core's [`Scan`] (Python: the dict of its six arrays, `scan_dict`); [`scan_dict`] /
//! [`to_scan`] convert between it and the arrays as numpy holds them ([`NpyArray`]s), the form of the files.
//!
//! Also here, for the files' JSON `meta`: [`py_float_repr`] and [`py_json_dumps`], Python's `repr(float)` and
//! `json.dumps(obj)` (default separators, ensure_ascii), so that a file written here holds the bytes Python's
//! would.

use std::collections::BTreeMap;
use std::path::Path;

use navette_core::scan::Scan;
use serde_json::Value;

use super::npz::{load_npz, save_npz, NpyArray, NpyData};
use super::Pose3;

/// The per-frame arrays of a scan, in navette.Scan's argument order (bearing_deg is per sequence).
pub const SCAN_KEYS: [&str; 5] = ["seen", "obstacle", "near", "floor", "closest"];

/// One frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    /// s, capture time
    pub t: f64,
    /// (x, y, theta) of the base in the odom frame (m, m, rad)
    pub odom: Pose3,
    pub scan: Scan,
    /// m, camera height above the floor
    pub cam_h: f64,
    /// rad, camera heading in the base frame
    pub cam_heading: f64,
    /// (x, y, theta) true base pose in the world frame, if known
    pub gt: Option<Pose3>,
    /// a head-glance frame (camera looking down at the floor right ahead; robot still)
    pub glance: bool,
}

impl Keyframe {
    /// (x, y, theta) of the scan's frame in odom: the pose the navigator's grid gets with this scan.
    pub fn scan_pose(&self) -> Pose3 {
        [self.odom[0], self.odom[1], self.odom[2] + self.cam_heading]
    }
}

/// The six arrays of a scan as numpy holds them (data.py `scan_dict`: float64 / bool copies), by name.
pub fn scan_dict(scan: &Scan) -> BTreeMap<String, NpyArray> {
    let mut d = BTreeMap::new();
    d.insert("bearing_deg".into(), NpyArray::f64_1d(scan.bearing_deg.clone()));
    d.insert("seen".into(), NpyArray::bool_1d(scan.seen.clone()));
    d.insert("obstacle".into(), NpyArray::f64_1d(scan.obstacle.clone()));
    d.insert("near".into(), NpyArray::bool_1d(scan.near.clone()));
    d.insert("floor".into(), NpyArray::f64_1d(scan.floor.clone()));
    d.insert("closest".into(), NpyArray::f64_1d(scan.closest.clone()));
    d
}

fn as_bool(a: &NpyArray) -> Option<Vec<bool>> {
    match &a.data {
        NpyData::Bool(v) => Some(v.clone()),
        _ => a.to_f64().map(|v| v.iter().map(|&x| x != 0.0).collect()),
    }
}

/// The Scan of a dict of its arrays (data.py `to_scan`; numpy's casts: numbers to float64, to bool by != 0).
pub fn to_scan(d: &BTreeMap<String, NpyArray>) -> Result<Scan, String> {
    let get = |k: &str| d.get(k).ok_or_else(|| format!("scan without {k}"));
    let f = |k: &str| get(k)?.to_f64().ok_or_else(|| format!("scan {k}: not numbers"));
    let b = |k: &str| as_bool(get(k)?).ok_or_else(|| format!("scan {k}: not booleans"));
    let s = Scan {
        bearing_deg: f("bearing_deg")?,
        seen: b("seen")?,
        obstacle: f("obstacle")?,
        near: b("near")?,
        floor: f("floor")?,
        closest: f("closest")?,
    };
    let n = s.len();
    if [
        s.seen.len(),
        s.obstacle.len(),
        s.near.len(),
        s.floor.len(),
        s.closest.len(),
    ] != [n; 5]
    {
        return Err("Scan arrays must all have the same length".into());
    }
    Ok(s)
}

/// The per-frame scan arrays of a sequence: (N, S) each, row-major (frame i = row i).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SeqScans {
    pub seen: Vec<bool>,
    pub obstacle: Vec<f64>,
    pub near: Vec<bool>,
    pub floor: Vec<f64>,
    pub closest: Vec<f64>,
}

/// N frames in columns (data.py `Sequence`). meta: a JSON object (where the data comes from, scenario
/// parameters...).
#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    pub t: Vec<f64>,
    pub odom: Vec<Pose3>,
    pub cam_h: Vec<f64>,
    pub cam_heading: Vec<f64>,
    pub glance: Vec<bool>,
    pub bearing_deg: Vec<f64>,
    pub scans: SeqScans,
    pub gt: Option<Vec<Pose3>>,
    pub meta: Value,
}

impl Sequence {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// Frame i.
    pub fn get(&self, i: usize) -> Keyframe {
        Keyframe {
            t: self.t[i],
            odom: self.odom[i],
            scan: self.scan(i),
            cam_h: self.cam_h[i],
            cam_heading: self.cam_heading[i],
            gt: self.gt.as_ref().map(|g| g[i]),
            glance: self.glance[i],
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = Keyframe> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Frame i's scan.
    pub fn scan(&self, i: usize) -> Scan {
        let s = self.bearing_deg.len();
        let r = i * s..(i + 1) * s;
        Scan {
            bearing_deg: self.bearing_deg.clone(),
            seen: self.scans.seen[r.clone()].to_vec(),
            obstacle: self.scans.obstacle[r.clone()].to_vec(),
            near: self.scans.near[r.clone()].to_vec(),
            floor: self.scans.floor[r.clone()].to_vec(),
            closest: self.scans.closest[r].to_vec(),
        }
    }

    /// (N, 3) poses of the scans in odom (theta + cam_heading).
    pub fn scan_poses(&self) -> Vec<Pose3> {
        self.odom
            .iter()
            .zip(&self.cam_heading)
            .map(|(p, h)| [p[0], p[1], p[2] + h])
            .collect()
    }

    /// The Sequence of keyframes. Ground truth is kept only if every frame has one. An error without frames,
    /// or when a frame's scan sectors differ from the first frame's.
    pub fn from_keyframes(frames: &[Keyframe], meta: Option<Value>) -> Result<Self, String> {
        let first = frames.first().ok_or("no frames")?;
        let bearing = first.scan.bearing_deg.clone();
        let mut scans = SeqScans::default();
        for f in frames {
            if f.scan.bearing_deg != bearing {
                return Err(format!(
                    "frame at t={}: scan sectors differ from the first frame's",
                    py_float_repr(f.t)
                ));
            }
            scans.seen.extend_from_slice(&f.scan.seen);
            scans.obstacle.extend_from_slice(&f.scan.obstacle);
            scans.near.extend_from_slice(&f.scan.near);
            scans.floor.extend_from_slice(&f.scan.floor);
            scans.closest.extend_from_slice(&f.scan.closest);
        }
        let has_gt = frames.iter().all(|f| f.gt.is_some());
        Ok(Self {
            t: frames.iter().map(|f| f.t).collect(),
            odom: frames.iter().map(|f| f.odom).collect(),
            cam_h: frames.iter().map(|f| f.cam_h).collect(),
            cam_heading: frames.iter().map(|f| f.cam_heading).collect(),
            glance: frames.iter().map(|f| f.glance).collect(),
            bearing_deg: bearing,
            scans,
            gt: has_gt.then(|| frames.iter().map(|f| f.gt.unwrap()).collect()),
            meta: meta.unwrap_or_else(|| Value::Object(Default::default())),
        })
    }

    /// The arrays of the file, in data.py's order.
    pub fn arrays(&self) -> Vec<(String, NpyArray)> {
        let (n, s) = (self.len(), self.bearing_deg.len());
        let mut a = vec![
            ("t".to_string(), NpyArray::f64_1d(self.t.clone())),
            ("odom".into(), NpyArray::f64_rows(&self.odom)),
            ("cam_h".into(), NpyArray::f64_1d(self.cam_h.clone())),
            ("cam_heading".into(), NpyArray::f64_1d(self.cam_heading.clone())),
            ("glance".into(), NpyArray::bool_1d(self.glance.clone())),
            ("bearing_deg".into(), NpyArray::f64_1d(self.bearing_deg.clone())),
            ("meta".into(), NpyArray::scalar_str(&py_json_dumps(&self.meta))),
            (
                "scan_seen".into(),
                NpyArray::new(vec![n, s], NpyData::Bool(self.scans.seen.clone())),
            ),
            (
                "scan_obstacle".into(),
                NpyArray::new(vec![n, s], NpyData::F64(self.scans.obstacle.clone())),
            ),
            (
                "scan_near".into(),
                NpyArray::new(vec![n, s], NpyData::Bool(self.scans.near.clone())),
            ),
            (
                "scan_floor".into(),
                NpyArray::new(vec![n, s], NpyData::F64(self.scans.floor.clone())),
            ),
            (
                "scan_closest".into(),
                NpyArray::new(vec![n, s], NpyData::F64(self.scans.closest.clone())),
            ),
        ];
        if let Some(gt) = &self.gt {
            a.push(("gt".into(), NpyArray::f64_rows(gt)));
        }
        a
    }

    /// One .npz, compressed as data.py's (scans are mostly inf / False); meta stored as JSON.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let a = self.arrays();
        save_npz(path, a.iter().map(|(k, v)| (k.as_str(), v)), true)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let z = load_npz(path)?;
        let get = |k: &str| z.get(k).ok_or_else(|| format!("sequence without {k}"));
        let f = |k: &str| get(k)?.to_f64().ok_or_else(|| format!("{k}: not numbers"));
        let b = |k: &str| as_bool(get(k)?).ok_or_else(|| format!("{k}: not booleans"));
        let meta = get("meta")?
            .strings()
            .and_then(|s| s.first())
            .ok_or("meta: not a string")?;
        Ok(Self {
            t: f("t")?,
            odom: get("odom")?.to_rows::<3>()?,
            cam_h: f("cam_h")?,
            cam_heading: f("cam_heading")?,
            glance: b("glance")?,
            bearing_deg: f("bearing_deg")?,
            scans: SeqScans {
                seen: b("scan_seen")?,
                obstacle: f("scan_obstacle")?,
                near: b("scan_near")?,
                floor: f("scan_floor")?,
                closest: f("scan_closest")?,
            },
            gt: match z.get("gt") {
                Some(g) => Some(g.to_rows::<3>()?),
                None => None,
            },
            meta: serde_json::from_str(meta).map_err(|e| e.to_string())?,
        })
    }
}

/// Python's `repr(float)`: the shortest round-trip digits, in fixed notation for exponents -4..16 (always with
/// a fraction: "1.0"), else scientific with a signed two-digit exponent ("1e-05", "1.5e+16"); "nan", "inf".
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    // Rust's {:e}: the shortest round-trip digits, d.ddd e exp
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    let (sign, mant) = match mant.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        let s = if exp >= 0 {
            if n <= exp + 1 {
                format!("{digits}{}.0", "0".repeat((exp + 1 - n) as usize))
            } else {
                let (a, b) = digits.split_at((exp + 1) as usize);
                format!("{a}.{b}")
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        };
        format!("{sign}{s}")
    } else {
        let m = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn py_json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                let x = n.as_f64().unwrap_or(f64::NAN);
                out.push_str(&match py_float_repr(x).as_str() {
                    "nan" => "NaN".to_string(),
                    "inf" => "Infinity".to_string(),
                    "-inf" => "-Infinity".to_string(),
                    s => s.to_string(),
                });
            }
        }
        Value::String(s) => py_json_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (k, x) in a.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (k, (key, x)) in o.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                py_json_str(key, out);
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
    }
}

/// Python's `json.dumps(v)` (separators ", " and ": ", ASCII only, floats as `repr`), keys in their order.
pub fn py_json_dumps(v: &Value) -> String {
    let mut s = String::new();
    py_json(v, &mut s);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_as_python() {
        for (x, s) in [
            (1.0, "1.0"),
            (0.6, "0.6"),
            (1e-5, "1e-05"),
            (1.5e16, "1.5e+16"),
            (1e16, "1e+16"),
            (123456789012345.6, "123456789012345.6"),
            (0.0001, "0.0001"),
            (-2.5, "-2.5"),
            (100.0, "100.0"),
            (0.125, "0.125"),
        ] {
            assert_eq!(py_float_repr(x), s);
        }
        let v: Value = serde_json::from_str(r#"{"a": [1, 2.0, "é"], "b": {"c": null, "d": true}}"#).unwrap();
        assert_eq!(
            py_json_dumps(&v),
            r#"{"a": [1, 2.0, "\u00e9"], "b": {"c": null, "d": true}}"#
        );
    }
}
