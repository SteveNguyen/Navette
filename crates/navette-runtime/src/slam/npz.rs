//! numpy's `.npy` / `.npz` files (the map and sequence formats of python/navette/slam), read and written so that
//! numpy loads what this writes (`np.load`) and this loads what numpy writes (`np.savez`, and
//! `np.savez_compressed`: maps written before 2026-11-28 are deflated).
//!
//! The dtypes the SLAM files use: float64, float32, int64, int32, int8, uint8, bool, and unicode strings (numpy
//! writes a `str` array as `<U{n}`: n UTF-32 code units per element, NUL-padded), of any shape including 0-d
//! (`np.array(1)`, `np.array("text")`). Little-endian, C order (what numpy writes on the robot and the laptops).
//!
//! The header is written as numpy's `format.write_array_header_1_0` writes it (keys sorted, Python reprs, padded
//! with spaces to a multiple of 64 bytes, then a newline), so a file holds the same bytes as numpy's.

use std::collections::BTreeMap;
use std::io::{Read, Seek, Write};
use std::path::Path;

/// The values of an array, flat in C order.
#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
    /// `<U{width}`: each string at most `width` characters (numpy strips the trailing NULs on read).
    Str {
        width: usize,
        values: Vec<String>,
    },
}

impl NpyData {
    pub fn len(&self) -> usize {
        match self {
            NpyData::F64(v) => v.len(),
            NpyData::F32(v) => v.len(),
            NpyData::I64(v) => v.len(),
            NpyData::I32(v) => v.len(),
            NpyData::I8(v) => v.len(),
            NpyData::U8(v) => v.len(),
            NpyData::Bool(v) => v.len(),
            NpyData::Str { values, .. } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// numpy's dtype string ('<f8', '|b1', '<U6', ...).
    pub fn descr(&self) -> String {
        match self {
            NpyData::F64(_) => "<f8".into(),
            NpyData::F32(_) => "<f4".into(),
            NpyData::I64(_) => "<i8".into(),
            NpyData::I32(_) => "<i4".into(),
            NpyData::I8(_) => "|i1".into(),
            NpyData::U8(_) => "|u1".into(),
            NpyData::Bool(_) => "|b1".into(),
            NpyData::Str { width, .. } => format!("<U{width}"),
        }
    }
}

/// An n-dimensional numpy array: its shape and its values (C order).
#[derive(Clone, Debug, PartialEq)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

/// numpy's width of `np.array(list_of_str)`: the longest string's length in characters, at least 1.
fn str_width(values: &[String]) -> usize {
    values.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1)
}

impl NpyArray {
    /// Panics if the shape does not hold the values.
    pub fn new(shape: Vec<usize>, data: NpyData) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape {shape:?} for {} values",
            data.len()
        );
        Self { shape, data }
    }

    /// 1-D float64.
    pub fn f64_1d(v: Vec<f64>) -> Self {
        Self::new(vec![v.len()], NpyData::F64(v))
    }

    /// (N, K) float64 of N rows.
    pub fn f64_rows<const K: usize>(rows: &[[f64; K]]) -> Self {
        Self::new(vec![rows.len(), K], NpyData::F64(rows.as_flattened().to_vec()))
    }

    /// 1-D int64.
    pub fn i64_1d(v: Vec<i64>) -> Self {
        Self::new(vec![v.len()], NpyData::I64(v))
    }

    /// 1-D bool.
    pub fn bool_1d(v: Vec<bool>) -> Self {
        Self::new(vec![v.len()], NpyData::Bool(v))
    }

    /// 0-d int64 (`np.array(k)`).
    pub fn scalar_i64(v: i64) -> Self {
        Self::new(vec![], NpyData::I64(vec![v]))
    }

    /// 0-d unicode string (`np.array("text")`).
    pub fn scalar_str(s: &str) -> Self {
        let values = vec![s.to_string()];
        Self::new(
            vec![],
            NpyData::Str {
                width: str_width(&values),
                values,
            },
        )
    }

    /// 1-D unicode strings (`np.array(list_of_str, dtype=str)`: `<U1` when empty).
    pub fn strs(values: Vec<String>) -> Self {
        Self::new(
            vec![values.len()],
            NpyData::Str {
                width: str_width(&values),
                values,
            },
        )
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Number of rows (shape[0]; 1 for a 0-d array, as `len` would fail).
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    /// The values as float64 (numpy's `np.asarray(a, float)`), whatever the numeric dtype; None for strings.
    pub fn to_f64(&self) -> Option<Vec<f64>> {
        Some(match &self.data {
            NpyData::F64(v) => v.clone(),
            NpyData::F32(v) => v.iter().map(|&x| x as f64).collect(),
            NpyData::I64(v) => v.iter().map(|&x| x as f64).collect(),
            NpyData::I32(v) => v.iter().map(|&x| x as f64).collect(),
            NpyData::I8(v) => v.iter().map(|&x| x as f64).collect(),
            NpyData::U8(v) => v.iter().map(|&x| x as f64).collect(),
            NpyData::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
            NpyData::Str { .. } => return None,
        })
    }

    /// The values as int64 (numpy's `int(...)` of integer or bool arrays); None for floats and strings.
    pub fn to_i64(&self) -> Option<Vec<i64>> {
        Some(match &self.data {
            NpyData::I64(v) => v.clone(),
            NpyData::I32(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::I8(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::U8(v) => v.iter().map(|&x| x as i64).collect(),
            NpyData::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            _ => return None,
        })
    }

    /// The rows of an (N, K) numeric array as float64 (an empty array of any shape: no row).
    pub fn to_rows<const K: usize>(&self) -> Result<Vec<[f64; K]>, String> {
        let v = self
            .to_f64()
            .ok_or_else(|| format!("expected numbers, got {}", self.data.descr()))?;
        if v.is_empty() {
            return Ok(Vec::new());
        }
        if self.shape.len() != 2 || self.shape[1] != K {
            return Err(format!("expected shape (N, {K}), got {:?}", self.shape));
        }
        Ok(v.as_chunks::<K>().0.to_vec())
    }

    /// The strings of a unicode array; None for other dtypes.
    pub fn strings(&self) -> Option<&[String]> {
        match &self.data {
            NpyData::Str { values, .. } => Some(values),
            _ => None,
        }
    }
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

/// The `.npy` bytes of an array (format version 1.0, or 2.0 for a header over 64 KiB, as numpy).
pub fn write_npy(a: &NpyArray) -> Vec<u8> {
    let shape = match a.shape.len() {
        0 => "()".to_string(),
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
    let dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        a.data.descr(),
        shape
    );
    // numpy's _wrap_header: header + spaces + '\n', the whole preamble a multiple of 64 bytes (64 spaces when
    // already aligned); version 2.0 (4-byte length) only when the 1.0 length does not fit in 16 bits
    let mut out = Vec::new();
    let hlen = dict.len() + 1;
    let pad1 = 64 - (10 + hlen) % 64;
    let (version, total) = if hlen + pad1 < 65536 {
        (1u8, hlen + pad1)
    } else {
        (2u8, hlen + 64 - (12 + hlen) % 64)
    };
    out.extend_from_slice(b"\x93NUMPY");
    out.push(version);
    out.push(0);
    if version == 1 {
        out.extend_from_slice(&(total as u16).to_le_bytes());
    } else {
        out.extend_from_slice(&(total as u32).to_le_bytes());
    }
    out.extend_from_slice(dict.as_bytes());
    out.extend(std::iter::repeat_n(b' ', total - hlen));
    out.push(b'\n');
    match &a.data {
        NpyData::F64(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        NpyData::F32(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        NpyData::I64(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        NpyData::I32(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        NpyData::I8(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        NpyData::U8(v) => out.extend_from_slice(v),
        NpyData::Bool(v) => v.iter().for_each(|&x| out.push(x as u8)),
        NpyData::Str { width, values } => {
            for s in values {
                let mut n = 0;
                for c in s.chars().take(*width) {
                    out.extend_from_slice(&(c as u32).to_le_bytes());
                    n += 1;
                }
                for _ in n..*width {
                    out.extend_from_slice(&[0; 4]);
                }
            }
        }
    }
    out
}

/// The Python literal of a header value: a quoted string, True / False, or a tuple of ints.
fn header_value<'a>(h: &'a str, key: &str) -> Result<&'a str, String> {
    let k = format!("'{key}':");
    let at = h
        .find(&k)
        .ok_or_else(|| format!("npy header without {key}: {h}"))?;
    let rest = h[at + k.len()..].trim_start();
    let end = if rest.starts_with('(') {
        rest.find(')').map(|i| i + 1)
    } else if let Some(q) = rest.chars().next().filter(|c| *c == '\'' || *c == '"') {
        rest[1..].find(q).map(|i| i + 2)
    } else {
        rest.find([',', '}'])
    }
    .ok_or_else(|| format!("bad npy header: {h}"))?;
    Ok(rest[..end].trim())
}

/// An array from `.npy` bytes.
pub fn read_npy(b: &[u8]) -> Result<NpyArray, String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => {
            if b.len() < 12 {
                return Err("truncated .npy header".into());
            }
            (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
        }
        v => return Err(format!(".npy format version {v} not supported")),
    };
    let header =
        std::str::from_utf8(b.get(start..start + hlen).ok_or("truncated .npy header")?).map_err(err)?;
    let descr = header_value(header, "descr")?.trim_matches(['\'', '"']);
    if header_value(header, "fortran_order")? != "False" {
        return Err("Fortran-ordered .npy arrays are not supported".into());
    }
    let shape_s = header_value(header, "shape")?;
    let shape: Vec<usize> = shape_s
        .trim_matches(['(', ')'])
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(err))
        .collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let body = &b[start + hlen..];
    fn take<const W: usize, T>(body: &[u8], n: usize, f: impl Fn([u8; W]) -> T) -> Result<Vec<T>, String> {
        let need = n * W;
        if body.len() < need {
            return Err(format!(".npy data: {} bytes for {need}", body.len()));
        }
        Ok(body[..need].as_chunks::<W>().0.iter().map(|c| f(*c)).collect())
    }
    let data = match descr {
        "<f8" => NpyData::F64(take(body, n, f64::from_le_bytes)?),
        "<f4" => NpyData::F32(take(body, n, f32::from_le_bytes)?),
        "<i8" => NpyData::I64(take(body, n, i64::from_le_bytes)?),
        "<i4" => NpyData::I32(take(body, n, i32::from_le_bytes)?),
        "|i1" => NpyData::I8(take(body, n, i8::from_le_bytes)?),
        "|u1" => NpyData::U8(take(body, n, |x: [u8; 1]| x[0])?),
        "|b1" => NpyData::Bool(take(body, n, |x: [u8; 1]| x[0] != 0)?),
        d if d.starts_with("<U") => {
            let width: usize = d[2..].parse().map_err(err)?;
            let units = take(body, n * width, u32::from_le_bytes)?;
            let values = if width == 0 {
                vec![String::new(); n]
            } else {
                units
                    .chunks_exact(width)
                    .map(|c| {
                        // numpy strips the trailing NULs
                        let end = c.iter().rposition(|&u| u != 0).map_or(0, |i| i + 1);
                        c[..end]
                            .iter()
                            .map(|&u| char::from_u32(u).ok_or_else(|| format!("bad code point {u}")))
                            .collect::<Result<String, String>>()
                    })
                    .collect::<Result<_, _>>()?
            };
            NpyData::Str { width, values }
        }
        d => return Err(format!(".npy dtype {d} not supported")),
    };
    Ok(NpyArray { shape, data })
}

/// The arrays of an `.npz` (stored or deflated members `<name>.npy`), by name.
pub fn read_npz<R: Read + Seek>(r: R) -> Result<BTreeMap<String, NpyArray>, String> {
    let mut z = zip::ZipArchive::new(r).map_err(err)?;
    let mut out = BTreeMap::new();
    for i in 0..z.len() {
        let mut f = z.by_index(i).map_err(err)?;
        let name = f.name().to_string();
        let mut b = Vec::with_capacity(f.size() as usize);
        f.read_to_end(&mut b).map_err(err)?;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.insert(key, read_npy(&b).map_err(|e| format!("{name}: {e}"))?);
    }
    Ok(out)
}

/// `np.load(path)` of an `.npz`: every array, by name.
pub fn load_npz(path: impl AsRef<Path>) -> Result<BTreeMap<String, NpyArray>, String> {
    let path = path.as_ref();
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_npz(std::io::BufReader::new(f)).map_err(|e| format!("{}: {e}", path.display()))
}

/// An `.npz` of the arrays in the given order (`np.savez`; compressed: `np.savez_compressed`).
pub fn write_npz<'a, W: Write + Seek>(
    w: W,
    arrays: impl IntoIterator<Item = (&'a str, &'a NpyArray)>,
    compressed: bool,
) -> Result<W, String> {
    let mut z = zip::ZipWriter::new(w);
    let method = if compressed {
        zip::CompressionMethod::Deflated
    } else {
        zip::CompressionMethod::Stored
    };
    for (name, a) in arrays {
        let b = write_npy(a);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(method)
            .large_file(b.len() as u64 >= 0xFFFF_FFFF);
        z.start_file(format!("{name}.npy"), opts).map_err(err)?;
        z.write_all(&b).map_err(err)?;
    }
    z.finish().map_err(err)
}

/// `np.savez(path, **arrays)` (compressed: `np.savez_compressed`), the arrays in the given order.
pub fn save_npz<'a>(
    path: impl AsRef<Path>,
    arrays: impl IntoIterator<Item = (&'a str, &'a NpyArray)>,
    compressed: bool,
) -> Result<(), String> {
    let path = path.as_ref();
    let f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let w = write_npz(std::io::BufWriter::new(f), arrays, compressed)?;
    w.into_inner()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .sync_all()
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_as_numpy() {
        let a = NpyArray::f64_rows(&[[1.0, 2.0, 3.0]]);
        let b = write_npy(&a);
        let h = std::str::from_utf8(&b[10..10 + u16::from_le_bytes([b[8], b[9]]) as usize]).unwrap();
        assert_eq!(
            h.trim_end(),
            "{'descr': '<f8', 'fortran_order': False, 'shape': (1, 3), }"
        );
        assert_eq!((10 + h.len()) % 64, 0);
        assert_eq!(read_npy(&b).unwrap(), a);
    }

    #[test]
    fn round_trips() {
        let arrays = [
            NpyArray::scalar_i64(1),
            NpyArray::scalar_str("{\"a\": \"é\"}"),
            NpyArray::strs(vec!["spin".into(), "travel".into()]),
            NpyArray::strs(vec![]),
            NpyArray::new(vec![2, 2], NpyData::F32(vec![1.0, 2.0, 3.0, 4.5])),
            NpyArray::new(vec![0, 2], NpyData::F64(vec![])),
            NpyArray::new(vec![3], NpyData::I8(vec![-1, 0, 1])),
            NpyArray::new(vec![1, 3], NpyData::U8(vec![0, 7, 255])),
            NpyArray::bool_1d(vec![true, false]),
        ];
        for a in &arrays {
            assert_eq!(&read_npy(&write_npy(a)).unwrap(), a);
        }
        for compressed in [false, true] {
            let named: Vec<(String, NpyArray)> = arrays
                .iter()
                .enumerate()
                .map(|(k, a)| (format!("a{k}"), a.clone()))
                .collect();
            let w = write_npz(
                std::io::Cursor::new(Vec::new()),
                named.iter().map(|(k, a)| (k.as_str(), a)),
                compressed,
            )
            .unwrap();
            let back = read_npz(std::io::Cursor::new(w.into_inner())).unwrap();
            for (k, a) in &named {
                assert_eq!(&back[k], a);
            }
        }
    }
}
