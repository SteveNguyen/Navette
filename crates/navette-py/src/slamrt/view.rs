//! `navette.runtime.slam_view`: the SLAM shadow's picture for the status page (navette_runtime::slam::view,
//! drawn with navette-vision's cv2-exact primitives). `SlamView`, its constants, `fit`.

use pyo3::prelude::*;

use navette_core::geometry::Point2;
use navette_runtime::slam::view::{self as v, SlamView};

use super::conv::{json_py, rows_any, some, to_py, vec_any, vec_py};

/// map_points: (N, 2) obstacle points of the saved map (map frame), or empty (a new home: the view follows
/// the chunk). The background (white + the map) is drawn once.
#[pyclass(name = "SlamView", module = "navette.runtime.slam_view")]
pub struct PySlamView {
    inner: SlamView,
}

fn pose_opt(o: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[f64; 3]>> {
    some(o)
        .map(|p| -> PyResult<[f64; 3]> {
            let v: Vec<f64> = vec_any(p, "float64")?;
            if v.len() < 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "a pose is (x, y, heading)",
                ));
            }
            Ok([v[0], v[1], v[2]])
        })
        .transpose()
}

#[pymethods]
impl PySlamView {
    #[new]
    fn new(map_points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pts: Vec<Point2> = rows_any(map_points)?;
        Ok(Self {
            inner: SlamView::new(pts),
        })
    }

    #[getter]
    fn map_points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        super::conv::rows_py(py, &self.inner.map_points)
    }

    /// How a pixel of the picture maps to the map frame: {"x_max", "y_max", "k", "top"}, None before the
    /// first picture.
    fn frame<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner.frame().map(|f| json_py(py, &f)).transpose()
    }

    /// Map points (N, 2) -> (col, row, inside) arrays.
    fn _px<'py>(
        &self,
        py: Python<'py>,
        pts: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if self.inner.frame().is_none() {
            return Err(pyo3::exceptions::PyTypeError::new_err("no frame yet"));
        }
        let pts: Vec<Point2> = rows_any(pts)?;
        let (mut col, mut row, mut ok) = (Vec::new(), Vec::new(), Vec::new());
        for p in &pts {
            let (c, r, o) = self.inner.px(p);
            col.push(c);
            row.push(r);
            ok.push(o);
        }
        Ok((vec_py(py, &col), vec_py(py, &row), vec_py(py, &ok)))
    }

    /// The picture (h, w, 3) BGR uint8: chunk_points ((N, 2), map frame) in orange, robot (x, y, heading) or
    /// None, goal (x, y, heading) in green or None.
    #[pyo3(signature = (chunk_points=None, robot=None, line1="", line2="", goal=None))]
    fn draw<'py>(
        &mut self,
        py: Python<'py>,
        chunk_points: Option<&Bound<'py, PyAny>>,
        robot: Option<&Bound<'py, PyAny>>,
        line1: &str,
        line2: &str,
        goal: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pts: Option<Vec<Point2>> = some(chunk_points).map(rows_any).transpose()?;
        let (robot, goal) = (pose_opt(robot)?, pose_opt(goal)?);
        let img = self.inner.draw(pts.as_deref(), robot, line1, line2, goal);
        Ok(to_py(py, &[img.h, img.w, 3], &img.data)?.into_any())
    }
}

/// text cut (with '...') to fit width px at FONT.
#[pyfunction]
fn fit(text: &str, width: i32) -> String {
    v::fit(text, width)
}

fn bgr(c: [u8; 3]) -> (u8, u8, u8) {
    (c[0], c[1], c[2])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlamView>()?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add("SIZE", v::SIZE as i64)?;
    m.add("MARGIN_M", v::MARGIN_M)?;
    m.add("GREY", bgr(v::GREY))?;
    m.add("ORANGE", bgr(v::ORANGE))?;
    m.add("ROBOT", bgr(v::ROBOT))?;
    m.add("GOAL", bgr(v::GOAL))?;
    m.add("TOP", v::TOP)?;
    m.add("FONT", v::FONT)?;
    Ok(())
}
