//! Port of slam/reloc.py: floor-scan refinement of a relocalisation (docs/SLAM.md, version 2, item 3).
//! [`local`] matches a look's spin submap around a pose found from the images (navette.slam.georeloc), in the
//! map's obstacle points ([`map_layers`]), with the loop-closure checks; it mostly sharpens the heading. It is
//! also the "nudged, not carried" check after a handling. See the Python module for the measurements.

use navette_core::geometry::{Point2, Pose2};
use navette_core::slam::scan_matcher::{
    self, LikelihoodGrid, LikelihoodGridParams, MatchParams, MatchResult,
};

use super::data::py_float_repr;
use super::frontend::{to_map, Submap};
use super::metrics::mean_rows;
use super::{compose, Pose3};

/// reloc.py `RelocParams` (same defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct RelocParams {
    /// the loop-closure checks (SlamParams' values)
    pub min_score: f64,
    pub min_observed_frac: f64,
    pub min_observed_points: usize,
    /// sqrt(lambda_max) of the xy covariance (m)
    pub max_cond_m: f64,
    /// heading sigma (deg)
    pub max_cond_deg: f64,
    /// local(): window half-widths around the given pose
    pub local_xy_m: f64,
    pub local_th_deg: f64,
    /// likelihood grid, as SlamParams
    pub match_res: f64,
    /// walls of a floor-scan map are 10-20 cm thick (see reloc.py)
    pub match_sigma: f64,
}

impl Default for RelocParams {
    fn default() -> Self {
        Self {
            min_score: 0.6,
            min_observed_frac: 0.5,
            min_observed_points: 60,
            max_cond_m: 0.1,
            max_cond_deg: 5.0,
            local_xy_m: 0.8,
            local_th_deg: 30.0,
            match_res: 0.05,
            match_sigma: 0.10,
        }
    }
}

/// reloc.py `RelocResult`.
#[derive(Clone, Debug, PartialEq)]
pub struct RelocResult {
    pub accepted: bool,
    pub reason: String,
    /// anchor pose of the look in the map frame
    pub pose: Option<Pose3>,
    /// the match's score
    pub score: f64,
    pub n: usize,
    pub n_obs: usize,
    pub sigma_xy: f64,
    pub sigma_th: f64,
}

impl RelocResult {
    fn rejected(reason: String) -> Self {
        Self {
            accepted: false,
            reason,
            pose: None,
            score: 0.0,
            n: 0,
            n_obs: 0,
            sigma_xy: f64::NAN,
            sigma_th: f64::NAN,
        }
    }
}

/// (obstacle points, observed cell centres) of closed submaps in the map frame; poses[k]: the map pose of
/// submaps[k]'s anchor (zip: the shorter of the two counts).
pub fn map_layers<'a>(
    submaps: impl IntoIterator<Item = &'a Submap>,
    poses: impl IntoIterator<Item = Pose3>,
) -> (Vec<Point2>, Vec<Point2>) {
    let (mut pts, mut obs) = (Vec::new(), Vec::new());
    for (sm, p) in submaps.into_iter().zip(poses) {
        if let Some(src) = &sm.points {
            pts.extend(to_map(p, src));
        }
        if let Some(src) = &sm.observed {
            obs.extend(to_map(p, src));
        }
    }
    (pts, obs)
}

/// The loop-closure checks on one match result: None if it passes, else the reason.
fn check(r: &MatchResult, p: &RelocParams) -> Option<String> {
    let (n, n_obs) = (r.n, r.observed);
    let need = p
        .min_observed_points
        .max((p.min_observed_frac * n as f64).ceil() as usize);
    let sxy = r.xy_eigenvalues[1].sqrt();
    let sth = r.covariance[2][2].sqrt().to_degrees();
    if n_obs < need {
        Some(format!("observed query points {n_obs} of {n}"))
    } else if r.score < p.min_score {
        Some(format!("score {:.2} < {}", r.score, py_float_repr(p.min_score)))
    } else if sxy > p.max_cond_m {
        Some(format!("ill-conditioned xy {sxy:.2} m"))
    } else if sth > p.max_cond_deg {
        Some(format!("ill-conditioned theta {sth:.1} deg"))
    } else {
        None
    }
}

/// The query points (anchor frame) matched in one window (local_xy_m, local_th_deg) around guess (map pose),
/// with the loop-closure checks; the search runs in the query's centre frame (see reloc.py `local`).
/// floor_at_guess: the observed-score floor is also the fraction observed at the guess. An `Err`: what raised
/// in Python (a core error, e.g. a grid too large).
pub fn local(
    map_points: &[Point2],
    map_observed: &[Point2],
    query: &[Point2],
    guess: Pose3,
    params: Option<&RelocParams>,
    floor_at_guess: bool,
) -> Result<RelocResult, String> {
    let def = RelocParams::default();
    let p = params.unwrap_or(&def);
    if query.len() < p.min_observed_points || map_points.len() < p.min_observed_points {
        return Ok(RelocResult::rejected(format!(
            "points: query {}, map {}",
            query.len(),
            map_points.len()
        )));
    }
    let lgp = LikelihoodGridParams {
        res: p.match_res,
        sigma: p.match_sigma,
        margin: 3.0 * p.match_sigma,
        ..Default::default()
    };
    let lg = if map_observed.is_empty() {
        LikelihoodGrid::new(map_points, lgp)
    } else {
        LikelihoodGrid::new_with_observed(map_points, map_observed, lgp)
    }
    .map_err(|e| e.0)?;
    let c = mean_rows(query);
    let q: Vec<Point2> = query.iter().map(|v| [v[0] - c[0], v[1] - c[1]]).collect(); // in the centre frame
    let g = compose(guess, [c[0], c[1], 0.0]);
    let mp = |dx: f64, dth: f64, frac: f64| MatchParams {
        dx,
        dy: dx,
        dtheta: dth,
        theta_step: None,
        score_gain: 30.0,
        min_observed_frac: frac,
    };
    let gp = Pose2::new(g[0], g[1], g[2]);
    let mut frac = p.min_observed_frac;
    if floor_at_guess && !map_observed.is_empty() {
        let at = scan_matcher::match_points(&lg, &q, gp, &mp(0.0, 0.0, 0.0)).map_err(|e| e.0)?;
        let f = at.observed as f64 / at.n.max(1) as f64;
        if f > frac {
            frac = f;
        }
    }
    let r = scan_matcher::match_points(&lg, &q, gp, &mp(p.local_xy_m, p.local_th_deg.to_radians(), frac))
        .map_err(|e| e.0)?;
    let why = check(&r, p);
    let pose = compose([r.pose.x, r.pose.y, r.pose.theta], [-c[0], -c[1], 0.0]); // back to the anchor
    Ok(RelocResult {
        accepted: why.is_none(),
        reason: why.unwrap_or_else(|| "ok".into()),
        pose: Some(pose),
        score: r.score,
        n: r.n,
        n_obs: r.observed,
        sigma_xy: r.xy_eigenvalues[1].sqrt(),
        sigma_th: r.covariance[2][2].sqrt(),
    })
}
