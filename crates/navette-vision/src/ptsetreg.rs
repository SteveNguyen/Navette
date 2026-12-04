//! OpenCV's classic point-set registrators (modules/geometry/src/ptsetreg.cpp, 5.1.0): RANSAC and LMeDS over a
//! model callback, with cv::RNG((uint64)-1) drawing the samples. findFundamentalMat(FM_RANSAC / FM_LMEDS) and
//! findHomography(RANSAC) run these (the USAC_* flags go elsewhere).

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cvcore::{cv_round, Rng, M3};

/// PointSetRegistrator::Callback for 2D-2D models given as 3 x 3 matrices.
pub(crate) trait Callback {
    /// The models of a (minimal) sample; empty when none.
    fn run_kernel(&self, m1: &[[f32; 2]], m2: &[[f32; 2]]) -> Vec<M3>;
    /// Squared errors (float), one per point.
    fn compute_error(&self, m1: &[[f32; 2]], m2: &[[f32; 2]], model: &M3) -> Vec<f32>;
    fn check_subset(&self, ms1: &[[f32; 2]], ms2: &[[f32; 2]]) -> bool;
}

/// cv::RANSACUpdateNumIters
pub(crate) fn ransac_update_num_iters(p: f64, ep: f64, model_points: i32, max_iters: i32) -> i32 {
    let p = p.clamp(0.0, 1.0);
    let ep = ep.clamp(0.0, 1.0);
    let num = (1.0 - p).max(f64::MIN_POSITIVE);
    let denom = 1.0 - (1.0 - ep).powf(model_points as f64);
    if denom < f64::MIN_POSITIVE {
        return 0;
    }
    let num = num.ln();
    let denom = denom.ln();
    if denom >= 0.0 || -num >= max_iters as f64 * (-denom) {
        max_iters
    } else {
        cv_round(num / denom)
    }
}

/// haveCollinearPoints (geometry/src/precomp.hpp): only the last point of the sample is checked against the
/// lines through pairs of the others (and for closeness).
pub(crate) fn have_collinear_points(ptr: &[[f32; 2]]) -> bool {
    let count = ptr.len();
    let i = count - 1;
    for j in 0..i {
        let dx1 = (ptr[j][0] - ptr[i][0]) as f64;
        let dy1 = (ptr[j][1] - ptr[i][1]) as f64;
        for k in 0..j {
            let dx2 = (ptr[k][0] - ptr[i][0]) as f64;
            let dy2 = (ptr[k][1] - ptr[i][1]) as f64;
            if dx2.mul_add(dy1, -(dy2 * dx1)).abs()
                <= f32::EPSILON as f64 * (dx1.abs() + dy1.abs() + dx2.abs() + dy2.abs())
            {
                return true;
            }
        }
    }
    false
}

fn find_inliers(
    cb: &dyn Callback,
    m1: &[[f32; 2]],
    m2: &[[f32; 2]],
    model: &M3,
    thresh: f64,
) -> (usize, Vec<bool>) {
    let err = cb.compute_error(m1, m2, model);
    let t = (thresh * thresh) as f32;
    let mask: Vec<bool> = err.iter().map(|&e| e <= t).collect();
    (mask.iter().filter(|&&b| b).count(), mask)
}

/// A sample's points in both images.
type Sample = (Vec<[f32; 2]>, Vec<[f32; 2]>);

/// RANSACPointSetRegistrator::getSubset
fn get_subset(
    cb: &dyn Callback,
    m1: &[[f32; 2]],
    m2: &[[f32; 2]],
    model_points: usize,
    rng: &mut Rng,
    max_attempts: usize,
) -> Option<Sample> {
    let count = m1.len() as i32;
    let mut idx = vec![0i32; model_points];
    let mut ms1 = vec![[0.0f32; 2]; model_points];
    let mut ms2 = vec![[0.0f32; 2]; model_points];
    for _ in 0..max_attempts {
        for i in 0..model_points {
            let mut idx_i = rng.uniform_i32(0, count);
            while idx[..i].contains(&idx_i) {
                idx_i = rng.uniform_i32(0, count);
            }
            idx[i] = idx_i;
            ms1[i] = m1[idx_i as usize];
            ms2[i] = m2[idx_i as usize];
        }
        if cb.check_subset(&ms1, &ms2) {
            return Some((ms1, ms2));
        }
    }
    None
}

/// RANSACPointSetRegistrator::run: (best model, inlier mask), None when OpenCV returns false.
pub(crate) fn run_ransac(
    cb: &dyn Callback,
    m1: &[[f32; 2]],
    m2: &[[f32; 2]],
    model_points: usize,
    threshold: f64,
    confidence: f64,
    max_iters: i32,
) -> Option<(M3, Vec<bool>)> {
    let count = m1.len();
    let mut niters = max_iters.max(1);
    let mut max_good_count = 0usize;
    let mut rng = Rng::new(u64::MAX);
    if count < model_points {
        return None;
    }
    if count == model_points {
        let models = cb.run_kernel(m1, m2);
        return models.first().map(|f| (*f, vec![true; count]));
    }
    let mut best: Option<(M3, Vec<bool>)> = None;
    let mut iter = 0;
    while iter < niters {
        let Some((ms1, ms2)) = get_subset(cb, m1, m2, model_points, &mut rng, 10000) else {
            if iter == 0 {
                return None;
            }
            break;
        };
        let models = cb.run_kernel(&ms1, &ms2);
        for model in &models {
            let (good, mask) = find_inliers(cb, m1, m2, model, threshold);
            if good > max_good_count.max(model_points - 1) {
                best = Some((*model, mask));
                max_good_count = good;
                niters = ransac_update_num_iters(
                    confidence,
                    (count - good) as f64 / count as f64,
                    model_points as i32,
                    niters,
                );
            }
        }
        iter += 1;
    }
    if max_good_count > 0 {
        best
    } else {
        None
    }
}

/// LMeDSPointSetRegistrator::run: (best model, inlier mask), None when OpenCV returns false.
pub(crate) fn run_lmeds(
    cb: &dyn Callback,
    m1: &[[f32; 2]],
    m2: &[[f32; 2]],
    model_points: usize,
    confidence: f64,
    max_iters: i32,
) -> Option<(M3, Vec<bool>)> {
    let outlier_ratio = 0.45;
    let count = m1.len();
    let mut min_median = f64::MAX;
    let mut rng = Rng::new(u64::MAX);
    if count < model_points {
        return None;
    }
    if count == model_points {
        let models = cb.run_kernel(m1, m2);
        return models.first().map(|f| (*f, vec![true; count]));
    }
    let niters = ransac_update_num_iters(confidence, outlier_ratio, model_points as i32, max_iters).max(3);
    let mut best_model: Option<M3> = None;
    for iter in 0..niters {
        let Some((ms1, ms2)) = get_subset(cb, m1, m2, model_points, &mut rng, 1000) else {
            if iter == 0 {
                return None;
            }
            break;
        };
        let models = cb.run_kernel(&ms1, &ms2);
        for model in &models {
            let mut err = cb.compute_error(m1, m2, model);
            // nth_element on the float bits as ints (errors are >= 0, so the same order); the median value does
            // not depend on how the rest is arranged
            let k = count / 2;
            err.select_nth_unstable_by(k, |a, b| (a.to_bits() as i32).cmp(&(b.to_bits() as i32)));
            let median = err[k] as f64;
            if median < min_median {
                min_median = median;
                best_model = Some(*model);
            }
        }
    }
    let model = best_model?;
    let mut sigma = 2.5 * 1.4826 * (1.0 + 5.0 / (count - model_points) as f64) * min_median.sqrt();
    sigma = sigma.max(0.001);
    let (n, mask) = find_inliers(cb, m1, m2, &model, sigma);
    if n >= model_points {
        Some((model, mask))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_num_iters() {
        // 7 points, 50 % outliers, 0.99: log(0.01) / log(1 - 0.5^7) = 587.36
        assert_eq!(ransac_update_num_iters(0.99, 0.5, 7, 1000), 587);
        assert_eq!(ransac_update_num_iters(0.99, 0.0, 7, 1000), 0);
        assert_eq!(ransac_update_num_iters(0.99, 1.0, 7, 1000), 1000);
    }

    #[test]
    fn collinear() {
        assert!(have_collinear_points(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]));
        assert!(!have_collinear_points(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]));
    }
}
