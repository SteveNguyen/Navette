//! cv::kmeans with k-means++ centres (the place vocabulary training, offline), as OpenCV 5.1.0
//! (modules/core/src/kmeans.cpp): cv::setRNGSeed(seed) seeds the thread's cv::RNG, which draws the k-means++
//! centres (3 trials per centre, the one with the smallest total distance kept) for each attempt in turn; then
//! Lloyd iterations (labels: the nearest centre, the first on a tie; centres: float means; an empty cluster
//! takes the farthest point of the biggest one) until the maximum count or a centre shift <= eps; the attempt
//! with the smallest compactness wins.
//!
//! The float arithmetic follows OpenCV's: the squared distances are hal::normL2Sqr_ as compiled for ARM NEON
//! (four 4-lane fused multiply-add accumulators over 16 floats, a 4-lane loop, a pairwise lane sum, a scalar
//! tail), the sums of distances as OpenCV unrolls them.

// Index loops and negated float comparisons on purpose: the code follows OpenCV's statement for statement (the
// same operations in the same order, NaN handled as OpenCV's comparisons handle it).
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::cvcore::Rng;

/// hal::normL2Sqr_(a, b, n) for float, in the NEON build's order of operations.
fn norm_l2_sqr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut j = 0;
    let mut d = 0.0f32;
    let mut acc = [[0.0f32; 4]; 4];
    while j + 16 <= n {
        for (q, accq) in acc.iter_mut().enumerate() {
            for (l, al) in accq.iter_mut().enumerate() {
                let t = a[j + 4 * q + l] - b[j + 4 * q + l];
                *al = t.mul_add(t, *al);
            }
        }
        j += 16;
    }
    let mut v0: [f32; 4] = std::array::from_fn(|l| (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]));
    while j + 4 <= n {
        for (l, vl) in v0.iter_mut().enumerate() {
            let t = a[j + l] - b[j + l];
            *vl = t.mul_add(t, *vl);
        }
        j += 4;
    }
    // vaddvq_f32: pairwise
    d += (v0[0] + v0[1]) + (v0[2] + v0[3]);
    while j < n {
        let t = a[j] - b[j];
        d = t.mul_add(t, d);
        j += 1;
    }
    d
}

/// The sum of a float array into a double, unrolled by 8 as generateCentersPP does.
fn sum_f32_unrolled8(v: &[f32]) -> f64 {
    let mut s = 0.0f64;
    let mut i = 0;
    while i + 7 < v.len() {
        s += (v[i] + v[i + 1] + v[i + 2] + v[i + 3] + v[i + 4] + v[i + 5] + v[i + 6] + v[i + 7]) as f64;
        i += 8;
    }
    while i < v.len() {
        s += v[i] as f64;
        i += 1;
    }
    s
}

/// cv::sum of a double array (sum_ with k == 1, unrolled by 4).
fn sum_f64(v: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut i = 0;
    while i + 4 <= v.len() {
        s += v[i] + v[i + 1] + v[i + 2] + v[i + 3];
        i += 4;
    }
    while i < v.len() {
        s += v[i];
        i += 1;
    }
    s
}

/// generateCentersPP: the indices of the k-means++ centres, None where OpenCV fails.
fn centers_pp(data: &[Vec<f32>], k: usize, rng: &mut Rng, trials: usize) -> Option<Vec<usize>> {
    let n = data.len();
    let mut centers = vec![0usize; k];
    // dist, tdist, tdist2: three buffers swapped by index as OpenCV swaps the pointers
    let mut bufs = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    let (mut dist, mut tdist, mut tdist2) = (0usize, 1usize, 2usize);
    let mut sum0 = 0.0f64;
    centers[0] = (rng.next_u32() % n as u32) as usize;
    for i in 0..n {
        let d = norm_l2_sqr(&data[i], &data[centers[0]]);
        bufs[dist][i] = d;
        sum0 += d as f64;
    }
    if !(sum0 < f64::MAX) {
        return None;
    }
    for kk in 1..k {
        let mut best_sum = f64::MAX;
        let mut best_center: Option<usize> = None;
        for _ in 0..trials {
            let mut p = rng.next_f64() * sum0;
            let mut ci = 0;
            while ci < n - 1 {
                p -= bufs[dist][ci] as f64;
                if p <= 0.0 {
                    break;
                }
                ci += 1;
            }
            for i in 0..n {
                let d = norm_l2_sqr(&data[i], &data[ci]).min(bufs[dist][i]);
                bufs[tdist2][i] = d;
            }
            let s = sum_f32_unrolled8(&bufs[tdist2]);
            if s < best_sum {
                best_sum = s;
                best_center = Some(ci);
                std::mem::swap(&mut tdist, &mut tdist2);
            }
        }
        centers[kk] = best_center?;
        sum0 = best_sum;
        std::mem::swap(&mut dist, &mut tdist);
    }
    Some(centers)
}

/// cv2.setRNGSeed(seed); cv2.kmeans(x, k, None, (MAX_ITER + EPS, iters, eps), attempts, KMEANS_PP_CENTERS):
/// the centres (k rows of x's width).
pub fn kmeans_pp(
    x: &[Vec<f32>],
    k: usize,
    iters: usize,
    eps: f64,
    attempts: usize,
    seed: u64,
) -> Vec<Vec<f32>> {
    let n = x.len();
    assert!(
        k > 0 && n >= k,
        "kmeans_pp: there can't be more clusters than elements"
    );
    let dims = x[0].len();
    // cv::setRNGSeed takes an int: the seed's low 32 bits, sign-extended
    let mut rng = Rng::new(seed as i32 as i64 as u64);
    let mut attempts = attempts.max(1);
    let epsilon = eps.max(0.0) * eps.max(0.0);
    let mut max_count = iters.clamp(2, 100);
    if k == 1 {
        attempts = 1;
        max_count = 2;
    }
    let mut labels = vec![0usize; n];
    let mut dists = vec![0.0f64; n];
    let mut centers = vec![vec![0.0f32; dims]; k];
    let mut old_centers = vec![vec![0.0f32; dims]; k];
    let mut counters = vec![0usize; k];
    let mut best_compactness = f64::MAX;
    let mut best_centers = vec![vec![0.0f32; dims]; k];
    for _ in 0..attempts {
        let mut compactness = f64::MAX;
        let mut iter = 0;
        loop {
            let mut max_center_shift = if iter == 0 { f64::MAX } else { 0.0 };
            std::mem::swap(&mut centers, &mut old_centers);
            if iter == 0 {
                match centers_pp(x, k, &mut rng, 3) {
                    Some(idx) => {
                        for (c, &i) in centers.iter_mut().zip(&idx) {
                            c.copy_from_slice(&x[i]);
                        }
                    }
                    None => break,
                }
            } else {
                for c in centers.iter_mut() {
                    c.iter_mut().for_each(|v| *v = 0.0);
                }
                counters.iter_mut().for_each(|c| *c = 0);
                for i in 0..n {
                    let c = &mut centers[labels[i]];
                    for j in 0..dims {
                        c[j] += x[i][j];
                    }
                    counters[labels[i]] += 1;
                }
                for kk in 0..k {
                    if counters[kk] != 0 {
                        continue;
                    }
                    // an empty cluster: the farthest point of the biggest cluster moves to it
                    let mut max_k = 0;
                    for k1 in 1..k {
                        if counters[max_k] < counters[k1] {
                            max_k = k1;
                        }
                    }
                    let scale = 1.0f32 / counters[max_k] as f32;
                    let base: Vec<f32> = centers[max_k].iter().map(|v| v * scale).collect();
                    let mut max_dist = 0.0f64;
                    let mut farthest: Option<usize> = None;
                    for i in 0..n {
                        if labels[i] != max_k {
                            continue;
                        }
                        if farthest.is_none() {
                            farthest = Some(i);
                        }
                        let d = norm_l2_sqr(&x[i], &base) as f64;
                        if max_dist <= d {
                            max_dist = d;
                            farthest = Some(i);
                        }
                    }
                    let fi = farthest.expect("kmeans: the biggest cluster is empty");
                    counters[max_k] -= 1;
                    counters[kk] += 1;
                    labels[fi] = kk;
                    for j in 0..dims {
                        centers[max_k][j] -= x[fi][j];
                        centers[kk][j] += x[fi][j];
                    }
                }
                for kk in 0..k {
                    let scale = 1.0f32 / counters[kk] as f32;
                    for v in centers[kk].iter_mut() {
                        *v *= scale;
                    }
                    if iter > 0 {
                        let mut d = 0.0f64;
                        for j in 0..dims {
                            let t = (centers[kk][j] - old_centers[kk][j]) as f64;
                            d += t * t;
                        }
                        max_center_shift = max_center_shift.max(d);
                    }
                }
            }
            iter += 1;
            let is_last = iter == max_count.max(2) || max_center_shift <= epsilon;
            if is_last {
                // distances only: labels are not reassigned (no empty cluster appears)
                for i in 0..n {
                    dists[i] = norm_l2_sqr(&x[i], &centers[labels[i]]) as f64;
                }
                compactness = sum_f64(&dists);
                break;
            }
            for i in 0..n {
                let mut k_best = 0;
                let mut min_dist = f64::MAX;
                for (kk, c) in centers.iter().enumerate() {
                    let d = norm_l2_sqr(&x[i], c) as f64;
                    if !(d <= f32::MAX as f64) {
                        min_dist = f64::MAX;
                        break;
                    }
                    if min_dist > d {
                        min_dist = d;
                        k_best = kk;
                    }
                }
                dists[i] = min_dist;
                labels[i] = k_best;
            }
            if !(sum_f64(&dists) < f64::MAX) {
                break;
            }
        }
        if !(compactness < f64::MAX) {
            for c in centers.iter_mut() {
                c.iter_mut().for_each(|v| *v = 0.0);
            }
            labels.iter_mut().for_each(|l| *l = 0);
            compactness = -1.0;
        }
        if compactness < best_compactness {
            best_compactness = compactness;
            best_centers.clone_from(&centers);
        }
        if compactness < 0.0 {
            break;
        }
    }
    best_centers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_matches_a_plain_sum() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..37).map(|i| (i % 5) as f32).collect();
        let plain: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        assert!((norm_l2_sqr(&a, &b) - plain).abs() < 1e-3);
    }

    #[test]
    fn separates_blobs() {
        let mut rng = Rng::new(11);
        let mut x = vec![];
        for c in 0..3 {
            for _ in 0..50 {
                x.push(vec![
                    c as f32 * 10.0 + rng.next_f32(),
                    -(c as f32) * 5.0 + rng.next_f32(),
                ]);
            }
        }
        let mut c = kmeans_pp(&x, 3, 10, 1e-3, 2, 0);
        c.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        for (i, ci) in c.iter().enumerate() {
            assert!((ci[0] - (i as f32 * 10.0 + 0.5)).abs() < 0.2, "{ci:?}");
        }
    }
}
