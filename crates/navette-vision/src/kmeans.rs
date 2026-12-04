//! cv2.kmeans with k-means++ centres (the place vocabulary training, offline).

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
    let _ = (x, k, iters, eps, attempts, seed);
    todo!("navette-vision kmeans_pp")
}
