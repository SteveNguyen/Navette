//! cv2.BFMatcher(NORM_HAMMING): match and knnMatch(k=2), with OpenCV's tie order (batchDistance's insertion:
//! a train descriptor replaces a kept one only when strictly nearer, so ties keep the lowest train index first).

use crate::orb::Desc;

/// cv2.DMatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DMatch {
    pub query: usize,
    pub train: usize,
    pub distance: f32,
}

pub fn hamming(a: &Desc, b: &Desc) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Per query, its k nearest train descriptors (OpenCV's BatchDistInvoker with K = min(k, train size)).
fn knn(q: &[Desc], t: &[Desc], k: usize) -> Vec<Vec<DMatch>> {
    if q.is_empty() || t.is_empty() {
        return Vec::new();
    }
    let k = k.min(t.len());
    q.iter()
        .enumerate()
        .map(|(qi, qd)| {
            // (distance, train index), sorted, K long; i32::MAX / -1 for "none yet"
            let mut best: Vec<(i32, i64)> = vec![(i32::MAX, -1); k];
            for (ti, td) in t.iter().enumerate() {
                let d = hamming(qd, td) as i32;
                if d < best[k - 1].0 {
                    let mut j = k - 1;
                    while j > 0 && best[j - 1].0 > d {
                        best[j] = best[j - 1];
                        j -= 1;
                    }
                    best[j] = (d, ti as i64);
                }
            }
            best.iter()
                .take_while(|(_, ti)| *ti >= 0)
                .map(|&(d, ti)| DMatch {
                    query: qi,
                    train: ti as usize,
                    distance: d as f32,
                })
                .collect()
        })
        .collect()
}

/// BFMatcher(NORM_HAMMING).match(q, t): each query's nearest train descriptor (ties: the lowest index); empty
/// when either set is.
pub fn bf_match(q: &[Desc], t: &[Desc]) -> Vec<DMatch> {
    knn(q, t, 1)
        .into_iter()
        .filter_map(|m| m.first().copied())
        .collect()
}

/// BFMatcher(NORM_HAMMING).knnMatch(q, t, k=2): per query, its two nearest (fewer when t is smaller); no list at
/// all when either set is empty (as cv2).
pub fn knn_match2(q: &[Desc], t: &[Desc]) -> Vec<Vec<DMatch>> {
    knn(q, t, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(b: u8) -> Desc {
        let mut x = [0u8; 32];
        x[0] = b;
        x
    }

    #[test]
    fn ties_keep_the_lowest_index() {
        let t = [d(0b11), d(0b01), d(0b10), d(0b01)];
        let m = knn_match2(&[d(0)], &t);
        assert_eq!(
            m[0].iter().map(|m| (m.train, m.distance)).collect::<Vec<_>>(),
            vec![(1, 1.0), (2, 1.0)]
        );
        assert_eq!(bf_match(&[d(0b11)], &t)[0].train, 0);
    }

    #[test]
    fn small_or_empty_train() {
        assert_eq!(knn_match2(&[d(0)], &[d(1)])[0].len(), 1);
        assert!(knn_match2(&[d(0)], &[]).is_empty());
        assert!(bf_match(&[], &[d(1)]).is_empty());
    }
}
