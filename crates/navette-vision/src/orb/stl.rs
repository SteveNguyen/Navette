//! std::nth_element and std::partition as the two C++ standard libraries implement them, element for element:
//! KeyPointsFilter::retainBest reorders keypoints with them, and ORB's output order is that order. LLVM libc++
//! (the macOS wheels) and GNU libstdc++ (the Linux wheels, the robot) give different orders for the same input.

/// Which C++ standard library's algorithms to follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stl {
    /// LLVM libc++ (Apple clang: the macOS opencv-python wheels).
    LibCxx,
    /// GNU libstdc++ (GCC: the manylinux opencv-python wheels, the robot).
    LibStdCxx,
}

impl Stl {
    /// The standard library the opencv-python wheel of this platform was built with.
    pub const fn native() -> Self {
        if cfg!(target_vendor = "apple") {
            Stl::LibCxx
        } else {
            Stl::LibStdCxx
        }
    }
}

/// std::nth_element(v.begin(), v.begin() + nth, v.end(), less).
pub fn nth_element<T: Clone, F: Fn(&T, &T) -> bool>(stl: Stl, v: &mut [T], nth: usize, less: &F) {
    match stl {
        Stl::LibCxx => libcxx::nth_element(v, nth, less),
        Stl::LibStdCxx => libstdcxx::nth_element(v, nth, less),
    }
}

/// std::partition(v.begin(), v.end(), pred) (bidirectional version, the same in both libraries): the index of
/// the first element of the second group.
pub fn partition<T, P: Fn(&T) -> bool>(v: &mut [T], pred: P) -> usize {
    let (mut first, mut last) = (0usize, v.len());
    loop {
        loop {
            if first == last {
                return first;
            }
            if !pred(&v[first]) {
                break;
            }
            first += 1;
        }
        loop {
            last -= 1;
            if first == last {
                return first;
            }
            if pred(&v[last]) {
                break;
            }
        }
        v.swap(first, last);
        first += 1;
    }
}

mod libcxx {
    /// libc++'s __sort3: sorts x, y, z, returns the number of swaps.
    fn sort3<T, F: Fn(&T, &T) -> bool>(v: &mut [T], x: usize, y: usize, z: usize, c: &F) -> u32 {
        if !c(&v[y], &v[x]) {
            if !c(&v[z], &v[y]) {
                return 0;
            }
            v.swap(y, z);
            if c(&v[y], &v[x]) {
                v.swap(x, y);
                return 2;
            }
            return 1;
        }
        if c(&v[z], &v[y]) {
            v.swap(x, z);
            return 1;
        }
        v.swap(x, y);
        if c(&v[z], &v[y]) {
            v.swap(y, z);
            return 2;
        }
        1
    }

    fn selection_sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], mut first: usize, last: usize, c: &F) {
        let lm1 = last - 1;
        while first != lm1 {
            let mut m = first;
            for i in first + 1..last {
                if c(&v[i], &v[m]) {
                    m = i;
                }
            }
            if m != first {
                v.swap(first, m);
            }
            first += 1;
        }
    }

    pub(super) fn nth_element<T, F: Fn(&T, &T) -> bool>(v: &mut [T], nth: usize, c: &F) {
        const LIMIT: usize = 7;
        let (mut first, mut last) = (0usize, v.len());
        loop {
            if nth == last {
                return;
            }
            let len = last - first;
            match len {
                0 | 1 => return,
                2 => {
                    if c(&v[last - 1], &v[first]) {
                        v.swap(first, last - 1);
                    }
                    return;
                }
                3 => {
                    sort3(v, first, first + 1, last - 1, c);
                    return;
                }
                _ => {}
            }
            if len <= LIMIT {
                selection_sort(v, first, last, c);
                return;
            }
            let mut m = first + len / 2;
            let lm1 = last - 1;
            let mut n_swaps = sort3(v, first, m, lm1, c);
            let mut i = first;
            let mut j = lm1;
            let mut restart = false;
            if !c(&v[i], &v[m]) {
                // *first == *m: find a guard for the downward search
                let mut found = false;
                loop {
                    j -= 1;
                    if i == j {
                        break;
                    }
                    if c(&v[j], &v[m]) {
                        found = true;
                        break;
                    }
                }
                if found {
                    v.swap(i, j);
                    n_swaps += 1;
                } else {
                    // *first == *m, *m <= all others: partition into == *first and > *first
                    i += 1;
                    j = last;
                    j -= 1;
                    if !c(&v[first], &v[j]) {
                        loop {
                            if i == j {
                                return;
                            } else if c(&v[first], &v[i]) {
                                v.swap(i, j);
                                i += 1;
                                break;
                            }
                            i += 1;
                        }
                    }
                    if i == j {
                        return;
                    }
                    loop {
                        while !c(&v[first], &v[i]) {
                            i += 1;
                        }
                        loop {
                            j -= 1;
                            if !c(&v[first], &v[j]) {
                                break;
                            }
                        }
                        if i >= j {
                            break;
                        }
                        v.swap(i, j);
                        i += 1;
                    }
                    if nth < i {
                        return;
                    }
                    first = i;
                    restart = true;
                }
            }
            if restart {
                continue;
            }
            i += 1;
            if i < j {
                loop {
                    while c(&v[i], &v[m]) {
                        i += 1;
                    }
                    loop {
                        j -= 1;
                        if c(&v[j], &v[m]) {
                            break;
                        }
                    }
                    if i >= j {
                        break;
                    }
                    v.swap(i, j);
                    n_swaps += 1;
                    if m == i {
                        m = j;
                    }
                    i += 1;
                }
            }
            if i != m && c(&v[m], &v[i]) {
                v.swap(i, m);
                n_swaps += 1;
            }
            if nth == i {
                return;
            }
            if n_swaps == 0 {
                // already partitioned: the part holding nth may be sorted already
                if nth < i {
                    let (mut jj, mut mm) = (first, first);
                    loop {
                        jj += 1;
                        if jj == i {
                            return;
                        }
                        if c(&v[jj], &v[mm]) {
                            break;
                        }
                        mm = jj;
                    }
                } else {
                    let (mut jj, mut mm) = (i, i);
                    loop {
                        jj += 1;
                        if jj == last {
                            return;
                        }
                        if c(&v[jj], &v[mm]) {
                            break;
                        }
                        mm = jj;
                    }
                }
            }
            if nth < i {
                last = i;
            } else {
                i += 1;
                first = i;
            }
        }
    }
}

mod libstdcxx {
    fn move_median_to_first<T, F: Fn(&T, &T) -> bool>(
        v: &mut [T],
        result: usize,
        a: usize,
        b: usize,
        cc: usize,
        c: &F,
    ) {
        if c(&v[a], &v[b]) {
            if c(&v[b], &v[cc]) {
                v.swap(result, b);
            } else if c(&v[a], &v[cc]) {
                v.swap(result, cc);
            } else {
                v.swap(result, a);
            }
        } else if c(&v[a], &v[cc]) {
            v.swap(result, a);
        } else if c(&v[b], &v[cc]) {
            v.swap(result, cc);
        } else {
            v.swap(result, b);
        }
    }

    fn unguarded_partition<T, F: Fn(&T, &T) -> bool>(
        v: &mut [T],
        mut first: usize,
        mut last: usize,
        pivot: usize,
        c: &F,
    ) -> usize {
        loop {
            while c(&v[first], &v[pivot]) {
                first += 1;
            }
            last -= 1;
            while c(&v[pivot], &v[last]) {
                last -= 1;
            }
            if first >= last {
                return first;
            }
            v.swap(first, last);
            first += 1;
        }
    }

    /// __insertion_sort with moves expressed as rotations (the same final arrangement).
    fn insertion_sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, c: &F) {
        if first == last {
            return;
        }
        for i in first + 1..last {
            if c(&v[i], &v[first]) {
                v[first..=i].rotate_right(1);
            } else {
                // __unguarded_linear_insert
                let mut k = i;
                while c(&v[k], &v[k - 1]) {
                    v.swap(k, k - 1);
                    k -= 1;
                }
            }
        }
    }

    /// __adjust_heap + __push_heap on v[first..first+len], hole at `hole`, value `value` (moved out).
    fn adjust_heap<T: Clone, F: Fn(&T, &T) -> bool>(
        v: &mut [T],
        first: usize,
        mut hole: usize,
        len: usize,
        value: T,
        c: &F,
    ) {
        let top = hole;
        let mut second = hole;
        while len >= 2 && second < (len - 1) / 2 {
            second = 2 * (second + 1);
            if c(&v[first + second], &v[first + second - 1]) {
                second -= 1;
            }
            v[first + hole] = v[first + second].clone();
            hole = second;
        }
        if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
            second = 2 * (second + 1);
            v[first + hole] = v[first + second - 1].clone();
            hole = second - 1;
        }
        // __push_heap
        let mut parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
        while hole > top && c(&v[first + parent], &value) {
            v[first + hole] = v[first + parent].clone();
            hole = parent;
            parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
        }
        v[first + hole] = value;
    }

    fn heap_select<T: Clone, F: Fn(&T, &T) -> bool>(
        v: &mut [T],
        first: usize,
        middle: usize,
        last: usize,
        c: &F,
    ) {
        let len = middle - first;
        if len >= 2 {
            let mut parent = (len - 2) / 2;
            loop {
                let value = v[first + parent].clone();
                adjust_heap(v, first, parent, len, value, c);
                if parent == 0 {
                    break;
                }
                parent -= 1;
            }
        }
        for i in middle..last {
            if c(&v[i], &v[first]) {
                // __pop_heap(first, middle, i)
                let value = v[i].clone();
                v[i] = v[first].clone();
                adjust_heap(v, first, 0, len, value, c);
            }
        }
    }

    pub(super) fn nth_element<T: Clone, F: Fn(&T, &T) -> bool>(v: &mut [T], nth: usize, c: &F) {
        let (mut first, mut last) = (0usize, v.len());
        if first == last || nth == last {
            return;
        }
        let mut depth_limit = 2 * (usize::BITS - 1 - (last - first).leading_zeros()) as usize;
        while last - first > 3 {
            if depth_limit == 0 {
                heap_select(v, first, nth + 1, last, c);
                v.swap(first, nth);
                return;
            }
            depth_limit -= 1;
            let mid = first + (last - first) / 2;
            move_median_to_first(v, first, first + 1, mid, last - 1, c);
            let cut = unguarded_partition(v, first + 1, last, first, c);
            if cut <= nth {
                first = cut;
            } else {
                last = cut;
            }
        }
        insertion_sort(v, first, last, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(stl: Stl, mut v: Vec<i32>, n: usize) {
        let mut sorted = v.clone();
        sorted.sort();
        nth_element(stl, &mut v, n, &|a: &i32, b: &i32| a < b);
        assert_eq!(v[n], sorted[n]);
        assert!(v[..n].iter().all(|&x| x <= v[n]));
        assert!(v[n + 1..].iter().all(|&x| x >= v[n]));
    }

    #[test]
    fn nth_element_selects() {
        let mut s = 12345u64;
        for len in 1..200usize {
            for _ in 0..5 {
                let v: Vec<i32> = (0..len)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((s >> 33) % 17) as i32
                    })
                    .collect();
                let n = (s as usize >> 7) % len;
                check(Stl::LibCxx, v.clone(), n);
                check(Stl::LibStdCxx, v, n);
            }
        }
    }

    #[test]
    fn partition_splits() {
        let mut v = vec![5, 1, 7, 2, 8, 3];
        let k = partition(&mut v, |&x| x >= 5);
        assert_eq!(k, 3);
        assert!(v[..3].iter().all(|&x| x >= 5) && v[3..].iter().all(|&x| x < 5));
    }
}
