//! The few numpy / Python math functions the runtime uses, with their semantics (ties, NaN, clamping), so
//! that the port computes what the Python computes.

/// `np.linalg.norm` of a 3-vector: sqrt(x . x), summed left to right.
pub fn norm3(x: &[f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// `np.median` of finite values: the middle one, or the mean of the two middle ones ((a + b) / 2).
pub fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `np.interp(x, xp, fp)` for increasing xp (numpy's compiled_base.c, arr_interp): clamped at the ends, the
/// left sample's value at an exact sample time, else slope * (x - xp[j]) + fp[j] (and its NaN fallbacks).
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    assert!(n > 0 && fp.len() == n, "interp: empty or mismatched samples");
    let (lval, rval) = (fp[0], fp[n - 1]);
    if n == 1 {
        // numpy: x < xp[0] -> left, x > xp[0] -> right, else fp[0] (left == right here)
        return if x.is_nan() { x } else { fp[0] };
    }
    if x.is_nan() {
        return x;
    }
    // binary search: j such that xp[j] <= x < xp[j + 1]; -1 below, n above
    if x < xp[0] {
        return lval;
    }
    if x > xp[n - 1] {
        return rval;
    }
    let j = xp.partition_point(|&a| a <= x) - 1; // last index with xp[j] <= x
    if j == n - 1 {
        return fp[j];
    }
    if xp[j] == x {
        // avoid potential non-finite interpolation
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        // if we get nan in one direction, try the other
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if r.is_nan() && fp[j] == fp[j + 1] {
            r = fp[j];
        }
    }
    r
}

/// Python's `math.remainder(x, y)`: x - n y, n the integer nearest x / y, ties to even. Exact.
pub fn remainder(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() || x.is_infinite() || y == 0.0 {
        return f64::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let y = y.abs();
    let r = x % y; // exact, sign of x, |r| < y
    let half = y / 2.0;
    let odd = || ((x - r) / y).round() % 2.0 != 0.0;
    if r.abs() > half || (r.abs() == half && odd()) {
        r - y.copysign(r)
    } else {
        r
    }
}

/// Python's `a % b` for floats (the result has the sign of b).
pub fn py_mod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r == 0.0 {
        0.0f64.copysign(b)
    } else if (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}

/// (cos x, sin x) as Python's `math.cos` / `math.sin` (and numpy's) compute them: two separate libm calls.
/// Written plainly, LLVM merges a cos and a sin of the same angle into one sincos call (macOS:
/// `__sincos_stret`), which differs from the separate calls in the last bit for ~0.4% of angles (measured on
/// 8208 angles in [-3, 3]); the opaque copies of x keep the calls apart.
pub fn cos_sin(x: f64) -> (f64, f64) {
    (std::hint::black_box(x).cos(), std::hint::black_box(x).sin())
}

/// Python's `math.hypot(x, y)` (CPython 3.12+ `vector_norm`): not libm's hypot (`np.hypot`, Rust's
/// `f64::hypot`), which can differ in the last bit. Scaled by a power of two, the squares summed exactly
/// (double-length products and sums), then one Newton correction of the square root: correctly rounded in
/// practice.
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let v = [x.abs(), y.abs()];
    let max = if v[1] > v[0] { v[1] } else { v[0] };
    if max.is_infinite() {
        return max;
    }
    if v[0].is_nan() || v[1].is_nan() {
        return f64::NAN;
    }
    if max == 0.0 {
        return max;
    }
    vector_norm(v, max)
}

fn vector_norm(mut v: [f64; 2], max: f64) -> f64 {
    // frexp(max): max = m 2^e, m in [0.5, 1)
    let max_e = frexp_exp(max);
    if max_e < -1023 {
        // ldexp(1.0, -max_e) would overflow: subnormals to normals first
        for x in v.iter_mut() {
            *x /= f64::MIN_POSITIVE;
        }
        return f64::MIN_POSITIVE * vector_norm(v, max / f64::MIN_POSITIVE);
    }
    let scale = ldexp1(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    // dl_mul: (x y, fma(x, y, -x y)); dl_fast_sum(a, b): (a + b, b - ((a + b) - a))
    for x in v {
        let x = x * scale;
        let (hi, lo) = (x * x, x.mul_add(x, -(x * x)));
        let s = csum + hi;
        let slo = hi - (s - csum);
        csum = s;
        frac1 += lo;
        frac2 += slo;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let (hi, lo) = (-h * h, (-h).mul_add(h, -(-h * h)));
    let s = csum + hi;
    let slo = hi - (s - csum);
    csum = s;
    frac1 += lo;
    frac2 += slo;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

/// ldexp(1.0, k) for k in [-1074, 1023], exactly.
fn ldexp1(k: i32) -> f64 {
    if k >= -1022 {
        f64::from_bits(((k + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (k + 1074))
    }
}

/// The exponent e of frexp(x) = m 2^e, m in [0.5, 1), for x > 0 finite.
fn frexp_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        // subnormal: normalise
        let m = bits & ((1u64 << 52) - 1);
        -1022 - (m.leading_zeros() as i32 - 12)
    } else {
        e - 1022
    }
}

/// `np.clip(x, lo, hi)` of a scalar.
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// `R @ v` of a 3x3 (row-major) and a 3-vector, each row summed left to right.
pub fn matvec3(r: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// a . b of 3-vectors, left to right.
pub fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// --- numpy's reductions and sorts, as numpy computes them (the image relocalisation: slam::places, xfeat,
// georeloc)

/// numpy's pairwise summation (`add.reduce` along a contiguous axis: `pairwise_sum` in loops_utils.h): below 8
/// values one by one, up to 128 with 8 accumulators, above split in two halves (multiples of 8). Bit for bit
/// numpy's (checked on its float32 and float64 reductions).
pub fn pairwise_sum<T>(a: &[T]) -> T
where
    T: Copy + std::ops::Add<Output = T> + From<i8>,
{
    let n = a.len();
    if n < 8 {
        // numpy starts from -0.0 (keeps a sum of -0.0s negative); 0 here: the same for every other input
        let mut res = T::from(0);
        for &x in a {
            res = res + x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// numpy's `less` for floats in its sorts: NaN sorts last.
#[inline]
pub fn npy_less<T: PartialOrd + Copy>(a: T, b: T) -> bool {
    #[allow(clippy::eq_op)]
    let b_nan = b != b;
    #[allow(clippy::eq_op)]
    let a_num = a == a;
    a < b || (b_nan && a_num)
}

/// `np.argsort(v)` (kind "quicksort", the default) of floats on a machine without x86-simd-sort (arm64: the
/// robot, a Mac): numpy's introsort `aquicksort_` (npysort/quicksort.cpp) step by step, so that ties come out
/// in numpy's order (it is not a stable sort). On an x86 numpy with AVX2 / AVX-512 the order of ties differs.
pub fn argsort_quick<T: PartialOrd + Copy>(v: &[T]) -> Vec<usize> {
    // numpy 2.x: partitions above 16 elements (pr - pl > 15; checked against numpy 2.5 on ties)
    const SMALL_QUICKSORT: isize = 15;
    let num = v.len();
    let mut tosort: Vec<usize> = (0..num).collect();
    if num < 2 {
        return tosort;
    }
    let less = |a: usize, b: usize| npy_less(v[a], v[b]);
    let t = &mut tosort;
    let mut pl: isize = 0;
    let mut pr: isize = num as isize - 1;
    let mut stack: Vec<(isize, isize, i32)> = Vec::new();
    let mut cdepth: i32 = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2; // npy_get_msb(num) * 2
    loop {
        if cdepth < 0 {
            aheapsort(v, &mut t[pl as usize..=pr as usize]);
        } else {
            while pr - pl > SMALL_QUICKSORT {
                let pm = pl + ((pr - pl) >> 1);
                if less(t[pm as usize], t[pl as usize]) {
                    t.swap(pm as usize, pl as usize);
                }
                if less(t[pr as usize], t[pm as usize]) {
                    t.swap(pr as usize, pm as usize);
                }
                if less(t[pm as usize], t[pl as usize]) {
                    t.swap(pm as usize, pl as usize);
                }
                let vp = v[t[pm as usize]];
                let mut pi = pl;
                let mut pj = pr - 1;
                t.swap(pm as usize, pj as usize);
                loop {
                    loop {
                        pi += 1;
                        if !npy_less(v[t[pi as usize]], vp) {
                            break;
                        }
                    }
                    loop {
                        pj -= 1;
                        if !npy_less(vp, v[t[pj as usize]]) {
                            break;
                        }
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi as usize, pj as usize);
                }
                let pk = pr - 1;
                t.swap(pi as usize, pk as usize);
                // push the largest partition on the stack
                cdepth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            // insertion sort
            let mut pi = pl + 1;
            while pi <= pr {
                let vi = t[pi as usize];
                let vp = v[vi];
                let mut pj = pi;
                let mut pk = pi - 1;
                while pj > pl && npy_less(vp, v[t[pk as usize]]) {
                    t[pj as usize] = t[pk as usize];
                    pj -= 1;
                    pk -= 1;
                }
                t[pj as usize] = vi;
                pi += 1;
            }
        }
        // stack_pop
        match stack.pop() {
            None => break,
            Some((l, r, d)) => {
                pl = l;
                pr = r;
                cdepth = d;
            }
        }
    }
    tosort
}

/// numpy's `aheapsort_` (the introsort's fallback) of the indices `a` by v.
fn aheapsort<T: PartialOrd + Copy>(v: &[T], tosort: &mut [usize]) {
    let n = tosort.len();
    // 1-based heap indexing, as numpy (a = tosort - 1)
    let get = |t: &[usize], i: usize| t[i - 1];
    let mut nn = n;
    let mut l = n >> 1;
    while l > 0 {
        let tmp = get(tosort, l);
        let (mut i, mut j) = (l, l << 1);
        while j <= nn {
            if j < nn && npy_less(v[get(tosort, j)], v[get(tosort, j + 1)]) {
                j += 1;
            }
            if npy_less(v[tmp], v[get(tosort, j)]) {
                tosort[i - 1] = get(tosort, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        tosort[i - 1] = tmp;
        l -= 1;
    }
    while nn > 1 {
        let tmp = get(tosort, nn);
        tosort[nn - 1] = get(tosort, 1);
        nn -= 1;
        let (mut i, mut j) = (1, 2);
        while j <= nn {
            if j < nn && npy_less(v[get(tosort, j)], v[get(tosort, j + 1)]) {
                j += 1;
            }
            if npy_less(v[tmp], v[get(tosort, j)]) {
                tosort[i - 1] = get(tosort, j);
                i = j;
                j += j;
            } else {
                break;
            }
        }
        tosort[i - 1] = tmp;
    }
}

/// `np.argsort(v, kind="stable")`: any stable sort gives numpy's order (NaN last).
pub fn argsort_stable<T: PartialOrd + Copy>(v: &[T]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| {
        if npy_less(v[a], v[b]) {
            std::cmp::Ordering::Less
        } else if npy_less(v[b], v[a]) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    idx
}

/// `np.argmax` of floats: the first maximum (the first NaN if any).
pub fn argmax<T: PartialOrd + Copy>(v: &[T]) -> usize {
    let mut k = 0;
    for (i, &x) in v.iter().enumerate() {
        #[allow(clippy::eq_op)]
        if x != x {
            return i;
        }
        if x > v[k] {
            k = i;
        }
    }
    k
}

/// `np.arange(start, stop, step)` of floats: length ceil((stop - start) / step), values start + i * delta with
/// delta = (start + step) - start (numpy's DOUBLE_fill).
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    if len.is_nan() || len <= 0.0 {
        return Vec::new();
    }
    let len = len as usize;
    let mut out = Vec::with_capacity(len);
    out.push(start);
    if len > 1 {
        out.push(start + step);
    }
    let delta = (start + step) - start;
    for i in 2..len {
        out.push(start + i as f64 * delta);
    }
    out
}

// --- numpy's random generator: np.random.default_rng(seed) = Generator(PCG64(SeedSequence(seed)))

/// numpy's `SeedSequence(entropy)` without spawn key (numpy/random/bit_generator.pyx), pool size 4.
pub struct SeedSequence {
    pool: [u32; 4],
}

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

impl SeedSequence {
    /// The entropy of a non-negative integer seed: its 32-bit words, least significant first ([0] for 0).
    pub fn new(seed: u128) -> Self {
        let mut entropy = Vec::new();
        let mut n = seed;
        if n == 0 {
            entropy.push(0u32);
        }
        while n > 0 {
            entropy.push((n & 0xffff_ffff) as u32);
            n >>= 32;
        }
        let mut mixer = [0u32; 4];
        let mut hc = INIT_A;
        for (i, m) in mixer.iter_mut().enumerate() {
            *m = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hc);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    let h = hashmix(mixer[i_src], &mut hc);
                    mixer[i_dst] = mix(mixer[i_dst], h);
                }
            }
        }
        for &e in entropy.iter().skip(4) {
            for m in mixer.iter_mut() {
                let h = hashmix(e, &mut hc);
                *m = mix(*m, h);
            }
        }
        Self { pool: mixer }
    }

    /// `generate_state(n_words, np.uint64)`.
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let mut hc = INIT_B;
        let words: Vec<u32> = (0..2 * n_words)
            .map(|i| {
                let mut v = self.pool[i % 4] ^ hc;
                hc = hc.wrapping_mul(MULT_B);
                v = v.wrapping_mul(hc);
                v ^ (v >> XSHIFT)
            })
            .collect();
        (0..n_words)
            .map(|k| words[2 * k] as u64 | ((words[2 * k + 1] as u64) << 32))
            .collect()
    }
}

/// numpy's PCG64 bit generator (XSL-RR 128/64), with its 32-bit draws buffered as numpy's `pcg64_next32`.
#[derive(Clone, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

const PCG_MULT: u128 = (0x2360_ED05_1FC6_5DA4u128 << 64) | 0x4385_DF64_9FCC_F645u128;

impl Pcg64 {
    /// `PCG64(SeedSequence(seed))`.
    pub fn new(seed: u128) -> Self {
        let v = SeedSequence::new(seed).generate_state_u64(4);
        let initstate = ((v[0] as u128) << 64) | v[1] as u128;
        let initseq = ((v[2] as u128) << 64) | v[3] as u128;
        let mut r = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let x = ((s >> 64) as u64) ^ (s as u64);
        x.rotate_right((s >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// numpy's `random_bounded_uint64(state, 0, rng, 0, use_masked=False)`: a uniform integer in [0, rng]
    /// (Lemire's method; 32-bit draws when rng fits).
    pub fn bounded_u64(&mut self, rng: u64) -> u64 {
        if rng == 0 {
            0
        } else if rng <= 0xffff_ffff {
            if rng == 0xffff_ffff {
                return self.next_u32() as u64;
            }
            let rng = rng as u32;
            let rng_excl = rng + 1;
            let mut m = self.next_u32() as u64 * rng_excl as u64;
            let mut leftover = m as u32;
            if leftover < rng_excl {
                let threshold = (u32::MAX - rng) % rng_excl;
                while leftover < threshold {
                    m = self.next_u32() as u64 * rng_excl as u64;
                    leftover = m as u32;
                }
            }
            m >> 32
        } else if rng == u64::MAX {
            self.next_u64()
        } else {
            let rng_excl = rng + 1;
            let mut m = self.next_u64() as u128 * rng_excl as u128;
            let mut leftover = m as u64;
            if leftover < rng_excl {
                let threshold = (u64::MAX - rng) % rng_excl;
                while leftover < threshold {
                    m = self.next_u64() as u128 * rng_excl as u128;
                    leftover = m as u64;
                }
            }
            (m >> 64) as u64
        }
    }
}

/// `np.random.default_rng(seed)`: the calls the port needs, bit for bit numpy's.
#[derive(Clone, Debug)]
pub struct Generator {
    pub bitgen: Pcg64,
}

impl Generator {
    pub fn new(seed: u128) -> Self {
        Self {
            bitgen: Pcg64::new(seed),
        }
    }

    /// `rng.integers(low, high, size)` (int64, high exclusive): row-major order of the requested shape.
    pub fn integers(&mut self, low: i64, high: i64, size: usize) -> Vec<i64> {
        assert!(high > low, "integers: low >= high");
        let rng = (high - low - 1) as u64;
        (0..size)
            .map(|_| low.wrapping_add(self.bitgen.bounded_u64(rng) as i64))
            .collect()
    }

    /// `rng.choice(pop_size, size, replace=False)` (shuffle=True, no p): numpy's tail shuffle for a large
    /// population (> 10000 and size > pop_size / 50), else Floyd's algorithm with its hash set, then a shuffle.
    pub fn choice_without_replacement(&mut self, pop_size: usize, size: usize) -> Vec<usize> {
        assert!(
            size <= pop_size,
            "choice: Cannot take a larger sample than population"
        );
        let cutoff = 50;
        if pop_size > 10000 && size > pop_size / cutoff {
            let mut idx: Vec<i64> = (0..pop_size as i64).collect();
            self.shuffle_int(&mut idx, pop_size, (pop_size - size).max(1));
            return idx[pop_size - size..].iter().map(|&v| v as usize).collect();
        }
        let mut idx = vec![0i64; size];
        // smallest power of 2 larger than 1.2 * size
        let set_size = (1.2 * size as f64) as u64;
        let mask = gen_mask(set_size);
        let set_size = 1 + mask;
        let mut hash_set = vec![u64::MAX; set_size as usize];
        for j in (pop_size - size)..pop_size {
            let val = self.bitgen.bounded_u64(j as u64);
            let mut loc = val & mask;
            while hash_set[loc as usize] != u64::MAX && hash_set[loc as usize] != val {
                loc = (loc + 1) & mask;
            }
            if hash_set[loc as usize] == u64::MAX {
                hash_set[loc as usize] = val;
                idx[j + size - pop_size] = val as i64;
            } else {
                let mut loc = j as u64 & mask;
                while hash_set[loc as usize] != u64::MAX {
                    loc = (loc + 1) & mask;
                }
                hash_set[loc as usize] = j as u64;
                idx[j + size - pop_size] = j as i64;
            }
        }
        self.shuffle_int(&mut idx, size, 1);
        idx.iter().map(|&v| v as usize).collect()
    }

    /// `rng.random()`: 53 random bits of one 64-bit draw.
    pub fn random(&mut self) -> f64 {
        (self.bitgen.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `rng.uniform(low, high)`: low + (high - low) * random(), fused (numpy's `random_uniform` as clang
    /// compiles it on arm64: one fma).
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        (high - low).mul_add(self.random(), low)
    }

    /// `rng.standard_normal()`: numpy's 256-region ziggurat (`random_standard_normal`, distributions.c).
    pub fn standard_normal(&mut self) -> f64 {
        let z = ziggurat();
        loop {
            let mut r = self.bitgen.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * f64::from_bits(ZIG_WI[idx]);
            if sign == 1 {
                x = -x;
            }
            if rabs < z.ki[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIG_INV_R * (-self.random()).ln_1p();
                    let yy = -(-self.random()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 {
                            -(ZIG_R + xx)
                        } else {
                            ZIG_R + xx
                        };
                    }
                }
            } else if (z.fi[idx - 1] - z.fi[idx]).mul_add(self.random(), z.fi[idx]) < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// `rng.normal(loc, scale)`: loc + scale * standard_normal(), fused as `uniform`.
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        scale.mul_add(self.standard_normal(), loc)
    }

    /// numpy's `_shuffle_int(n, first, data)`: Fisher-Yates from n - 1 down to `first`.
    fn shuffle_int(&mut self, data: &mut [i64], n: usize, first: usize) {
        for i in (first..n).rev() {
            let j = self.bitgen.bounded_u64(i as u64) as usize;
            data.swap(i, j);
        }
    }
}

// numpy's ziggurat for the normal distribution (ziggurat_constants.h): r, 1 / r, and the region widths wi
// (bit patterns). numpy's header is not shipped with its wheels; these widths were recovered exactly from its
// draws (x = rabs * wi[idx] on the fast path, unique for every region over 600k draws), and ki, fi follow
// from them as numpy's generator computes them. Checked bit for bit against
// `np.random.default_rng(s).standard_normal` (tests/equivalence/test_image_reloc.py: tails included).
const ZIG_R: f64 = 3.654152885361009;
const ZIG_INV_R: f64 = 0.2736612373297583;
#[rustfmt::skip]
const ZIG_WI: [u64; 256] = [
    0x3ccf493b7815d979, 0x3c8b8d0be3fdf6c6, 0x3c9250af3c2c5bb4, 0x3c957cb938443b61,
    0x3c9801fce82fa70c, 0x3c9a230c2e4cd0bc, 0x3c9c004d2f3861f7, 0x3c9dac2f5a747274,
    0x3c9f32482d4cd5c3, 0x3ca04d32278ebbad, 0x3ca0f5053b025d43, 0x3ca192a697413677,
    0x3ca227a28f7a1af5, 0x3ca2b52e3863d880, 0x3ca33c3fc05791f5, 0x3ca3bd9ec1a2b12f,
    0x3ca439ef8dff9b55, 0x3ca4b1bb363dfea7, 0x3ca52575621ad374, 0x3ca59580a707ce96,
    0x3ca60231cfd97eea, 0x3ca66bd261a37c3d, 0x3ca6d2a292000570, 0x3ca736dad346f8a6,
    0x3ca798ad10b32a77, 0x3ca7f845ad46f543, 0x3ca855cc53430a77, 0x3ca8b1649e7b769a,
    0x3ca90b2ea94ecf98, 0x3ca96347822c1eea, 0x3ca9b9c98e38c546, 0x3caa0eccdca4a72c,
    0x3caa62676d77cd59, 0x3caab4ad6e101630, 0x3cab05b16d136c9c, 0x3cab558487427a29,
    0x3caba4368e529f3a, 0x3cabf1d62abf8232, 0x3cac3e70f9594ef3, 0x3cac8a13a5323b61,
    0x3cacd4c9fe72268b, 0x3cad1e9f0e80b748, 0x3cad679d29e41f10, 0x3cadafce0023b8c3,
    0x3cadf73aa9f17653, 0x3cae3debb5d2edfe, 0x3cae83e9337a6f00, 0x3caec93abdf982ce,
    0x3caf0de784f06226, 0x3caf51f654d8f688, 0x3caf956d9e87d7ae, 0x3cafd8537dfa2eac,
    0x3cb00d56e04234ec, 0x3cb02e40f5398f9a, 0x3cb04eea9e16a5fc, 0x3cb06f565b72a010,
    0x3cb08f869071f40b, 0x3cb0af7d84bc6113, 0x3cb0cf3d664bcc7f, 0x3cb0eec84b16086b,
    0x3cb10e20329515ee, 0x3cb12d4707310fbe, 0x3cb14c3e9f8e9141, 0x3cb16b08bfc4201e,
    0x3cb189a71a78da34, 0x3cb1a81b51ee6d88, 0x3cb1c666f8f82acb, 0x3cb1e48b93e0d42e,
    0x3cb2028a9940a09f, 0x3cb2206572c4c6e9, 0x3cb23e1d7de9c31f, 0x3cb25bb40ca96bfb,
    0x3cb2792a661dd37f, 0x3cb29681c719d71b, 0x3cb2b3bb62b82eda, 0x3cb2d0d862e1b853,
    0x3cb2edd9e8cba98e, 0x3cb30ac10d6e48d7, 0x3cb3278ee1f4b930, 0x3cb3444470265ea1,
    0x3cb360e2baca52d5, 0x3cb37d6abe05586a, 0x3cb399dd6fb2b264, 0x3cb3b63bbfb83d03,
    0x3cb3d28698561de0, 0x3cb3eebede725a83, 0x3cb40ae571e09e74, 0x3cb426fb2da6745d,
    0x3cb44300e83c30a4, 0x3cb45ef773cac75d, 0x3cb47adf9e66c336, 0x3cb496ba32488f2f,
    0x3cb4b287f602415d, 0x3cb4ce49acb311dc, 0x3cb4ea001638a605, 0x3cb505abef5e5562,
    0x3cb5214df20a8b5a, 0x3cb53ce6d56a664f, 0x3cb558774e1bb2c8, 0x3cb574000e555f78,
    0x3cb58f81c60e8514, 0x3cb5aafd23241b59, 0x3cb5c672d17d733d, 0x3cb5e1e37b2f8cd3,
    0x3cb5fd4fc89f5e38, 0x3cb618b860a31fc3, 0x3cb6341de8a2b0a2, 0x3cb64f8104b7260b,
    0x3cb66ae257c99672, 0x3cb6864283b13137, 0x3cb6a1a22950b2b1, 0x3cb6bd01e8b343bb,
    0x3cb6d8626128d352, 0x3cb6f3c43161f854, 0x3cb70f27f78b68eb, 0x3cb72a8e516914c6,
    0x3cb745f7dc70eedc, 0x3cb7616535e5731f, 0x3cb77cd6faeff449, 0x3cb7984dc8babd93,
    0x3cb7b3ca3c8b1409, 0x3cb7cf4cf3db22fb, 0x3cb7ead68c73dee7, 0x3cb80667a486ea1f,
    0x3cb82200dac88676, 0x3cb83da2ce899f15, 0x3cb8594e1fd1f5bd, 0x3cb875036f7a7ec5,
    0x3cb890c35f47f72d, 0x3cb8ac8e9205c043, 0x3cb8c865aba10c9c, 0x3cb8e44951446a27,
    0x3cb9003a2973b58f, 0x3cb91c38dc288347, 0x3cb9384612ef0afc, 0x3cb954627903a28a,
    0x3cb9708ebb70d5ee, 0x3cb98ccb892e2a31, 0x3cb9a919933f99bf, 0x3cb9c5798cd5d92c,
    0x3cb9e1ec2b6f7411, 0x3cb9fe7226fad24a, 0x3cba1b0c39f93692, 0x3cba37bb21a2c85b,
    0x3cba547f9e0bbb88, 0x3cba715a724aa9a4, 0x3cba8e4c64a0313d, 0x3cbaab563e9ff108,
    0x3cbac878cd5af5ce, 0x3cbae5b4e18bb336, 0x3cbb030b4fc3a11a, 0x3cbb207cf09a985b,
    0x3cbb3e0aa0e00c00, 0x3cbb5bb541ce3d03, 0x3cbb797db93f8927, 0x3cbb9764f1e5f73c,
    0x3cbbb56bdb85256e, 0x3cbbd3936b2ec0a2, 0x3cbbf1dc9b81ae83, 0x3cbc10486cec16a0,
    0x3cbc2ed7e5f07a2d, 0x3cbc4d8c136e0d1c, 0x3cbc6c6608ec8705, 0x3cbc8b66e0eba617,
    0x3cbcaa8fbd36a2ab, 0x3cbcc9e1c73bd690, 0x3cbce95e3068e037, 0x3cbd0906328b8f6e,
    0x3cbd28db1037ef20, 0x3cbd48de1533c647, 0x3cbd691096e7f123, 0x3cbd8973f4d7fba5,
    0x3cbdaa0999206e70, 0x3cbdcad2f8fc490e, 0x3cbdebd195522e37, 0x3cbe0d06fb49d21c,
    0x3cbe2e74c4ea46f6, 0x3cbe501c99c1d188, 0x3cbe72002f97fe25, 0x3cbe94214b2abf0a,
    0x3cbeb681c0f76f08, 0x3cbed9237610a73a, 0x3cbefc086101eca9, 0x3cbf1f328ac25321,
    0x3cbf42a40fb74d6d, 0x3cbf665f20c90168, 0x3cbf8a6604899782, 0x3cbfaebb187122bf,
    0x3cbfd360d22fe785, 0x3cbff859c118f60b, 0x3cc00ed447d3a075, 0x3cc021a8028fc947,
    0x3cc034a983a902ab, 0x3cc047da4e3ef5c7, 0x3cc05b3bf6adb37e, 0x3cc06ed023a72668,
    0x3cc082988f632e17, 0x3cc0969708e8a254, 0x3cc0aacd7571c0c4, 0x3cc0bf3dd1eed448,
    0x3cc0d3ea34aa3d30, 0x3cc0e8d4cf116593, 0x3cc0fdffefa69fb6, 0x3cc1136e04207041,
    0x3cc129219bbb5d35, 0x3cc13f1d69c4096d, 0x3cc1556448602e3b, 0x3cc16bf93b9deef3,
    0x3cc182df74d21261, 0x3cc19a1a564eebac, 0x3cc1b1ad777f2f8e, 0x3cc1c99ca971a694,
    0x3cc1e1ebfbe4ae39, 0x3cc1fa9fc2e2d901, 0x3cc213bc9d04cc81, 0x3cc22d477a6fd3ee,
    0x3cc24745a4ac9c24, 0x3cc261bcc77658e0, 0x3cc27cb2faa8592e, 0x3cc2982ecd770e78,
    0x3cc2b437532a0a52, 0x3cc2d0d43196db97, 0x3cc2ee0db1a978f5, 0x3cc30becd256aeee,
    0x3cc32a7b5e68a4a3, 0x3cc349c405ae12a3, 0x3cc369d27a33a840, 0x3cc38ab39256410a,
    0x3cc3ac7570ae88fa, 0x3cc3cf27b31704a6, 0x3cc3f2dbaa60f475, 0x3cc417a49cb9e5da,
    0x3cc43d9815545e94, 0x3cc464ce44a73a15, 0x3cc48d62759c43bc, 0x3cc4b7739d6b5a27,
    0x3cc4e3250dcd8902, 0x3cc5109f53e9ac41, 0x3cc54011523a7e42, 0x3cc571b1a94ae41b,
    0x3cc5a5c08b718dd9, 0x3cc5dc8a243ad0fe, 0x3cc61669cf861e4c, 0x3cc653ce7b006aea,
    0x3cc69540be9fe5c3, 0x3cc6db6b8d09e232, 0x3cc72728f05f7a34, 0x3cc7799556090673,
    0x3cc7d42df4d6ce8c, 0x3cc839030529f234, 0x3cc8ab0fbfaa7c14, 0x3cc92ee0946f4496,
    0x3cc9cbee014057ab, 0x3cca8fdc7894775a, 0x3ccb981f3878fdb1, 0x3ccd3bb48209ad33,
];

struct Ziggurat {
    ki: [u64; 256],
    fi: [f64; 256],
}

fn ziggurat() -> &'static Ziggurat {
    static Z: std::sync::OnceLock<Ziggurat> = std::sync::OnceLock::new();
    Z.get_or_init(|| {
        let two52 = 4503599627370496.0;
        let dn: Vec<f64> = ZIG_WI.iter().map(|&w| f64::from_bits(w) * two52).collect();
        let (mut ki, mut fi) = ([0u64; 256], [0f64; 256]);
        ki[0] = (ZIG_R / dn[0] * two52) as u64;
        fi[0] = 1.0;
        fi[255] = (-0.5 * ZIG_R * ZIG_R).exp();
        for i in (1..=254).rev() {
            ki[i + 1] = (dn[i] / dn[i + 1] * two52) as u64;
            fi[i] = (-0.5 * dn[i] * dn[i]).exp();
        }
        Ziggurat { ki, fi }
    })
}

/// numpy's `_gen_mask(max)`: the smallest all-ones bit mask >= max.
fn gen_mask(max: u64) -> u64 {
    let mut mask = max;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_clamps_and_hits_samples() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 0.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(3.0, &xp, &fp), 0.0);
        assert_eq!(interp(1.0, &xp, &fp), 10.0);
        assert_eq!(interp(2.0, &xp, &fp), 0.0);
        assert_eq!(interp(0.5, &xp, &fp), 5.0);
        assert_eq!(interp(1.5, &xp, &fp), 5.0);
    }

    #[test]
    fn remainder_and_mod_as_python() {
        assert_eq!(remainder(3.0, 2.0), -1.0); // 1.5 -> 2 (even)
        assert_eq!(remainder(5.0, 2.0), 1.0); // 2.5 -> 2
        assert_eq!(remainder(-0.25, std::f64::consts::TAU), -0.25);
        assert_eq!(py_mod(-1.0, 360.0), 359.0);
        assert_eq!(py_mod(370.0, 360.0), 10.0);
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
    }

    #[test]
    fn pcg64_matches_numpy() {
        // np.random.default_rng(0).integers(0, 10, 5), .integers(0, 2**40, 2)
        let mut g = Generator::new(0);
        assert_eq!(g.integers(0, 10, 5), vec![8, 6, 5, 2, 3]);
        // np.random.default_rng(0).bit_generator.random_raw(2)
        let mut p = Pcg64::new(0);
        assert_eq!(p.next_u64(), 11749869230777074271);
        assert_eq!(p.next_u64(), 4976686463289251617);
        // np.random.default_rng(0).standard_normal(3)
        let mut g = Generator::new(0);
        let z: Vec<f64> = (0..3).map(|_| g.standard_normal()).collect();
        assert_eq!(z, [0.1257302210933933, -0.1321048632913019, 0.6404226504432821]);
    }

    #[test]
    fn arange_and_argsort() {
        assert_eq!(arange(-180.0, 180.0, 4.0).len(), 90);
        assert_eq!(arange(0.0, 1.0, 0.25), vec![0.0, 0.25, 0.5, 0.75]);
        let v = [3.0, 1.0, 2.0, 1.0, f64::NAN, 0.0];
        assert_eq!(argsort_quick(&v), vec![5, 1, 3, 2, 0, 4]);
        assert_eq!(argsort_stable(&v), vec![5, 1, 3, 2, 0, 4]);
        assert_eq!(py_hypot(3.0, 4.0), 5.0);
    }

    #[test]
    fn hypot_as_python() {
        // values from CPython 3.12's math.hypot
        assert_eq!(py_hypot(3.0, 4.0), 5.0);
        assert_eq!(py_hypot(-0.0, 0.0), 0.0);
        assert_eq!(py_hypot(f64::INFINITY, f64::NAN), f64::INFINITY);
        assert!(py_hypot(1.0, f64::NAN).is_nan());
        assert_eq!(py_hypot(1e-310, 1e-310), 1.4142135623731e-310);
        assert_eq!(py_hypot(0.1, 0.2), 0.223606797749979);
        assert_eq!(py_hypot(1e308, 1e308), 1.4142135623730951e308);
    }
}
