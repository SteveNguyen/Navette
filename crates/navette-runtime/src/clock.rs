//! The runtime's clock: Python's `time.monotonic()` (CLOCK_MONOTONIC on Linux, CLOCK_UPTIME_RAW on macOS; seconds), so that an adapter in another
//! process (a daemon stamping IMU samples or frames) can be on the same clock as the loop. `perf_counter` is
//! Python's `time.perf_counter()` (timings only).

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod sys {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }

    #[cfg(target_os = "linux")]
    const CLOCK_MONOTONIC: i32 = 1;
    // Python's time.monotonic() on macOS is mach_absolute_time(), which is CLOCK_UPTIME_RAW (8), not
    // CLOCK_MONOTONIC (6): the two differ by the time the machine slept
    #[cfg(target_os = "macos")]
    const CLOCK_MONOTONIC: i32 = 8;

    pub fn monotonic() -> f64 {
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: clock_gettime writes one timespec (64-bit time_t and long on the supported targets).
        let r = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
        assert_eq!(r, 0, "clock_gettime(CLOCK_MONOTONIC) failed");
        ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod sys {
    use std::sync::OnceLock;
    use std::time::Instant;

    pub fn monotonic() -> f64 {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
    }
}

/// Seconds on the system's monotonic clock (Python's `time.monotonic()`).
pub fn monotonic() -> f64 {
    sys::monotonic()
}

/// Seconds for timings (Python's `time.perf_counter()`).
pub fn perf_counter() -> f64 {
    sys::monotonic()
}

/// A time source: the runtime's parts that Python gives a `clock` argument take one of these.
pub type Clock = std::sync::Arc<dyn Fn() -> f64 + Send + Sync>;

/// [`monotonic`] as a [`Clock`].
pub fn system() -> Clock {
    std::sync::Arc::new(monotonic)
}
