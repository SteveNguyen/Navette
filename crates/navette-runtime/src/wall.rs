//! Local wall-clock time, for meta.json's "started_wall" (Python: `datetime.now().isoformat()`).

use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
mod sys {
    #[repr(C)]
    pub struct Tm {
        pub tm_sec: i32,
        pub tm_min: i32,
        pub tm_hour: i32,
        pub tm_mday: i32,
        pub tm_mon: i32,
        pub tm_year: i32,
        pub tm_wday: i32,
        pub tm_yday: i32,
        pub tm_isdst: i32,
        pub tm_gmtoff: i64,
        pub tm_zone: *const u8,
    }

    extern "C" {
        pub fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
}

/// (year, month, day, hour, minute, second, microsecond) now, in local time (UTC where localtime is not
/// available).
pub fn local_now() -> (i32, u32, u32, u32, u32, u32, u32) {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let us = d.subsec_micros();
    #[cfg(unix)]
    {
        let mut tm = sys::Tm {
            tm_sec: 0,
            tm_min: 0,
            tm_hour: 0,
            tm_mday: 0,
            tm_mon: 0,
            tm_year: 0,
            tm_wday: 0,
            tm_yday: 0,
            tm_isdst: 0,
            tm_gmtoff: 0,
            tm_zone: std::ptr::null(),
        };
        // SAFETY: localtime_r reads one time_t (64-bit on the supported targets) and fills one struct tm.
        let r = unsafe { sys::localtime_r(&secs, &mut tm) };
        if !r.is_null() {
            return (
                tm.tm_year + 1900,
                (tm.tm_mon + 1) as u32,
                tm.tm_mday as u32,
                tm.tm_hour as u32,
                tm.tm_min as u32,
                tm.tm_sec as u32,
                us,
            );
        }
    }
    utc(secs, us)
}

/// Civil date of a Unix time (UTC).
fn utc(secs: i64, us: u32) -> (i32, u32, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400) as u32;
    // Howard Hinnant's days_from_civil inverse
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = (yoe + era * 400 + if m <= 2 { 1 } else { 0 }) as i32;
    (y, m, d, rem / 3600, rem / 60 % 60, rem % 60, us)
}
