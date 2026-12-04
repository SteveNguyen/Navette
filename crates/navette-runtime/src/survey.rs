//! `[survey]` (Rust runtime only, no Python counterpart): map only standing still, and stop now and then to
//! look around with the head. For a robot whose camera shakes while it moves — a legged robot waddles, and a
//! frame taken mid-step puts the floor at the wrong distance — where the Reachy Mini on its balancing base maps
//! while it drives.
//!
//! Two parts, both driven by the loop:
//!
//! - [`Still`]: the base has been still for `still_s` (no command sent, odometry under `still_v` / `still_w`).
//!   Only then does a navigator step add its frame to the map (`Navigator::set_mapping`).
//! - [`Survey`]: every `every_m` driven or `every_deg` turned, and at each START, the robot holds still and
//!   looks straight ahead, then `yaw_deg` to each side with the head; `n_frames` still frames at each pose go
//!   into the map only (`Navigator::observe`, as a glance's). The head then goes back to the navigation pose.
//!
//! Like a glance, a survey holds the base at zero velocity and its frames take no navigator step; unlike one, it
//! is long (seconds), so the loop gives the navigator a clock that does not count the surveys: an explorer that
//! made progress before a survey is not "blocked" after it.

use crate::config::Survey as SurveyCfg;
use crate::interfaces::Head;
use crate::numpy::py_mod;

/// The base has been still for a while.
#[derive(Clone, Debug, Default)]
pub struct Still {
    since: Option<f64>,
}

impl Still {
    /// `now`: still at this frame (no command sent, odometry under the thresholds). True once it has been so
    /// for `still_s` without a break.
    pub fn update(&mut self, t: f64, now: bool, still_s: f64) -> bool {
        if !now {
            self.since = None;
            return false;
        }
        let since = *self.since.get_or_insert(t);
        t - since >= still_s
    }

    /// Still at this frame by the thresholds: nothing sent, odometry slow.
    pub fn now(cfg: &SurveyCfg, sent: (f64, f64), v: f64, w: f64) -> bool {
        sent == (0.0, 0.0) && v.abs() < cfg.still_v && w.abs() < cfg.still_w
    }
}

/// What the loop does with a frame while a survey is under way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurveyFrame {
    /// Waiting for the base to be still, or for the head: hold, frame not used.
    Hold,
    /// Still, head settled: into the map, hold.
    Look,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Holding until the base is still.
    Stop,
    /// The head is moving to pose k.
    Turn,
    /// Frames at pose k.
    Look,
    /// The head is going back to the navigation pose.
    Back,
}

pub struct Survey {
    cfg: SurveyCfg,
    /// Head yaws (rad) in order; the first is the navigation pose (no head move).
    poses: Vec<f64>,
    /// The head's move_s plus settle_s.
    wait_s: f64,
    phase: Option<Phase>,
    t_phase: f64,
    k: usize,
    n: i64,
    retried: bool,
    /// Base pose (odometry) where the last survey ended: the distance and turn to the next.
    anchor: Option<[f64; 3]>,
    /// Surveys begun.
    pub count: u64,
    /// The head was not back at the navigation pose after a survey (once per survey, for the log).
    pub failed: bool,
}

impl Survey {
    /// `head`: the robot's, if any. Without one, or one that cannot turn, a survey looks straight ahead only.
    pub fn new(cfg: &SurveyCfg, head: Option<&mut (dyn Head + '_)>) -> Self {
        let yaw = cfg.yaw_deg.to_radians();
        let turns = yaw > 0.0 && head.as_ref().is_some();
        let poses = if turns { vec![0.0, yaw, -yaw] } else { vec![0.0] };
        let move_s = head.map_or(0.0, |h| h.move_s());
        Self {
            cfg: cfg.clone(),
            poses,
            wait_s: move_s + cfg.settle_s,
            phase: None,
            t_phase: 0.0,
            k: 0,
            n: 0,
            retried: false,
            anchor: None,
            count: 0,
            failed: false,
        }
    }

    pub fn active(&self) -> bool {
        self.phase.is_some()
    }

    /// Driven `every_m` or turned `every_deg` since the last survey ended (`pose`: the base's, odometry). True
    /// before the first.
    pub fn due(&self, pose: [f64; 3]) -> bool {
        let Some(a) = self.anchor else {
            return true;
        };
        let pi = std::f64::consts::PI;
        let turned = (py_mod(pose[2] - a[2] + pi, 2.0 * pi) - pi).abs().to_degrees();
        let moved = (pose[0] - a[0]).hypot(pose[1] - a[1]);
        (self.cfg.every_m > 0.0 && moved >= self.cfg.every_m)
            || (self.cfg.every_deg > 0.0 && turned >= self.cfg.every_deg)
    }

    /// Start one unless one is under way. The base is held from here; the looks wait for it to be still.
    pub fn begin(&mut self, t: f64) -> bool {
        if self.active() {
            return false;
        }
        self.phase = Some(Phase::Stop);
        self.t_phase = t;
        self.k = 0;
        self.n = 0;
        self.count += 1;
        true
    }

    /// What to do with this frame (None: not active). `still`: the base has been still for `still_s`. `pose`:
    /// the base's, kept as the anchor when the survey ends.
    pub fn frame(
        &mut self,
        head: Option<&mut (dyn Head + '_)>,
        t: f64,
        still: bool,
        pose: [f64; 3],
    ) -> Option<SurveyFrame> {
        let mut head = head;
        loop {
            match self.phase? {
                Phase::Stop => {
                    if !still {
                        return Some(SurveyFrame::Hold);
                    }
                    self.phase = Some(Phase::Look); // pose 0 is the navigation pose: no head move
                    self.n = 0;
                }
                Phase::Turn => {
                    if t - self.t_phase < self.wait_s {
                        return Some(SurveyFrame::Hold);
                    }
                    self.phase = Some(Phase::Look);
                    self.n = 0;
                }
                Phase::Look => {
                    if !still {
                        return Some(SurveyFrame::Hold); // a frame of a moving base is not mapped
                    }
                    if self.n < self.cfg.n_frames {
                        self.n += 1;
                        return Some(SurveyFrame::Look);
                    }
                    self.k += 1;
                    self.t_phase = t;
                    if self.k < self.poses.len() {
                        let yaw = self.poses[self.k];
                        if let Some(h) = head.as_deref_mut() {
                            h.look_yaw(yaw);
                        }
                        self.phase = Some(Phase::Turn);
                    } else if self.poses.len() > 1 {
                        if let Some(h) = head.as_deref_mut() {
                            h.look_back();
                        }
                        self.retried = false;
                        self.phase = Some(Phase::Back);
                    } else {
                        self.end(t, pose);
                        return None;
                    }
                }
                Phase::Back => {
                    if t - self.t_phase < self.wait_s {
                        return Some(SurveyFrame::Hold);
                    }
                    if let Some(h) = head.as_deref_mut() {
                        if !h.is_back() && !self.retried {
                            self.retried = true;
                            self.t_phase = t;
                            h.look_back();
                            return Some(SurveyFrame::Hold);
                        }
                        self.failed = !h.is_back();
                    }
                    self.end(t, pose);
                    return None;
                }
            }
        }
    }

    fn end(&mut self, _t: f64, pose: [f64; 3]) {
        self.phase = None;
        self.anchor = Some(pose);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::survey_off;

    #[derive(Default)]
    struct FakeHead {
        calls: Vec<String>,
        back: bool,
    }

    impl Head for FakeHead {
        fn move_s(&self) -> f64 {
            0.5
        }
        fn look_down(&mut self) {
            self.calls.push("down".into());
        }
        fn look_back(&mut self) {
            self.calls.push("back".into());
            self.back = true;
        }
        fn is_back(&mut self) -> bool {
            self.back
        }
        fn look_yaw(&mut self, yaw: f64) -> bool {
            self.calls.push(format!("yaw {:.0}", yaw.to_degrees()));
            self.back = false;
            true
        }
    }

    fn cfg() -> SurveyCfg {
        SurveyCfg {
            enabled: true,
            still_s: 1.0,
            every_m: 0.5,
            every_deg: 60.0,
            yaw_deg: 50.0,
            n_frames: 2,
            settle_s: 0.3,
            ..survey_off()
        }
    }

    #[test]
    fn still_needs_still_s_without_a_break() {
        let mut s = Still::default();
        assert!(!s.update(0.0, true, 1.0));
        assert!(!s.update(0.9, true, 1.0));
        assert!(s.update(1.0, true, 1.0));
        assert!(!s.update(1.1, false, 1.0), "a step breaks it");
        assert!(!s.update(1.5, true, 1.0));
        assert!(s.update(2.5, true, 1.0));
        let c = cfg();
        assert!(Still::now(&c, (0.0, 0.0), 0.01, 0.0));
        assert!(
            !Still::now(&c, (0.1, 0.0), 0.0, 0.0),
            "a command sent is not still"
        );
        assert!(
            !Still::now(&c, (0.0, 0.0), 0.05, 0.0),
            "the legs still carrying it"
        );
    }

    /// Stop until still, look ahead, then left, then right, each settled and n_frames long, then back.
    #[test]
    fn a_survey_looks_ahead_left_and_right_from_a_still_base() {
        let mut head = FakeHead::default();
        let mut s = Survey::new(&cfg(), Some(&mut head));
        assert!(s.due([0.0; 3]));
        assert!(s.begin(0.0));
        let mut log = Vec::new();
        let mut t = 0.0;
        let still_from = 0.8;
        while let Some(f) = s.frame(Some(&mut head), t, t >= still_from, [0.0; 3]) {
            log.push((t, f));
            t += 0.1;
            assert!(t < 10.0, "never ends");
        }
        let looks: Vec<f64> = log
            .iter()
            .filter(|(_, f)| *f == SurveyFrame::Look)
            .map(|(t, _)| *t)
            .collect();
        assert_eq!(looks.len(), 6, "{log:?}");
        assert!(looks[0] >= still_from, "nothing mapped before the base is still");
        assert_eq!(head.calls, ["yaw 50", "yaw -50", "back"]);
        assert!(!s.active() && !s.failed);
        // the anchor: not due again until it has gone every_m or every_deg
        assert!(!s.due([0.3, 0.0, 0.5]));
        assert!(s.due([0.5, 0.0, 0.0]));
        assert!(s.due([0.0, 0.0, 61f64.to_radians()]));
    }

    #[test]
    fn a_base_that_moves_during_a_look_holds_it() {
        let mut head = FakeHead::default();
        let mut s = Survey::new(&cfg(), Some(&mut head));
        s.begin(0.0);
        assert_eq!(
            s.frame(Some(&mut head), 0.0, true, [0.0; 3]),
            Some(SurveyFrame::Look)
        );
        assert_eq!(
            s.frame(Some(&mut head), 0.1, false, [0.0; 3]),
            Some(SurveyFrame::Hold)
        );
        assert_eq!(
            s.frame(Some(&mut head), 0.2, true, [0.0; 3]),
            Some(SurveyFrame::Look)
        );
        assert_eq!(head.calls.len(), 0, "still on the first pose");
    }

    #[test]
    fn without_a_head_it_looks_ahead_only() {
        let mut s = Survey::new(&cfg(), None);
        s.begin(0.0);
        let mut n = 0;
        let mut t = 0.0;
        while let Some(f) = s.frame(None, t, true, [0.0; 3]) {
            n += (f == SurveyFrame::Look) as i32;
            t += 0.1;
        }
        assert_eq!(n, 2);
    }

    #[test]
    fn a_head_not_back_is_retried_once_then_reported() {
        struct Stuck;
        impl Head for Stuck {
            fn move_s(&self) -> f64 {
                0.1
            }
            fn look_down(&mut self) {}
            fn look_back(&mut self) {}
            fn is_back(&mut self) -> bool {
                false
            }
            fn look_yaw(&mut self, _: f64) -> bool {
                true
            }
        }
        let mut head = Stuck;
        let mut s = Survey::new(&cfg(), Some(&mut head));
        s.begin(0.0);
        let mut t = 0.0;
        while s.frame(Some(&mut head), t, true, [0.0; 3]).is_some() {
            t += 0.1;
        }
        assert!(s.failed);
    }
}
