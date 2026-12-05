//! `[survey]`: map only standing still, and stop now and then to look around with the head. For a robot whose
//! camera shakes while it moves — a legged robot waddles, and a frame taken mid-step puts the floor at the wrong
//! distance — where the Reachy Mini on its balancing base maps while it drives.
//!
//! Two parts, both driven by the loop:
//!
//! - [`Still`]: the base has been still for `still_s` (no command sent, odometry under `still_v` / `still_w`).
//!   Only then does a navigator step add its frame to the map (`Navigator::set_mapping`), unless `map_moving`.
//! - [`Survey`]: every `every_m` driven or `every_deg` turned, and at each START (not in teleop, nor after a
//!   STOP: a STOP cancels it and sends the head back), the robot holds still and
//!   looks around; its frames go into the map only (`Navigator::observe`, as a glance's). Two ways:
//!   - `yaw_rate_dps` 0 (discrete): it looks straight ahead, then `yaw_deg` to each side with the head,
//!     `n_frames` still frames at each pose, then the head goes back to the navigation pose.
//!   - `yaw_rate_dps` > 0 (continuous, the microduck's): it maps straight ahead for `settle_s`, then sweeps the
//!     head ahead -> `yaw_deg` left -> `yaw_deg` right -> ahead at `yaw_rate_dps`, every still frame into the
//!     map (each frame's camera pose is measured, so the sweep's speed costs nothing until the picture blurs),
//!     then the head back (move_s + settle_s, checked, one retry). A head whose `look_yaw` says false maps
//!     straight ahead only.
//!
//!   With `turn_deg` > 0 it then turns the base in place, left, by `turn_deg` (at up to `turn_w`, slowing over
//!   its last 30 deg; done within 5 deg, or after turn / turn_w x 2 + 3 s with a note), waits to be still and
//!   looks again: a 90 deg sweep, a half turn and another sweep see all around.
//!
//! Like a glance, a survey's frames take no navigator step; unlike one, it is long (seconds), so the loop gives
//! the navigator a clock that does not count the surveys: an explorer that made progress before a survey is not
//! "blocked" after it.

use crate::config::Survey as SurveyCfg;
use crate::interfaces::Head;
use crate::numpy::py_mod;
use std::f64::consts::PI;

/// The half turn ends this close to its angle (deg; the odometry places what is seen next) ...
pub const TURN_DONE_DEG: f64 = 5.0;
/// ... slowing over its last this many degrees, ...
pub const TURN_SLOW_DEG: f64 = 30.0;
/// ... to no slower than this (rad/s: the gait's slowest sure turn, explore.spin_w_min on the microduck).
pub const TURN_MIN_W: f64 = 0.3;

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

/// Head yaw (rad) after `s` rad of sweep: 0 -> +yaw -> -yaw -> 0 (4 yaw in all), then 0.
pub fn sweep_yaw(s: f64, yaw: f64) -> f64 {
    if s < yaw {
        s
    } else if s < 3.0 * yaw {
        2.0 * yaw - s
    } else if s < 4.0 * yaw {
        s - 4.0 * yaw
    } else {
        0.0
    }
}

/// What the loop does with a frame while a survey is under way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurveyFrame {
    /// Waiting for the base to be still, or for the head: hold, frame not used.
    Hold,
    /// Still, head settled: into the map, hold.
    Look,
    /// Turning the base in place at [`Survey::w`] rad/s: the frame on the page, not in the map.
    Turn,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Holding until the base is still.
    Stop,
    /// Discrete: the head is moving to pose k.
    Move,
    /// Discrete: frames at pose k.
    Look,
    /// Continuous: mapping straight ahead for settle_s.
    Ahead,
    /// Continuous: the head sweeping.
    Sweep,
    /// The head is going back to the navigation pose.
    Back,
    /// The base turning in place between two looks.
    Spin,
}

pub struct Survey {
    cfg: SurveyCfg,
    /// Discrete: head yaws (rad) in order; the first is the navigation pose (no head move).
    poses: Vec<f64>,
    /// Continuous: the sweep's yaw each side (rad); 0 without a head that turns.
    yaw: f64,
    /// Continuous: the sweep's rate (rad/s); 0: discrete.
    rate: f64,
    /// The head's move_s plus settle_s.
    wait_s: f64,
    phase: Option<Phase>,
    t_phase: f64,
    t_last: Option<f64>,
    k: usize,
    n: i64,
    /// Rad swept so far.
    s: f64,
    retried: bool,
    /// Looks per survey: one, or one each side of the turn; the current one.
    legs: usize,
    leg: usize,
    /// The turn (rad), what has been turned of it, the heading at the last frame, its timeout (s).
    turn: f64,
    turned: f64,
    th_last: f64,
    turn_timeout_s: f64,
    /// Turn rate (rad/s) while a frame says [`SurveyFrame::Turn`]; 0 otherwise.
    pub w: f64,
    /// Base pose (odometry) where the last survey ended: the distance and turn to the next.
    anchor: Option<[f64; 3]>,
    /// Surveys begun.
    pub count: u64,
    /// The head was not back at the navigation pose after a survey (once per survey, for the log).
    pub failed: bool,
    /// What went wrong, for the loop's log (it drains them).
    pub notes: Vec<String>,
}

impl Survey {
    /// `head`: the robot's, if any. Without one, a survey looks straight ahead only.
    pub fn new(cfg: &SurveyCfg, head: Option<&mut (dyn Head + '_)>) -> Self {
        let yaw = cfg.yaw_deg.to_radians();
        let turns = yaw > 0.0 && head.as_ref().is_some();
        let poses = if turns { vec![0.0, yaw, -yaw] } else { vec![0.0] };
        let move_s = head.map_or(0.0, |h| h.move_s());
        let turn = cfg.turn_deg.to_radians();
        Self {
            cfg: cfg.clone(),
            poses,
            yaw: if turns { yaw } else { 0.0 },
            rate: cfg.yaw_rate_dps.to_radians(),
            wait_s: move_s + cfg.settle_s,
            phase: None,
            t_phase: 0.0,
            t_last: None,
            k: 0,
            n: 0,
            s: 0.0,
            retried: false,
            legs: if turn > 0.0 { 2 } else { 1 },
            leg: 0,
            turn,
            turned: 0.0,
            th_last: 0.0,
            turn_timeout_s: if turn > 0.0 {
                turn / cfg.turn_w * 2.0 + 3.0
            } else {
                0.0
            },
            w: 0.0,
            anchor: None,
            count: 0,
            failed: false,
            notes: Vec::new(),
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
        let turned = (py_mod(pose[2] - a[2] + PI, 2.0 * PI) - PI).abs().to_degrees();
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
        self.t_last = None;
        self.k = 0;
        self.n = 0;
        self.s = 0.0;
        self.leg = 0;
        self.w = 0.0;
        self.count += 1;
        true
    }

    /// A STOP: the head back to the navigation pose, no survey under way (no anchor: the next START surveys).
    pub fn cancel(&mut self, head: Option<&mut (dyn Head + '_)>) {
        if self.active() {
            if let Some(h) = head {
                h.look_back();
            }
        }
        self.phase = None;
        self.w = 0.0;
    }

    /// What to do with this frame (None: not active). `still`: the base has been still for `still_s`. `pose`:
    /// the base's (odometry: the turn's heading), kept as the anchor when the survey ends.
    pub fn frame(
        &mut self,
        head: Option<&mut (dyn Head + '_)>,
        t: f64,
        still: bool,
        pose: [f64; 3],
    ) -> Option<SurveyFrame> {
        let mut head = head;
        let mut dt = self.t_last.map_or(0.0, |tl| (t - tl).max(0.0));
        self.t_last = Some(t);
        loop {
            match self.phase? {
                Phase::Stop => {
                    if !still {
                        return Some(SurveyFrame::Hold);
                    }
                    self.t_phase = t;
                    self.k = 0;
                    self.n = 0;
                    // pose 0 is the navigation pose: no head move
                    self.phase = Some(if self.rate > 0.0 {
                        Phase::Ahead
                    } else {
                        Phase::Look
                    });
                }
                Phase::Move => {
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
                        self.phase = Some(Phase::Move);
                    } else if self.poses.len() > 1 {
                        if let Some(h) = head.as_deref_mut() {
                            h.look_back();
                        }
                        self.retried = false;
                        self.phase = Some(Phase::Back);
                    } else {
                        return self.next(t, pose);
                    }
                }
                Phase::Ahead => {
                    if !still {
                        return Some(SurveyFrame::Hold);
                    }
                    if t - self.t_phase < self.cfg.settle_s {
                        return Some(SurveyFrame::Look);
                    }
                    if self.yaw <= 0.0 {
                        return self.next(t, pose);
                    }
                    self.phase = Some(Phase::Sweep);
                    self.s = 0.0;
                    dt = 0.0;
                }
                Phase::Sweep => {
                    if !still {
                        return Some(SurveyFrame::Hold); // the legs moved under it: the head waits, nothing mapped
                    }
                    let first = self.s == 0.0;
                    self.s += self.rate * dt;
                    if self.s < 4.0 * self.yaw {
                        let ok = head
                            .as_deref_mut()
                            .is_some_and(|h| h.look_yaw(sweep_yaw(self.s, self.yaw)));
                        if !ok && first {
                            self.yaw = 0.0; // a head that cannot turn: straight ahead only, from now on
                            return self.next(t, pose);
                        }
                        return Some(SurveyFrame::Look);
                    }
                    if let Some(h) = head.as_deref_mut() {
                        h.look_back();
                    }
                    self.phase = Some(Phase::Back);
                    self.t_phase = t;
                    self.retried = false;
                }
                Phase::Back => {
                    if t - self.t_phase < self.wait_s {
                        // continuous: the head's way back is mapped too (its pose is measured)
                        let look = self.rate > 0.0 && still;
                        return Some(if look {
                            SurveyFrame::Look
                        } else {
                            SurveyFrame::Hold
                        });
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
                    return self.next(t, pose);
                }
                Phase::Spin => {
                    let d = pose[2] - self.th_last;
                    self.turned += py_mod(d + PI, 2.0 * PI) - PI; // summed: a half turn crosses +-pi
                    self.th_last = pose[2];
                    let left = self.turn - self.turned;
                    let timed_out = t - self.t_phase > self.turn_timeout_s;
                    if left > TURN_DONE_DEG.to_radians() && !timed_out {
                        self.w = self.turn_rate(left);
                        return Some(SurveyFrame::Turn);
                    }
                    if timed_out {
                        self.notes.push(format!(
                            "survey: turned {:.0} of {:.0} deg in {:.0} s; looking from there",
                            self.turned.to_degrees(),
                            self.cfg.turn_deg,
                            self.turn_timeout_s
                        ));
                    }
                    self.w = 0.0;
                    self.phase = Some(Phase::Stop); // wait to be still, then look again
                    self.t_phase = t;
                    return Some(SurveyFrame::Hold);
                }
            }
        }
    }

    /// Up to turn_w, slowing over the last TURN_SLOW_DEG to no less than TURN_MIN_W (nor more than turn_w).
    fn turn_rate(&self, left: f64) -> f64 {
        let w = self.cfg.turn_w;
        w.min(TURN_MIN_W.max(w * left / TURN_SLOW_DEG.to_radians()))
    }

    /// One look done: turn for the next, or the survey is over.
    fn next(&mut self, t: f64, pose: [f64; 3]) -> Option<SurveyFrame> {
        self.leg += 1;
        if self.leg < self.legs {
            self.phase = Some(Phase::Spin);
            self.t_phase = t;
            self.turned = 0.0;
            self.th_last = pose[2];
            self.w = self.turn_rate(self.turn);
            return Some(SurveyFrame::Turn);
        }
        self.phase = None;
        self.w = 0.0;
        self.anchor = Some(pose);
        None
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

    // ------------------------------------------------------------ the continuous sweep and the turn

    /// A head that turns and does not glance, its moves instant unless `stuck`.
    #[derive(Default)]
    struct TurnHead {
        yaws: Vec<f64>,
        calls: Vec<&'static str>,
        yaw: f64,
        stuck: bool,
    }

    impl Head for TurnHead {
        fn move_s(&self) -> f64 {
            0.2
        }
        fn look_down(&mut self) {
            panic!("never called: glances false");
        }
        fn look_back(&mut self) {
            self.calls.push("back");
            self.yaw = if self.stuck { 0.3 } else { 0.0 }; // stuck: caught on something, still turned
        }
        fn is_back(&mut self) -> bool {
            self.yaw.abs() < 1e-9
        }
        fn glances(&self) -> bool {
            false
        }
        fn look_yaw(&mut self, yaw: f64) -> bool {
            self.yaws.push(yaw);
            self.yaw = yaw;
            true
        }
    }

    /// microduck-python's tests/test_survey.py ON: a 30 deg sweep at 20 deg/s.
    fn on() -> SurveyCfg {
        SurveyCfg {
            enabled: true,
            still_s: 1.0,
            every_m: 0.5,
            every_deg: 60.0,
            yaw_deg: 30.0,
            yaw_rate_dps: 20.0,
            settle_s: 0.5,
            ..survey_off()
        }
    }

    /// Frames every dt until the survey ends, the base still from `still_from`: (t, frame).
    fn run_survey(
        s: &mut Survey,
        head: Option<&mut (dyn Head + '_)>,
        still_from: f64,
        t_max: f64,
    ) -> Vec<(f64, SurveyFrame)> {
        let mut head = head;
        let (mut out, mut t) = (Vec::new(), 0.0);
        while let Some(f) = s.frame(head.as_deref_mut(), t, t >= still_from, [0.0; 3]) {
            out.push((t, f));
            t += 0.1;
            assert!(t < t_max, "never ends");
        }
        out
    }

    #[test]
    fn the_sweep_goes_left_right_and_back_ahead_without_jumps() {
        let y = 30f64.to_radians();
        let yaws: Vec<f64> = (0..)
            .map(|i| i as f64 * 0.01)
            .take_while(|s| *s < 4.0 * y + 0.1)
            .map(|s| sweep_yaw(s, y))
            .collect();
        let max = yaws.iter().cloned().fold(f64::MIN, f64::max);
        let min = yaws.iter().cloned().fold(f64::MAX, f64::min);
        assert!((max - y).abs() < 0.01 && (min + y).abs() < 0.01);
        assert!(yaws.windows(2).all(|w| (w[1] - w[0]).abs() <= 0.01 + 1e-12));
        assert_eq!(*yaws.last().unwrap(), 0.0);
        let at = |v: f64| yaws.iter().position(|x| *x == v).unwrap();
        assert!(at(max) < at(min), "left first");
    }

    #[test]
    fn a_survey_maps_a_still_base_ahead_then_while_the_head_sweeps_slowly() {
        let mut head = TurnHead::default();
        let mut s = Survey::new(&on(), Some(&mut head));
        assert!(s.due([0.0; 3]) && s.begin(0.0) && !s.begin(0.1));
        let frames = run_survey(&mut s, Some(&mut head), 0.75, 30.0);
        let looks: Vec<f64> = frames
            .iter()
            .filter(|(_, f)| *f == SurveyFrame::Look)
            .map(|(t, _)| *t)
            .collect();
        assert!(looks[0] >= 0.75, "nothing mapped before the base is still");
        assert!(frames
            .iter()
            .filter(|(t, _)| *t < 0.75)
            .all(|(_, f)| *f == SurveyFrame::Hold));
        // 0.5 s ahead, then 4 x 30 deg at 20 deg/s = 6 s of sweep, then the move back: all of it mapped
        assert!(looks.len() as f64 >= 0.5 / 0.1 + 6.0 / 0.1, "{}", looks.len());
        let max = head.yaws.iter().cloned().fold(f64::MIN, f64::max);
        let min = head.yaws.iter().cloned().fold(f64::MAX, f64::min);
        assert!((max - 30f64.to_radians()).abs() < 0.04 && (min + 30f64.to_radians()).abs() < 0.04);
        let mut prev = 0.0;
        for y in &head.yaws {
            assert!((y - prev).abs() <= 20f64.to_radians() * 0.1 + 1e-9, "slowly");
            prev = *y;
        }
        assert_eq!(head.calls, ["back"]);
        assert!(!s.active() && !s.failed);
        assert!(!s.due([0.3, 0.0, 40f64.to_radians()]));
        assert!(s.due([0.5, 0.0, 0.0]) && s.due([0.0, 0.0, 61f64.to_radians()]));
    }

    #[test]
    fn the_sweep_holds_while_the_legs_move() {
        let mut head = TurnHead::default();
        let mut s = Survey::new(&on(), Some(&mut head));
        s.begin(0.0);
        let mut t = 0.0;
        while head.yaws.len() < 5 {
            s.frame(Some(&mut head), t, true, [0.0; 3]);
            t += 0.1;
        }
        let yaw = head.yaw;
        for _ in 0..5 {
            let f = s.frame(Some(&mut head), t, false, [0.0; 3]);
            assert_eq!(f, Some(SurveyFrame::Hold), "the legs move: no mapping");
            t += 0.1;
        }
        assert_eq!(head.yaw, yaw, "the head waits");
        let f = s.frame(Some(&mut head), t, true, [0.0; 3]);
        assert_eq!(f, Some(SurveyFrame::Look));
        assert!(
            (head.yaw - yaw).abs() <= 20f64.to_radians() * 0.1 + 1e-9,
            "goes on where it was, at the same rate"
        );
    }

    #[test]
    fn a_sweeping_head_not_back_is_sent_back_once_more_then_reported() {
        let mut head = TurnHead {
            stuck: true,
            ..Default::default()
        };
        let mut s = Survey::new(&on(), Some(&mut head));
        s.begin(0.0);
        run_survey(&mut s, Some(&mut head), 0.0, 30.0);
        assert_eq!(head.calls, ["back", "back"]);
        assert!(s.failed && !s.active());
    }

    #[test]
    fn without_a_turning_head_a_sweep_maps_ahead_only() {
        // no head, and a head whose look_yaw says it cannot (Python: no look_yaw attribute)
        let mut s = Survey::new(&on(), None);
        s.begin(0.0);
        let frames = run_survey(&mut s, None, 0.0, 30.0);
        assert_eq!(frames.len(), 5); // settle_s 0.5 at 0.1 s
        assert!(frames.iter().all(|(_, f)| *f == SurveyFrame::Look));
        let mut head = Stuck;
        let mut s = Survey::new(&on(), Some(&mut head));
        s.begin(0.0);
        let frames = run_survey(&mut s, Some(&mut head), 0.0, 30.0);
        assert_eq!(frames.len(), 5);
        // a STOP: no survey under way, the head sent back
        let mut head = TurnHead::default();
        let mut s = Survey::new(&on(), Some(&mut head));
        s.begin(0.0);
        s.frame(Some(&mut head), 0.0, true, [0.0; 3]);
        s.cancel(Some(&mut head));
        assert!(!s.active() && s.frame(Some(&mut head), 0.1, true, [0.0; 3]).is_none());
        assert_eq!(head.calls, ["back"]);
        assert!(s.due([0.0; 3]), "a cancelled survey sets no anchor");
    }

    /// A head that cannot turn (look_yaw false) and never gets back.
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
    }

    /// Sweep, turn 180 deg in place (the base's heading from the pose it is given, wrapped: the turn crosses
    /// +-pi), wait to be still, sweep.
    #[test]
    fn a_half_turn_between_two_sweeps_looks_all_around() {
        let mut head = TurnHead::default();
        let cfg = SurveyCfg {
            turn_deg: 180.0,
            turn_w: 0.6,
            ..on()
        };
        let mut s = Survey::new(&cfg, Some(&mut head));
        s.begin(0.0);
        let (mut t, mut th, mut still_since) = (0.0, 0.0f64, 0.0);
        let mut log = Vec::new();
        let wrap = |a: f64| a - 2.0 * PI * (a / (2.0 * PI)).round(); // Python's math.remainder
        while let Some(f) = s.frame(Some(&mut head), t, t - still_since >= 1.0, [0.0, 0.0, wrap(th)]) {
            log.push((f, th));
            if f == SurveyFrame::Turn {
                assert!(s.w >= 0.3 - 1e-9 && s.w <= 0.6, "{}", s.w);
                th += s.w * 0.1;
                still_since = t + 0.1; // moving: still again only 1 s after the last turning frame
            }
            t += 0.1;
            assert!(t < 60.0, "never ends");
        }
        let kinds: Vec<SurveyFrame> = log.iter().map(|(f, _)| *f).collect();
        let first = kinds.iter().position(|f| *f == SurveyFrame::Turn).unwrap();
        let last = kinds.iter().rposition(|f| *f == SurveyFrame::Turn).unwrap();
        assert!(kinds[..first].contains(&SurveyFrame::Look) && kinds[last..].contains(&SurveyFrame::Look));
        assert!(kinds[first..=last].iter().all(|f| *f == SurveyFrame::Turn));
        assert!(
            (th.to_degrees() - 180.0).abs() < 6.0,
            "turned by half, left: {}",
            th.to_degrees()
        );
        let after: Vec<f64> = log[last..]
            .iter()
            .filter(|(f, _)| *f == SurveyFrame::Look)
            .map(|(_, th)| *th)
            .collect();
        assert!(!after.is_empty() && after.iter().all(|x| (x.to_degrees() - 180.0).abs() < 6.0));
        assert_eq!(head.calls, ["back", "back"]);
        assert!(s.notes.is_empty() && !s.active() && s.w == 0.0);
        let max = head.yaws.iter().cloned().fold(f64::MIN, f64::max);
        let min = head.yaws.iter().cloned().fold(f64::MAX, f64::min);
        assert!(max > 25f64.to_radians() && min < -25f64.to_radians());
        // the anchor is where it ended: not due again for the turn it made itself
        assert!(!s.due([0.0, 0.0, wrap(th)]));
    }

    #[test]
    fn a_turn_that_does_not_happen_times_out_and_looks_from_there() {
        let cfg = SurveyCfg {
            turn_deg: 180.0,
            turn_w: 0.6,
            ..on()
        };
        let mut head = TurnHead::default();
        let mut s = Survey::new(&cfg, Some(&mut head));
        s.begin(0.0);
        let frames = run_survey(&mut s, Some(&mut head), 0.0, 60.0); // the pose never turns (a dry run)
        assert!(frames.iter().any(|(_, f)| *f == SurveyFrame::Turn));
        assert_eq!(frames.last().unwrap().1, SurveyFrame::Look);
        assert_eq!(s.notes.len(), 1);
        assert!(s.notes[0].contains("turned 0 of 180"), "{}", s.notes[0]);
    }

    /// The turn also follows the discrete survey: ahead, left, right, back; turn; again.
    #[test]
    fn a_discrete_survey_turns_too() {
        let cfg = SurveyCfg {
            turn_deg: 90.0,
            turn_w: 0.5,
            ..cfg()
        };
        let mut head = FakeHead::default();
        let mut s = Survey::new(&cfg, Some(&mut head));
        s.begin(0.0);
        let (mut t, mut th) = (0.0, 0.0);
        let mut looks = 0;
        let mut turns = 0;
        while let Some(f) = s.frame(Some(&mut head), t, true, [0.0, 0.0, th]) {
            match f {
                SurveyFrame::Look => looks += 1,
                SurveyFrame::Turn => {
                    turns += 1;
                    th += s.w * 0.1;
                }
                SurveyFrame::Hold => {}
            }
            t += 0.1;
            assert!(t < 60.0, "never ends");
        }
        assert_eq!(looks, 12, "n_frames at 3 poses, twice");
        assert!(turns > 0 && (th.to_degrees() - 90.0).abs() < 6.0);
        assert_eq!(
            head.calls,
            ["yaw 50", "yaw -50", "back", "yaw 50", "yaw -50", "back"]
        );
    }
}
