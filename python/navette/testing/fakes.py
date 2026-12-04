"""A fake robot for tests without hardware: a point robot on a flat floor, with a wall across its way or in
a room of wall segments (walls, boxes).

    world = FakeWorld()                       # clock: time.monotonic, or a ManualClock for instant tests
    world = FakeWorld(walls=np.vstack([box(-1, -1, 2, 1), box(1.2, -0.2, 1.5, 0.2)]))  # a room with a box
    robot = FakeRobot(world)                  # .camera .imu .base (navette.interfaces)

FakeWorld is the truth (pose of the base, walls); the fake devices read it:
  FakeBase    unicycle model, velocity applied at once; dead-man; start delay; scripted faults
  FakeCamera  ideal pinhole pitched down, floor mask of the flat floor up to the walls
  FakeImu     still head: specific force g along 'up', gyro = the base's yaw rate about 'up'

Also the test doubles for what the runtime gets injected from the core: FakeNavigator and FakeUpFilter.
They are NOT implementations of the core's classes, only the smallest thing a test can drive the loop with.

The fakes are the Rust runtime's (crates/navette-runtime src/testing/fakes.rs, bound in navette._core._rt), so
the Python and the Rust tests drive the same fake robot. The classes here are thin Python subclasses of the
bound ones: a test can subclass them (and call super().__init__) and monkeypatch their instances as before.
"""
from navette._core import _rt
from navette._core._rt import G, box, camera_rotation, pinhole_rays  # noqa: F401


class ManualClock(_rt.ManualClock):
    """A clock tests move by hand: clock.t += dt, or clock.sleep(dt)."""

    def __init__(self, *args, **kwargs):  # the state is made by the Rust __new__
        pass


class FakeWorld(_rt.FakeWorld):
    """The truth: pose of the base, walls; the world's clock (time.monotonic, or a ManualClock: instant
    tests). Rust: navette_runtime::testing::fakes::FakeWorld."""

    def __init__(self, *args, **kwargs):
        pass


class FakeBase(_rt.FakeBase):
    """Base contract: unicycle model, velocity applied at once; dead-man; start delay; scripted faults."""

    def __init__(self, *args, **kwargs):
        pass


class FakeCamera(_rt.FakeCamera):
    """Camera contract: ideal pinhole pitched down, floor mask of the flat floor up to the walls."""

    def __init__(self, *args, **kwargs):
        pass


class FakeImu(_rt.FakeImu):
    """Imu contract: still head, specific force g along 'up', gyro = the base's yaw rate about 'up'."""

    def __init__(self, *args, **kwargs):
        pass


class FakeRobot:
    """Robot contract: FakeCamera + FakeImu + FakeBase on one FakeWorld."""

    head = None

    def __init__(self, world, pitch_down_deg=20.0, **camera_kw):
        self.world = world
        self.camera = FakeCamera(world, pitch_down_deg=pitch_down_deg, **camera_kw)
        self.imu = FakeImu(world, pitch_down_deg)
        self.base = FakeBase(world)
        self.stop = None  # the controller's STOP, once the loop gave it (a test's stop button)

    def on_stop(self, stop):
        self.stop = stop

    def meta(self):
        return {"fake": True}

    def close(self):
        pass


# ------------------------------------------------------------------ test doubles of the core's classes

FakeNavOut = _rt.FakeNavOut


class FakeNavigator(_rt.FakeNavigator):
    """TEST DOUBLE of navette.Navigator (same step / observe signature). Drives straight at `v` and stops when
    the scan's free distance within +-10 deg is under stop_m. Records every call."""

    def __init__(self, *args, **kwargs):
        pass


class FakeUpFilter(_rt.FakeUpFilter):
    """TEST DOUBLE of navette.UpFilter (same update signature): 'up' is the direction of the accelerometer,
    unfiltered. Right for a still IMU only."""

    def __init__(self, *args, **kwargs):
        pass
