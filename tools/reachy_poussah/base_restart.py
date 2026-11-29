"""Restart the Poussah base over Bluetooth (its firmware's N<id>: store the id, reboot), e.g. when its IMU is in
fault: the page shows START refused "not on its back rest" with a tilt far from 10-15 deg while it sits on its
rest, and the base's [diag] gyro reads exactly 0. The base must be sitting (motors off); navette must not be
running (the base takes one Bluetooth client). Prints the base's tilt and gyro before and after.
argv: robot_toml [--check: only print the base's state] [--id N: the id to give (a base never numbered)]."""
import re
import sys
import time

from navette import config
from navette.robots.reachy_poussah.poussah_link import BleTransport

cfg = config.load(sys.argv[1])
name = cfg.adapter["ble_name"]  # a name prefix: the strongest base whose name starts with it
hello = []


def diag(seconds):
    """[diag] angle and gyro lines of the base for a few seconds (and its [hello]: its id)."""
    lines = []
    t = BleTransport(name=name, log=lambda m: None)
    t.on_line = lambda _t, line: lines.append(line)
    t.open()
    t.write_line("nh")  # ask the base's [hello] (its id, for the restart)
    time.sleep(seconds)
    hello.extend(ln for ln in lines if ln.startswith("[hello]"))
    return t, [ln for ln in lines if ln.startswith("[diag]")]


def show(what, lines):
    for ln in lines[-3:]:
        a = re.search(r"angle_deg=(\S+)", ln)
        g = re.search(r"gyro=(\S+)", ln)
        st = re.search(r"state=(\S+)", ln)
        print(f"{what}: state {st.group(1) if st else '?'}, tilt {a.group(1) if a else '?'} deg, "
              f"gyro {g.group(1) if g else '?'}")


REST = (8.0, 17.0)  # tilt on the back rest (START wants 10 to ~15; a faulty IMU reads ~-45)
FRONT_REST = (-18.0, -8.0)  # tilt on the front rest (START allowed with a warning; still far from ~-45)


def on_rest(lines):
    a = [float(m.group(1)) for m in (re.search(r"angle_deg=(\S+)", ln) for ln in lines[-3:]) if m]
    return bool(a) and any(all(lo <= v <= hi for v in a) for lo, hi in (REST, FRONT_REST))


t, lines = diag(3.0)
show("now" if "--check" in sys.argv else "before", lines)
if "--check" in sys.argv:  # exit code 0: sitting on its rest with a sane tilt; 1: not (or silent)
    t.close()
    sys.exit(0 if on_rest(lines) else 1)
if not lines or any("state=Stopped" not in ln for ln in lines[-3:]):
    t.close()
    raise SystemExit("the base is not Stopped (sitting, motors off), or silent: not restarted")
m = re.search(r"\bid=(\d+)", hello[-1]) if hello else None
if "--id" in sys.argv:  # a base never numbered (id=-1: N rejects it) gets this id, and its name _<id>
    base_id = int(sys.argv[sys.argv.index("--id") + 1])
elif m is None:
    t.close()
    raise SystemExit("no [hello] with the base's id (a base never numbered says id=-1): not restarted; "
                     "give it one with --id <n> (its name becomes <name>_<n>), or power-cycle it")
else:
    base_id = int(m.group(1))  # N<id> keeps it: the base reboots under the same name
print(f"restarting base {name}* (id {base_id}: N{base_id})")
t.write_line(f"N{base_id}")
time.sleep(1.0)
t.close()
time.sleep(8.0)  # boot, IMU calibration, advertising again
t, lines = diag(4.0)
t.close()
show("after", lines)
if on_rest(lines):
    print("OK: the base reads a sane tilt on its rest")
else:
    raise SystemExit("still not a sane tilt on the rest: sit it on its rest, or power-cycle the base (switch)")
