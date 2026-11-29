"""Print the Poussah base's board status over Bluetooth (firmware 'ps': setup, IMU, charger registers:
battery mV/mA, input, VSYS, charge state, faults). No motion. Navette must not be running (one BLE client).
argv: robot_toml [command, default ps; e.g. pg charger registers, pG charger reset]"""
import sys
import time

from navette import config
from navette.robots.reachy_poussah.poussah_link import BleTransport

cfg = config.load(sys.argv[1])
lines = []
t = BleTransport(name=cfg.adapter["ble_name"], log=lambda m: None)
t.on_line = lambda _t, line: lines.append(line)
t.open()
t.write_line(sys.argv[2] if len(sys.argv) > 2 else "ps")
time.sleep(4)
t.close()
for ln in lines:
    if not ln.startswith(("[nav]", "[diag]")):
        print(ln)
diag = [ln for ln in lines if ln.startswith("[diag]")]
if diag:
    print(diag[-1])
