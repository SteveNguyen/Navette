#!/bin/sh
# Navette on Reachy Mini + Poussah: explore, with the SLAM shadow (map + relocalisation in the saved home map).
#
#   ~/navette/run_nav.sh            # home map "home"
#   ~/navette/run_nav.sh my_home    # another home map (a new name starts a new map)
#
# Before: the base switched on and sitting on its back rest, the Mini on it.
# Then open http://reachy-mini.local:8090 on a phone or laptop: nothing moves until you press START there.
# STOP on the page stops the robot; Ctrl-C here ends the run (the map is saved on exit).
# Each run is recorded in ~/navette/runs/<date-time>/; the console output also goes to ~/navette/run.log.
# Frames: by default only keyframes (0.5 m / 20 deg apart, ~0.1 GB/h: the disk is small); every frame (~1.4 GB/h,
# needed to replay the run) with:   RECORD=all ~/navette/run_nav.sh
HOME_MAP="${1:-home}"
RECORD="${RECORD:-keyframes}"
NAV=/home/pollen/navette
PY="env PYTHONPATH=$NAV/pylib /venvs/apps_venv/bin/python"
TOML=$NAV/robot/reachy_poussah.toml
cd "$NAV" || exit 1

if pgrep -f "navette.runtime --robo[t]" >/dev/null; then
    echo "Navette is already running (stop it first: Ctrl-C in its terminal, or ~/navette/stop_nav.sh)."
    exit 1
fi
FREE_MB=$(df -m / | awk 'NR == 2 {print $4}')
if [ "$FREE_MB" -lt 1500 ]; then
    echo "WARNING: only ${FREE_MB} MB free on the robot: below 1 GB the run stops recording camera frames."
    echo "         Old runs are in ~/navette/runs/ (copy them off the robot, then delete them)."
fi

# The base's IMU sometimes faults (its tilt then reads ~-45 deg and START is refused "not on its back rest"):
# check it, and restart the base once if needed (it must be sitting, motors off).
echo "Checking the base (Bluetooth, ~10 s)..."
if ! $PY "$NAV/base_restart.py" "$TOML" --check 2>/dev/null; then
    echo "The base's tilt is wrong: restarting the base..."
    $PY "$NAV/base_restart.py" "$TOML" 2>/dev/null || {
        echo "The base is still not OK: sit it on its back rest, or switch it off and on, then run this again."
        exit 1
    }
fi

# The Mini may be asleep (head in the body, motors off): Navette then cannot set its head. Enable the motors and
# wake it up through its daemon (ROBOT MOTION: the head rises).
if curl -s --max-time 5 http://localhost:8000/api/motors/status | grep -q '"disabled"'; then
    echo "Waking the Mini up (its head rises)..."
    curl -s -X POST --max-time 10 http://localhost:8000/api/motors/set_mode/enabled >/dev/null
    curl -s -X POST --max-time 10 http://localhost:8000/api/move/play/wake_up >/dev/null
    sleep 10  # the wake-up motion must be over before Navette sets and checks the head (4 s was too short)
fi

IP=$(hostname -I | awk '{print $1}')
echo "Navette: home map '$HOME_MAP'. Status page: http://$IP:8090 (press START there)."
$PY -u -m navette.runtime --robot "$TOML" --out "$NAV/runs" --behaviour explore --slam --home "$HOME_MAP" --record "$RECORD" 2>&1 \
    | tee "$NAV/run.log"
