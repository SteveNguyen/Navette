#!/bin/sh
# The Poussah base over Bluetooth:  base.sh check  (its state)  |  base.sh restart  (reboot it; sitting only)
NAV=/home/pollen/navette
if pgrep -f "navette.runtime --robo[t]" >/dev/null; then
    echo "Navette is running and holds the base's Bluetooth link: stop it first (~/navette/stop_nav.sh)."
    exit 1
fi
case "$1" in
    check) exec env PYTHONPATH=$NAV/pylib /venvs/apps_venv/bin/python "$NAV/base_restart.py" \
               "$NAV/robot/reachy_poussah.toml" --check 2>/dev/null ;;
    restart) exec env PYTHONPATH=$NAV/pylib /venvs/apps_venv/bin/python "$NAV/base_restart.py" \
               "$NAV/robot/reachy_poussah.toml" 2>/dev/null ;;
    *) echo "usage: base.sh check | restart"; exit 2 ;;
esac
