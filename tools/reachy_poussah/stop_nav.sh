#!/bin/sh
# Stop a running Navette cleanly (as Ctrl-C: the robot stops, the map is saved). SIGTERM, which Navette handles
# like Ctrl-C: a Navette started in the background (nohup ... &) ignores SIGINT.
if pkill -TERM -f "navette.runtime --robo[t]"; then
    echo "Stopping Navette (saving the map)..."
    while pgrep -f "navette.runtime --robo[t]" >/dev/null; do sleep 1; done
    echo "Stopped."
else
    echo "Navette is not running."
fi
