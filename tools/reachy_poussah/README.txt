Navette on this robot (Reachy Mini on the Poussah base)
======================================================

Start (base switched on, sitting on its back rest, the Mini on it):

    ~/navette/run_nav.sh             explore in the "home" map
    ~/navette/run_nav.sh my_home     another map (a new name starts a new map)
    RECORD=all ~/navette/run_nav.sh  save every camera frame (~1.4 GB/h, to replay the run); by default
                                     only keyframes are saved (~0.1 GB/h)

Then open http://reachy-mini.local:8090 on a phone or laptop and press START.
Nothing moves before START. STOP on the page stops the robot.

Stop the program (the map is saved):  Ctrl-C in its terminal, or  ~/navette/stop_nav.sh

The base:
    ~/navette/base.sh check          print its state (tilt on the rest: ~14 deg)
    ~/navette/base.sh restart        restart it over Bluetooth (sitting only; Navette must not run)
run_nav.sh checks the base first and restarts it once if its tilt is wrong (a known IMU fault:
the page then says START refused "not on its back rest", tilt around -45 deg).

Files:
    ~/navette/runs/<date-time>/      one folder per run (camera frames, logs): copy them off, then delete
    ~/navette/maps/<name>.npz        the maps
    ~/navette/run.log                the last run's console output
Below 1 GB free on the disk, runs stop recording camera frames (df -h /).
