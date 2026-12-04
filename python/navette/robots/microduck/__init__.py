"""Adapter: the Pollen microduck, a small legged robot (config: robots/microduck.toml).

The duck runs no Python. Its daemons publish everything the runtime needs on two Unix sockets, and this
adapter speaks to them: on the duck itself, or from a laptop with the sockets forwarded over ssh (what the
config's paths assume):

    ssh -N -L /tmp/duck-robotd.sock:/run/robotd.sock \\
           -L /tmp/duck-mediad.sock:/run/mediad/media.sock microduck@<duck>

  duck.py    the sockets: JSON lines, subscriptions that reconnect, the duck's clock on this one
  lens.py    viewing rays from the camera intrinsics mediad sends with each mask
  robot.py   camera (mediad's floor masks), head IMU, legs (robot.move), the Robot

The floor model runs on the duck's NPU in mediad (the same model as the Reachy adapter's, `[floor_seg]`), so
the masks arrive ready: Camera.segment only decodes them. Nothing here is imported until open is called.

Running it from a laptop (this repository; nothing moves before START on the page):

    uv sync --extra page
    (the ssh tunnel above, in another terminal)
    uv run python -m navette.runtime --robot robots/microduck.toml --out runs --dry-run   # first: legs not moved
    uv run python -m navette.runtime --robot robots/microduck.toml --out runs

then http://localhost:8090. The legs are refused while another client holds them: switch the pad off and stop
the duck's own navigation (navd) first. A run folder shows the room: keep it off shared storage.

The config's [survey] maps only standing still: at START (and every 0.5 m or 60 deg) the duck stops and sweeps
its head slowly, and frames taken while it walks never go into the map. The head is the adapter's from open to
close (held straight ahead, turned by the survey), in a dry run too: only the legs are dry.
"""


def open(cfg, out_dir, dry_run=False, use_base=True, log=print, **kw):
    """The live robot (navette.interfaces.Robot). See robot.open_robot."""
    from navette.robots.microduck.robot import open_robot

    return open_robot(cfg, out_dir, dry_run=dry_run, use_base=use_base, log=log, **kw)


def open_replay(cfg, run_dir, **kw):
    raise NotImplementedError(
        "the microduck adapter has no replay: it saves no frames (record with `robotctl nav record` on the duck)"
    )
