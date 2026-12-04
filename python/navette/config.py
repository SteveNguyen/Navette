"""Robot config: one TOML file per robot (robots/<name>.toml) -> typed parameters.

Every robot parameter the runtime uses comes from this file; none has a default in the code, so a missing or
misspelled key is an error at load time, not a silent fallback. The `[adapter]` table is the adapter's own
(link type, model and calibration files...): it is passed to the adapter as a dict, with the entries named in
`adapter.paths` resolved against the config file's folder.

    cfg = load("robots/reachy_poussah.toml")
    navette.SafetyParams(**cfg.safety_params())
"""
# Parsed and checked by the Rust runtime (crates/navette-runtime src/config.rs, navette._core._rt), with the
# same messages. The sections are frozen value classes with the dataclasses' fields, equality, repr and
# pickling; Config.replace(section, **values) and Config.as_dict() as before.
from navette._core._rt import (BEHAVIOURS, RELOC_METHODS, SLAM_OFF, Behaviour, CameraCfg,  # noqa: F401
                               Config, ControllerCfg, Explore, Footprint, Page, Perception, RobotCfg, Safety,
                               Slam, Teleop, load)
from navette._core._rt import config_Glance as Glance  # noqa: F401
