# Multi-run map fusion: options and references

Status 2026-11-28: decision notes, nothing implemented yet beyond the evidence-voted goto prior
(`runtime.slam_shadow.prior_layers`).

## Problem

Each run relocalises in the saved map (XFeat landmarks + PnP, then a scan fit: 0.1-0.3 m, a few degrees) and at
its save its submaps are appended at the run's placement T. Two errors stack up:

- the placement of the run (one rigid T for the whole run);
- the drift inside the run (odometry; the front end's loop closures only correct it within the run).

So every run adds a slightly shifted copy of the walls: the saved map gets thicker and noisier with every run, and
the file grows without bound (robot 1, 2026-11-28: 649 images, 177 submaps, 44 MB after a few runs).

## Main finding of the literature

Log-odds (Bayesian) occupancy fusion assumes known poses. With 0.1-0.3 m pose error, pose error dominates the
floor scans' noise: fusing bakes it into the map, confidently. Mature multi-session systems all do the same:

1. register each new submap (not only the run) against the old map: inter-session constraints;
2. optimise the poses (the old map fixed, or jointly);
3. render the grid from the corrected submaps (a later correction also improves old data);
4. stay bounded by replacing / trimming submaps of an already covered area (the map grows with area, not time).

Accounting for pose uncertainty in the fusion (sampling, covariance blur) makes the map honest (wider where
unsure), not sharper.

## Options

| | What | Accuracy | Complexity / CPU | Memory |
|---|---|---|---|---|
| A | Stack submaps at the run's T (current) | worse with every run | trivial | unbounded |
| B | One persistent fused grid (capped hit / miss counts), each submap scan-registered before fusing; skip bad fits | sharpens if registration is right; a bad fit is permanent, no re-render | low | bounded by area |
| C | Anchored multi-session graph: fit every new submap to the overlapping old ones, optimise the new run with the old map fixed; trimmer keeps the K best / newest submaps per area; grid rendered by evidence voting | best practical; fixes in-run drift; old map frozen until replaced | medium (fits + one optimisation at save) | bounded by the trimmer |
| D | Full lifelong graph, information-theoretic node removal (old sessions refined too) | best on paper | high; validated on lidar | bounded, best per byte |
| E | Frozen map (pure localisation) | never improves | lowest | constant |

Recommended: C (decided 2026-11-28: offline measurement first). Doors / moved furniture: a capped per-cell count in
each kept submap (B's mechanism inside C), or drop outdated submaps (DPG-SLAM, slam_toolbox).

Plan:
1. Offline: replay recorded runs into a copy of the map, with and without per-submap registration; measure wall
   thickness and how far submaps disagree.
2. Registration + optimisation at save (SLAM worker; timed on the CM4).
3. Trimmer: K submaps per area by fit quality and recency (bounded size and save time).
4. Page: draw the evidence-voted grid instead of every submap's points.

## Offline results (2026-11-28, robot 1 home map)

Base map: 124 submaps (runs of 2026-11-22 with the older relocalisation, and 2026-11-28 15:38); recent runs
2026-11-28 21:28 and 22:00 (PnP + scan fit + full-look averaging), 53 submaps.

- The two recent runs agree with each other to 5.0 cm median (9.4 cm mean) as placed. The noise is the base map:
  its walls are a 0.3-0.5 m cloud (worst in the living room).
- Registering windows of 1-7 submaps to that map: the fit uncertainty never gets under 0.13-0.22 m (smeared
  reference); accepted or not, the runs' agreement does not improve (5.0-5.5 cm). The corrections are smooth
  along a run (one rose to 0.32 m mid-run): real in-run drift, for later, against a clean reference.
- Trimming: the recent runs' walls cover every base submap's walls (within 0.4 m). Base dropped: obstacle cells
  8122 -> 3890, obstacle cells per voted wall cell 4.57 -> 2.78 (thinner walls), voted walls 1779 -> 1398, seen
  cells -17% (mostly floor smeared outside the walls). The trimmer is the big gain; registration second.

Leave-one-out scan fits (run 22:00's windows against base + run 21:28, stacked vs trimmed): accepted 6 -> 8 of
26, sigma_xy median 0.175 -> 0.160 m, corrections 0.18 -> 0.14 m, smoother along the run. Trimming does not hurt.

## Implemented (2026-11-29): the trimmer at save

`runtime.slam_shadow.trim`, called by each save (`SlamShadow._trimmed`): a saved submap goes when at least
TRIM_FRAC (0.7) of its wall points lie within TRIM_WALL_M (0.4 m) of this run's confirmed walls; the previous run's
submaps are kept (K = 2 runs). Images are all kept. Each submap carries its run (`SavedMap.sub_runs`, saved as
`sub_run`; "" for maps from before, never protected). The first trimming of a home copies its file to
`<home>.before-trim.npz`. Next: registration of a run's windows with a pose graph, image trimming (file size).

## References

- Hess, Kohler, Rapp, Andor, "Real-Time Loop Closure in 2D LIDAR SLAM", ICRA 2016 (Cartographer).
  https://research.google/pubs/real-time-loop-closure-in-2d-lidar-slam/
- Cartographer ROS docs, multi-trajectory and pure localisation (`pure_localization_trimmer`).
  https://google-cartographer-ros.readthedocs.io/en/latest/going_further.html
- Cartographer `OverlappingSubmapsTrimmer2D` (fresh_submaps_count, min_covered_area, min_added_submaps_count).
  https://docs.ros.org/en/melodic/api/cartographer/html/overlapping__submaps__trimmer__2d_8h_source.html
- Macenski, Jambrecic, "SLAM Toolbox: SLAM for the dynamic world", JOSS 2021 (lifelong mode, node removal).
  https://joss.theoj.org/papers/10.21105/joss.02783.pdf
- Kretzschmar, Stachniss, "Information-Theoretic Compression of Pose Graphs for Laser-Based SLAM", IJRR 2012.
  https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/kretzschmar12ijrr.pdf
- Kretzschmar, Grisetti, Stachniss, "Lifelong Map Learning for Graph-based SLAM in Static Environments", KI 2010.
- Johannsson, Kaess, Fallon, Leonard, "Temporally Scalable Visual SLAM using a Reduced Pose Graph", ICRA 2013.
  https://www.cs.cmu.edu/~kaess/pub/Johannsson13icra.html
- Walcott-Bryant, Kaess, Johannsson, Leonard, "Dynamic Pose Graph SLAM: Long-term Mapping in Low Dynamic
  Environments", IROS 2012. https://people.csail.mit.edu/kaess/pub/WalcottBryant12iros.pdf
- Campos et al., "ORB-SLAM3", T-RO 2021 (Atlas multi-map merging). https://arxiv.org/abs/2007.11898
- Labbé, Michaud, "RTAB-Map as an open-source lidar and visual SLAM library", JFR 2019 (memory management).
  https://doi.org/10.1002/rob.21831
- Biber, Duckett, "Dynamic Maps for Long-Term Operation of Mobile Service Robots", RSS 2005.
- Tipaldi, Meyer-Delius, Burgard, "Lifelong localization in changing environments", IJRR 2013.
  https://doi.org/10.1177/0278364913502830
- Saarinen et al., "Independent Markov Chain Occupancy Grid Maps", IROS 2012; "3D Normal Distributions Transform
  Occupancy Maps", IJRR 2013.
- Reijgwart et al., "Voxgraph: Globally Consistent, Volumetric Mapping using SDF Submaps", RA-L 2020.
  https://arxiv.org/abs/1910.04021
- Krajník et al., "FreMEn: Frequency Map Enhancement for Long-Term Mobile Robot Autonomy", T-RO 2017.
- Birk, Carpin, "Merging Occupancy Grid Maps From Multiple Robots", Proc. IEEE 2006.
- Occupancy mapping under pose uncertainty: survey arXiv 2202.09631; covariance blur arXiv 1304.1098.
