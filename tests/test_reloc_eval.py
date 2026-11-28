"""The relocalisation benchmark's scoring (navette.slam.reloc_eval.summary); its relocalisation is georeloc's."""
import math

from navette.slam.reloc_eval import summary


def test_summary_counts_right_wrong_none_and_false():
    looks = [
        [((0.3, 4.0), 0.5), (None, 0.4)],         # right, nothing placed without the near images
        [((0.5, 2.0), 0.7), ((0.8, 3.0), 0.6)],   # right; placed near the truth from farther images: not false
        [((1.4, 2.0), 0.9), ((2.5, 1.0), 0.9)],   # wrong (too far); false
        [((0.2, 30.0), 0.2), (None, 0.2)],        # wrong (heading)
        [(None, 1.0), (None, 1.0)],               # not placed
    ]
    s = summary(looks)
    assert (s["looks"], s["right"], s["wrong"], s["none"], s["false"]) == (5, 2, 2, 1, 1)
    assert math.isclose(s["median_m"], 0.4) and math.isclose(s["median_deg"], 3.0)
    assert math.isclose(s["time_s"], 0.7)
