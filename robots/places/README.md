# Place recognition vocabulary

`orb_vocab_k1000.npz`: 1000 binary ORB words (navette.slam.places.Vocabulary), k-means on 351,781 ORB
descriptors of the 805 images of the floor_seg project's Infinigen pilot set (`data/synth/infinigen_v1`:
synthetic Infinigen Indoors renders through the Reachy Mini lens, 2026-11-22). No image of a real home went into
it. Rebuild:

    uv run --project navette --extra reachy-poussah python -m navette.slam.places \
        --out navette/robots/places/orb_vocab_k1000.npz <floor_seg>/data/synth/infinigen_v1

Offline, on 4 recorded runs, it relocalises as well as a vocabulary learned from the runs' own home images.
