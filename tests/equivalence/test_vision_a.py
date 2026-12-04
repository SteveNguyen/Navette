"""navette-vision against cv2 5.1 (aarch64 wheels: macOS and Linux) on synthetic images.

Every call here is bit-exact except JPEG, whose tolerances are the ones recorded in
crates/navette-vision/DIFFERENCES.md. Synthetic data only: noise, blur, gradients, shapes, textures.
"""

import platform
import string

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
V = pytest.importorskip("navette._core")._vision

if platform.machine().lower() not in ("arm64", "aarch64"):
    pytest.skip("the ports follow the aarch64 HAL chain (KleidiCV, carotene)", allow_module_level=True)

# The reference is cv2 5.1. cv2 5.0 (the Reachy Mini's robot environment) has another linear resize in its
# HAL chain (up to 3 grey levels apart) and another font for putText (Hershey strokes, not Rubik); the rest
# (area / nearest / linear_exact resize, ORB, FAST, matchers, dilate, distance, drawing) is the same.
CV51 = tuple(int(x) for x in cv2.__version__.split(".")[:2]) >= (5, 1)


# cv2 5.0 linear resize (another HAL chain), grey levels: 4 measured on the CM4 (2026-12-04);
# test_resize_is_bit_exact prints the max (run with -s)
LINEAR_CV50_MAX = 4
_worst = [0]


def assert_resized(got, want, interp, msg=""):
    if CV51 or interp != "linear":
        np.testing.assert_array_equal(got, want, err_msg=msg)
    else:
        d = int(np.abs(got.astype(int) - want.astype(int)).max())
        _worst[0] = max(_worst[0], d)
        assert d <= LINEAR_CV50_MAX, msg


def noise(rng, h, w):
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


def blurred(rng, h, w):
    return cv2.GaussianBlur(noise(rng, h, w), (0, 0), 2.5)


def gradient(rng, h, w):
    y, x = np.mgrid[0:h, 0:w]
    a, b = rng.uniform(-2, 2, 2)
    return np.clip(128 + a * (x - w / 2) + b * (y - h / 2), 0, 255).astype(np.uint8)


def shapes(rng, h, w):
    img = np.full((h, w), int(rng.integers(0, 256)), np.uint8)
    for _ in range(40):
        c = int(rng.integers(0, 256))
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.integers(0, 2):
            cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(5, max(6, w // 3))), y0 + int(rng.integers(5, max(6, h // 3)))), c, -1)
        else:
            cv2.circle(img, (x0, y0), int(rng.integers(3, max(4, min(h, w) // 6))), c, -1)
    return img


def texture(rng, h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    f = rng.uniform(0.05, 0.4, 4)
    v = 64 * (np.sin(f[0] * x + f[1] * y) + np.sin(f[2] * x - f[3] * y)) + 128 + rng.normal(0, 8, (h, w))
    return np.clip(v, 0, 255).astype(np.uint8)


KINDS = [noise, blurred, gradient, shapes, texture]


def image(seed, h=240, w=320):
    rng = np.random.default_rng(seed)
    return KINDS[seed % len(KINDS)](rng, h, w)


def colour(seed, h, w):
    return np.dstack([image(seed + 100 * k, h, w) for k in range(3)])


INTERP = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST,
          "linear_exact": cv2.INTER_LINEAR_EXACT}


@pytest.mark.parametrize("interp", list(INTERP))
def test_resize_is_bit_exact(interp):
    rng = np.random.default_rng(7)
    for t in range(120):
        cn = (1, 3, 4)[t % 3]
        sh, sw = int(rng.integers(20, 120)), int(rng.integers(20, 200))
        dw = max(1, int(round(sw * rng.uniform(0.15, 2.5))))
        dh = max(1, int(round(sh * rng.uniform(0.15, 2.5))))
        img = np.ascontiguousarray(np.dstack([image(t + k, sh, sw) for k in range(cn)]).squeeze())
        a = cv2.resize(img, (dw, dh), interpolation=INTERP[interp])
        assert_resized(V.resize_u8(img, dw, dh, interp).reshape(a.shape), a, interp, f"{sw}x{sh}->{dw}x{dh} cn{cn}")
    if not CV51 and interp == "linear":
        print(f"\nlinear resize vs cv2 {cv2.__version__}: max {_worst[0]} grey levels")


@pytest.mark.parametrize("size", [((180, 320), (160, 320)), ((240, 320), (120, 160)), ((360, 640), (180, 320)),
                                  ((480, 640), (360, 640)), ((24, 30), (96, 120)), ((24, 30), (48, 60))])
def test_resize_app_sizes(size):
    (sh, sw), (dh, dw) = size
    for seed in range(5):
        for img in (image(seed, sh, sw), colour(seed, sh, sw)):
            for interp in INTERP:
                a = cv2.resize(img, (dw, dh), interpolation=INTERP[interp])
                assert_resized(V.resize_u8(img, dw, dh, interp).reshape(a.shape), a, interp)


def cv_orb(img, **kw):
    kp, d = cv2.ORB_create(**kw).detectAndCompute(img, None)
    pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    det = np.array([[k.response, k.angle, k.octave, k.size] for k in kp], np.float32).reshape(-1, 4)
    return pts, (d if d is not None else np.zeros((0, 32), np.uint8)), det


@pytest.mark.parametrize("params", [dict(nfeatures=500, scaleFactor=1.2, nlevels=8, fastThreshold=10), dict()])
def test_orb_is_bit_exact(params):
    for seed in range(20):
        img = image(seed)
        pa, da, ea = cv_orb(img, **params)
        pb, db, eb = V.orb_detect(img, params.get("nfeatures", 500), params.get("scaleFactor", 1.2),
                                  params.get("nlevels", 8), params.get("fastThreshold", 20))
        np.testing.assert_array_equal(pb, pa)
        np.testing.assert_array_equal(db.reshape(da.shape), da)
        np.testing.assert_array_equal(eb, ea)


def test_fast_and_blur_are_bit_exact():
    k = cv2.getGaussianKernel(7, 2, ktype=cv2.CV_32F)
    for seed in range(10):
        img = image(seed)
        kp = cv2.FastFeatureDetector_create(10, True).detect(img)
        ref = np.array([[p.pt[0], p.pt[1], p.response] for p in kp], np.float32).reshape(-1, 3)
        np.testing.assert_array_equal(V.fast(img, 10), ref)
        blur = cv2.sepFilter2D(img, -1, k, k, borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(V.gaussian_blur7(img).reshape(blur.shape), blur)


def test_matchers_are_bit_exact_with_ties():
    rng = np.random.default_rng(5)
    for t in range(100):
        nq, nt = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        q = rng.integers(0, 256, (nq, 32), dtype=np.uint8)
        tr = rng.integers(0, 256, (nt, 32), dtype=np.uint8)
        if nt > 3:
            tr[1] = tr[2] = tr[3]
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        assert [tuple(r) for r in V.bf_match(q, tr)] == [(m.queryIdx, m.trainIdx, m.distance) for m in bf.match(q, tr)]
        ref = [[(m.queryIdx, m.trainIdx, m.distance) for m in ms] for ms in bf.knnMatch(q, tr, k=2)]
        assert [[tuple(r) for r in ms] for ms in V.knn_match2(q, tr)] == ref


def test_dilate_and_distance_are_bit_exact():
    rng = np.random.default_rng(6)
    for t in range(60):
        h, w = int(rng.integers(1, 80)), int(rng.integers(1, 80))
        x = rng.standard_normal((h, w)).astype(np.float32)
        np.testing.assert_array_equal(V.dilate_f32(x, 5), cv2.dilate(x, np.ones((5, 5), np.uint8)))
        occ = (rng.random((h, w)) >= [0.0, 0.01, 0.2, 0.7][t % 4]).astype(np.uint8) * 255
        np.testing.assert_array_equal(V.distance_l2_5(occ), cv2.distanceTransform(occ, cv2.DIST_L2, 5))


def test_jpeg_within_documented_tolerance():
    rng = np.random.default_rng(8)
    for t in range(20):
        h, w = int(rng.integers(16, 200)), int(rng.integers(16, 300))
        img = cv2.GaussianBlur(colour(t, h, w), (5, 5), 2)
        q = int(rng.choice([60, 75, 90]))
        ok, ref = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        mine = np.frombuffer(V.jpeg_encode(img, q), np.uint8)
        assert len(mine) <= 1.25 * len(ref)  # Huffman/header choices: measured up to +18%
        err_ref = np.abs(cv2.imdecode(ref, 1).astype(int) - img).mean()
        err_mine = np.abs(cv2.imdecode(mine, 1).astype(int) - img).mean()
        assert err_mine <= err_ref + 0.1  # measured median -0.001, max +0.06 grey levels
        a = cv2.imdecode(ref, cv2.IMREAD_GRAYSCALE)
        b = V.jpeg_decode_gray(ref.tobytes()).reshape(a.shape)
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 1  # IDCT rounding: measured max 1


def test_drawing_is_bit_exact():
    rng = np.random.default_rng(3)
    for t in range(300):
        h, w = int(rng.integers(20, 160)), int(rng.integers(20, 160))
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        aa = bool(t % 2)
        lt = cv2.LINE_AA if aa else cv2.LINE_8

        def p():
            return int(rng.integers(-40, w + 40)), int(rng.integers(-40, h + 40))

        th = int(rng.choice([1, 2, 3, 5]))
        a = img.copy(); c, r, tc = p(), int(rng.integers(0, 50)), int(rng.choice([-1, 1, 2, 3]))
        cv2.circle(a, c, r, col, tc, lt)
        np.testing.assert_array_equal(V.circle(img, c, r, col, tc, aa), a)
        a = img.copy(); p0, p1 = p(), p()
        cv2.line(a, p0, p1, col, th, lt)
        np.testing.assert_array_equal(V.line(img, p0, p1, col, th, aa), a)
        pts = np.array([p() for _ in range(int(rng.integers(2, 7)))], np.int32)
        a = img.copy(); cv2.polylines(a, [pts], bool(t % 3 == 0), col, th, lt)
        np.testing.assert_array_equal(V.polylines(img, pts, bool(t % 3 == 0), col, th, aa), a)
        b = np.full_like(img, col)
        al = float(rng.uniform(0, 1))
        np.testing.assert_array_equal(V.add_weighted(img, al, b, 1.0, 0.0), cv2.addWeighted(img, al, b, 1.0, 0))
        m = (rng.random((h, w)) > 0.5).astype(np.uint8)
        a = img.copy(); cv2.copyTo(b, m, a)
        np.testing.assert_array_equal(V.copy_to(b, m, img), a)


@pytest.mark.skipif(not CV51, reason=f"putText's font is cv2 5.1's (Rubik), here cv2 {cv2.__version__}")
def test_text_is_bit_exact():
    rng = np.random.default_rng(4)
    chars = list(string.ascii_letters + string.digits + string.punctuation + "    ")
    samples = ["state v 0.25 w +0.10 (req 0.30 -0.05)", "fi ff fl AV To Ty", ""]
    samples += ["".join(rng.choice(chars, int(rng.integers(1, 40)))) for _ in range(200)]
    for i, s in enumerate(samples):
        sc = [0.45, 0.5, 0.6, 1.1][i % 4]
        th = [1, 3][i % 2]
        assert tuple(V.get_text_size(s, sc, th)) == cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, th), s
        img = rng.integers(0, 256, (60, 320, 3), dtype=np.uint8)
        org = (int(rng.integers(-20, 200)), int(rng.integers(0, 70)))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        a = img.copy()
        cv2.putText(a, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)
        np.testing.assert_array_equal(V.put_text(img, s, org, sc, col, th, True), a, err_msg=s)
