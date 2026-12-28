"""V8.9 A. Keep the original shot geometry and the matching restored detail."""
import cv2
import numpy as np


FACE_PROMPT = (
    "1987 Chinese stage documentary, faithful portrait of the same performer, "
    "clean shaven chin and upper lip, original expression, gaze and lip shape, "
    "natural eyelids, fine eyebrow and hair strands, realistic age lines and matte skin texture, stage lighting"
)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _ramp(value, low, high):
    t = (value - low) / (high - low)
    t = t.clip(0, 1) if hasattr(t, "clip") else min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def shot_weights(detections):
    """Use the widest skin-validated face. Missing detections do not imply a wide shot."""
    widths = np.asarray([
        max((float(d["bbox"][2] - d["bbox"][0]) for d in dets
             if float(d.get("score", 0)) >= 0.40), default=0)
        for dets in detections
    ], dtype=np.float32)
    valid = np.flatnonzero(widths > 0)
    if not valid.size:
        return np.zeros_like(widths)
    # Use nearest valid observations on both sides, including leading/trailing gaps.
    idx = np.arange(len(widths))
    pos = np.searchsorted(valid, idx)
    left, right = valid[np.maximum(pos - 1, 0)], valid[np.minimum(pos, valid.size - 1)]
    filled = widths[np.where(idx - left <= right - idx, left, right)]
    a = np.pad(filled, 2, mode="edge")
    typical = np.median(np.lib.stride_tricks.sliding_window_view(a, 5), axis=-1)
    return 1 - _ramp(typical, 20, 32)


def face_gain(width):
    """Use the same soft crossover for source masks and restored heads."""
    return _ramp(width, 22, 32)


def close_weights(widths):
    """Use local widths, including the track context, to avoid chunk-wide mode flips."""
    w = np.asarray(widths, dtype=np.float32)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("Expected a finite face width for each aligned crop")
    if not w.size:
        return w
    # Suppress single-frame box jitter. Use the same dissolve on a zoom in either direction.
    med = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(w, 2, mode="edge"), 5), axis=-1)
    mix = _ramp(med, 68.0, 82.0)
    return np.convolve(np.pad(mix, 2, mode="edge"), [1, 2, 3, 2, 1], mode="valid") / 9


def close_first_track(widths, render):
    """Render only the required ranges. Blend aligned crops at the same instant."""
    weights = close_weights(widths)
    result = [None] * len(weights)
    for close, needed in ((False, weights < 1), (True, weights > 0)):
        active = np.flatnonzero(needed)
        if not active.size:
            continue
        # Keep three frames for temporal HYPIR on each side of the overlap.
        for run in np.split(active, np.flatnonzero(np.diff(active) > 7) + 1):
            lo, hi = max(0, int(run[0]) - 3), min(len(weights), int(run[-1]) + 4)
            frames = render(lo, hi, close)
            if len(frames) != hi - lo:
                raise ValueError("Incomplete face track")
            for i in run:
                new = frames[i - lo]
                result[i] = (new if result[i] is None else
                             cv2.addWeighted(result[i], 1.0 - weights[i], new, weights[i], 0))
    return result


def dat_gain(wide):
    # DAT is expensive. Its contribution goes to zero before we skip inference.
    return _ramp(wide, 0.15, 0.70)


def transition(frame, first=6640, span=25):
    # The previous clip ends during a zoom. Ramp adjustments, never mix frames.
    return float(_ramp(frame, first, first + span))


def _structure_rejection(y, y0, green, ai_green, blur, maximum):
    """Operate on scalar planes, shared by OpenCV and the CUDA compositor."""
    # Favor corroborated texture. On solid robes, adding detail alone cannot
    # trigger a correction without a low-frequency mismatch to the tape.
    mismatch = blur(abs(blur(y - y0, 1.6)), 3)
    a, b = y0 - blur(y0, 2.5), y - blur(y, 2.5)
    ea = (blur(a * a, 3) + 4) ** 0.5
    eb = (blur(b * b, 3) + 4) ** 0.5
    agreement = _ramp(blur(a * b, 3) / (ea * eb), 0.12, 0.76)
    hf_excess = _ramp(eb - ea, 1.5, 9)
    interior_bad = _ramp(mismatch, 9, 27) * (1 - 0.72 * agreement)
    interior_uncorr = (1 - agreement) * _ramp(mismatch, 4, 19) * _ramp(ea, 2, 6)

    # Wide-stage bloom mostly spreads out into the green curtain. Allow only
    # a much narrower correction on the performer side of the same boundary.
    curt = _ramp(green, 6, 56)
    body_reach_out = _ramp(blur(1 - curt, 11), 0.03, 0.32)
    curt_reach_in = _ramp(blur(curt, 4), 0.08, 0.45)
    veil_zone = maximum(body_reach_out * _ramp(curt, 0.08, 0.42),
                        0.85 * body_reach_out * curt_reach_in)
    zone_reject = veil_zone * (0.62 + 0.38 * maximum(hf_excess, 1 - agreement))
    # Equal-brightness color smears can correlate well in luma. A large loss
    # of curtain green inside the same collar still identifies displaced cloth.
    zone_reject = maximum(zone_reject, veil_zone * _ramp(green - ai_green, 15, 65))
    reject = maximum(zone_reject, maximum(interior_bad, interior_uncorr))
    return reject, (a - b).clip(-10, 10) * _ramp(abs(a), 2, 10)


def preserve_structure_v3(restored, source, wide, face_protect_mask=None):
    """Preserve close shots exactly and constrain unsupported wide-shot outlines.

    Both HWC NumPy bytes and NCHW CUDA float32 frames are BGR in [0, 255].
    The latter stay on device through the subsequent grain, clarity and LUT.
    """
    if wide <= 1e-4:
        return restored
    cpu = isinstance(restored, np.ndarray)
    if cpu:
        h, w = restored.shape[:2]
        ref = cv2.resize(source, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        ai = restored.astype(np.float32)
        y, y0 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (ai, ref))
        green = ref[..., 1] - np.maximum(ref[..., 2], 0.92 * ref[..., 0])
        ai_green = ai[..., 1] - np.maximum(ai[..., 2], 0.92 * ai[..., 0])
        reject, detail = _structure_rejection(y, y0, green, ai_green, _blur, np.maximum)
    else:
        import torch
        import torch.nn.functional as F
        from v89_runtime import _gpu_blur
        ai = restored
        ref = F.interpolate(source, ai.shape[-2:], mode="bicubic", align_corners=False).clamp_(0, 255)
        y, y0 = (x[:, 0:1] * 0.114 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.299 for x in (ai, ref))
        green = ref[:, 1:2] - torch.maximum(ref[:, 2:3], 0.92 * ref[:, 0:1])
        ai_green = ai[:, 1:2] - torch.maximum(ai[:, 2:3], 0.92 * ai[:, 0:1])
        reject, detail = _structure_rejection(y, y0, green, ai_green, _gpu_blur, torch.maximum)
    reject = wide * reject
    if face_protect_mask is not None:
        reject *= 1 - face_protect_mask
    # Increase edge luminance proportionally so saturated robes stay saturated.
    gain = (0.24 * detail * reject / (y + (y0 - y) * reject + 8)).clip(-0.06, 0.06)
    if cpu:
        reject, gain = reject[..., None], gain[..., None]
    result = ((ai + (ref - ai) * reject) * (1 + gain)).clip(0, 255)
    return result.round().astype(np.uint8) if cpu else result


def preprocess_face(anc, fw):
    """Damped Richardson–Lucy on the input luminance. The anchor stays unmodified."""
    strength = _ramp(55.0 - fw, 0.0, 18.0)
    if strength <= 0:
        return anc
    sigma = float(np.clip(105.0 / max(fw, 26), 1.6, 3.2))
    lab = cv2.cvtColor(anc, cv2.COLOR_BGR2LAB)
    observed = lab[..., 0].astype(np.float32)
    gate = np.clip((observed - 24) / 32, 0, 1) * np.clip((232 - observed) / 32, 0, 1)
    estimate = observed.copy()
    for _ in range(4):
        ratio = observed / np.maximum(_blur(estimate, sigma), 1.0)
        correction = estimate * (_blur(ratio, sigma) - 1)
        estimate += np.clip(correction, -14, 14) * gate
        np.clip(estimate, 0, 255, out=estimate)
    lab[..., 0] = np.rint(observed + strength * (estimate - observed)).astype(np.uint8)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # Avoid round-trip chroma changes where the highlight/shadow guard is closed.
    np.copyto(result, anc, where=(lab[..., 0] == observed)[..., None])
    return result


def _five(points):
    return np.stack([points[36:42].mean(0), points[42:48].mean(0),
                     points[30], points[48], points[54]])


def alignment_error(points, ffhq_dst):
    """Maximum deviation in pixels on the 512px FFHQ plane."""
    if points is None or np.shape(points) != (68, 2) or not np.isfinite(points).all():
        return float("inf")
    return float(np.linalg.norm(_five(points) - ffhq_dst, axis=1).max())


def _anatomy(p, ffhq_dst):
    if alignment_error(p, ffhq_dst) > 35:
        return None
    centers = _five(p)
    iod = np.linalg.norm(centers[0] - centers[1])
    mouth_error = np.linalg.norm(centers[3:5].mean(0) - ffhq_dst[3:5].mean(0))
    if not 92 <= iod <= 162 or mouth_error > 35:
        return None

    def distance(a, b):
        return float(np.linalg.norm(p[a] - p[b]))

    left, right, mouth = distance(36, 39), distance(42, 45), distance(48, 54)
    if min(left, right) < 32 or min(left, right) < 0.65 * max(left, right) or mouth < 62:
        return None
    el = (distance(37, 41) + distance(38, 40)) / (2 * left)
    er = (distance(43, 47) + distance(44, 46)) / (2 * right)
    mar = (distance(51, 57) + distance(62, 66)) / (2 * mouth)
    if not (0.06 <= el <= 0.46 and 0.06 <= er <= 0.46 and abs(el - er) <= 0.15
            and 0 <= mar <= 1.15):
        return None
    return mar, el, er


def expression_metrics(p_a, p_r, ffhq_dst, fw):
    """Return calibrated mouth/eye discrepancies and the two observed EARs."""
    original, restored = _anatomy(p_a, ffhq_dst), _anatomy(p_r, ffhq_dst)
    if original is None or restored is None:
        return 0.0, 0.0, 0.0, 0.0
    ma, el, er = original
    mr, rl, rr = restored
    reliability = float(_ramp(fw, 40, 70))
    collapse = ma > 0.25 and mr < ma - 0.065
    mouth_weight = 0.55 + 0.45 * reliability if collapse else reliability
    return abs(ma - mr) * mouth_weight, max(abs(el - rl), abs(er - rr)) * reliability, el, er


def _blur_scales(x, sigmas, use_cuda):
    """Run large separable filters on the GPU without a device transfer per pass."""
    if use_cuda:
        import torch
        from v89_runtime import _gpu_blur
        if torch.cuda.is_available():
            t = torch.from_numpy(x).cuda().permute(2, 0, 1).unsqueeze(0)
            filters = torch.cat([_gpu_blur(t, sigma) for sigma in sigmas], dim=0)
            return filters.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return [_blur(x, sigma) for sigma in sigmas]


def _inner_corr(rest, anc, fw, use_cuda):
    # Low-pass first to ignore synthetic pore texture below the observed scale.
    s = float(np.clip(160.0 / max(22, fw), 1.8, 5.5))
    pair = np.stack([cv2.cvtColor(im[150:410, 140:372], cv2.COLOR_BGR2GRAY)
                     for im in (rest, anc)], axis=2).astype(np.float32)
    filtered = _blur(pair, s)
    band = filtered - _blur_scales(filtered, (18.0,), use_cuda)[0]
    band -= band.mean(axis=(0, 1))
    x, y = band[..., 0], band[..., 1]
    denom = np.sqrt(np.sum(x*x) * np.sum(y*y))
    if denom < 1e-6:
        return float(np.allclose(x, y, atol=0.01))
    return float(np.clip(np.sum(x*y) / denom, -1, 1))


def _eye_guard(fused, anc, landmarks):
    """Reject only new, pale highlights in a previously dark eye region."""
    boxes = [(166, 222, 220, 258), (292, 222, 346, 258)]
    if landmarks is not None:
        boxes = []
        for points in (landmarks[36:42], landmarks[42:48]):
            x, y, w, h = cv2.boundingRect(points.astype(np.float32))
            boxes.append((max(0, x-5), max(0, y-9), min(512, x+w+5), min(512, y+h+9)))
    for x0, y0, x1, y1 in boxes:
        if x0 >= x1 or y0 >= y1:
            continue
        dst, src = fused[y0:y1, x0:x1], anc[y0:y1, x0:x1]
        original = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        l, a, b = cv2.split(cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32))
        unexpected = ((original < 135) & (l - original > 24) & (l > 145)
                      & (np.hypot(a - 128, b - 128) < 16))
        if unexpected.any():
            alpha = (0.65 * _blur(unexpected.astype(np.float32), 2.5) * unexpected)[..., None]
            dst[:] = np.rint(dst + alpha * (src.astype(np.float32) - dst)).astype(np.uint8)
    return fused


def fuse_face(rest, anc, fw, mar_diff, ear_diff, landmarks=None, *, use_cuda=False, close_mix=1.0):
    """Penalize expression loss once, after landmark validation and before paste."""
    corr = _inner_corr(rest, anc, fw, use_cuda)
    expr = np.clip(2.5 * max(0, mar_diff - 0.05) + 1.8 * max(0, ear_diff - 0.04), 0, 0.55)
    drift = np.clip((0.8 - corr) / 0.22, 0, 0.45)
    # Restore V8.5's 18% coarse / 5% fine source contribution on medium faces.
    medium = 1.0 - close_mix
    macro = min(0.72, 0.08 + 0.10 * medium + 0.35 * expr + 0.25 * drift)
    detail = min(0.45, 0.05 * medium + 0.35 * expr + 0.25 * drift)
    # By linearity, filtering the signed difference needs one blur instead of two.
    delta = anc.astype(np.float32) - rest
    coarse = _blur_scales(delta, (24.0 - 6.0 * medium,), use_cuda)[0]
    mixed = rest + np.float32(macro) * coarse + np.float32(detail) * (delta - coarse)
    fused = np.rint(np.clip(mixed, 0, 255)).astype(np.uint8)
    return _eye_guard(fused, anc, landmarks), corr


def occlusion_mask(anc, fused, *, use_cuda=False):
    """Return a soft 2-D paste mask, with explicit exclusions for original cloth."""
    lab = cv2.cvtColor(anc, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta = cv2.cvtColor(fused, cv2.COLOR_BGR2LAB).astype(np.float32) - lab
    broad, fine = _blur_scales(delta, (18.0, 6.5), use_cuda)

    def difference(x):
        l, a, b = cv2.split(x)
        dark, blue, green = np.maximum(l, 0), 1.65 * np.maximum(b, 0), 1.45 * np.maximum(a, 0)
        white = np.maximum(-l - 14, 0) * (0.45 + 1.35 * np.clip((b - 4) / 10, 0, 1))
        return np.sqrt(dark*dark + blue*blue + green*green + white*white)

    opened = cv2.morphologyEx(difference(fine), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    diff = np.maximum(difference(broad), opened)
    guard = _blur(np.exp(-0.5 * (np.maximum(0, diff - 30) / 14) ** 2), 9)
    l, a, b = cv2.split(lab)
    navy = (anc[..., 0].astype(np.float32) > anc[..., 2].astype(np.float32) + 4) & (l < 145) & (b < 126)
    white = ((l > 200) & (abs(a - 128) < 8) & (abs(b - 128) < 10)
             & (np.arange(anc.shape[0])[:, None] > 240))
    cloth = _blur((navy | white).astype(np.float32), 3.5)
    return np.clip(guard * (1 - cloth), 0, 1)


def despill(comp, mf, fw1280, bbox):
    """Reconstruct the curtain immediately outside the head, before pasting hair.

    Operate in the neighborhood of an inclusive (x0,y0,x1,y1) head box. Broad
    normalized filtering samples only the unobstructed curtain beyond the halo.
    """
    x0, y0, x1, y1 = bbox
    cr = int(np.clip(round(fw1280 * 0.145), 8, 38))
    pad = 3 * cr
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    bottom, right = min(comp.shape[0], y1 + pad + 1), min(comp.shape[1], x1 + pad + 1)
    if bottom - top < 8 or right - left < 8:
        return
    patch = comp[top:bottom, left:right]
    ap = mf[top:bottom, left:right]
    head = ap > 0.35
    if not np.any(head):
        return
    dist = cv2.distanceTransform((~head).astype(np.uint8), cv2.DIST_L2, 5)
    y_bot = y1 + 1 - max(2, int(0.1 * (y1 - y0 + 1)))
    collar = (dist <= cr) & (ap < 0.55) & (np.arange(top, bottom)[:, None] < y_bot)
    pixels = np.clip(patch, 0, 255).astype(np.float32, copy=False)
    blue, green, red = cv2.split(pixels)
    l, a, b = cv2.split(cv2.cvtColor(pixels.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32))
    pure = (a < 98) & (green > red + 38) & (dist >= 0.65 * cr)
    if pure.sum() < 40 or not collar.any():
        return

    # Large vertical support follows the direction of the pleats. Reduce the
    # resolution of numerator and denominator together before broad filtering.
    samples = np.concatenate((pixels, np.ones_like(ap, dtype=np.float32)[..., None]), axis=2)
    samples *= pure[..., None]
    h, w = ap.shape
    size = (max(1, w // 3), max(1, h // 3))
    small = cv2.resize(samples, size, interpolation=cv2.INTER_AREA)
    smoothed = cv2.GaussianBlur(small, (0, 0), 0.85 * cr * size[0] / w,
                                sigmaY=1.65 * cr * size[1] / h)
    estimate = cv2.resize(smoothed, (w, h), interpolation=cv2.INTER_LINEAR)
    support = estimate[..., 3]
    curtain = estimate[..., :3] / np.maximum(support[..., None], 1e-5)
    cl, ca, _ = cv2.split(cv2.cvtColor(np.clip(curtain, 0, 255).astype(np.uint8),
                                      cv2.COLOR_BGR2LAB).astype(np.float32))
    warmth = ((a > 136) & (b > 138)) | (red > green + 10)
    dark = pixels.max(axis=2) < 95
    silver = (np.ptp(pixels, axis=2) < 18) & (green > 90)
    navy = (blue > green + 8) & (green < 130)
    white = (pixels.min(axis=2) > 165) & (abs(green - red) < 22)
    variance = cv2.blur(l * l, (7, 7)) - cv2.blur(l, (7, 7)) ** 2
    prop = (variance > 24**2) & (a > 116) & (dist > 4)
    safe = collar & ~(warmth | dark | silver | navy | white | prop)
    halo = _ramp(a - ca, 3, 19) * (0.72 + 0.28 * _ramp(abs(l - cl), 3, 22))
    amount = halo * _ramp(support, 0.04, 0.23) * (1 - _ramp(dist, 0.72 * cr, cr))
    amount *= safe
    corrected = pixels + (curtain - pixels) * amount[..., None]
    np.copyto(patch, corrected, where=safe[..., None], casting="unsafe")
