"""V8.5 D preset. Source-guided blending for the aligned 512px crops and stage edges."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _reference_index(frames):
    # Score the central face at a scale closer to the tape, so a bright fringe,
    # grain or an adjacent actor cannot win by having the sharpest single pixel.
    gray = np.stack([cv2.resize(cv2.cvtColor(im[96:448, 96:416], cv2.COLOR_BGR2GRAY),
                               (96, 104), interpolation=cv2.INTER_AREA) for im in frames]).astype(np.float32)
    scores = []
    typical = np.median(gray, axis=0)
    for g in gray:
        sm = cv2.GaussianBlur(g, (5, 5), 1.0)
        edges = cv2.magnitude(cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1))
        deviation = np.abs(g - typical).mean()
        scores.append(np.minimum(edges, 100).mean() / (1 + deviation / 30))
    return int(np.argmax(scores))


def _tensor(frames):
    return torch.from_numpy(np.stack(frames)).cuda().permute(0, 3, 1, 2).float()


def _low(x, radius):
    return F.avg_pool2d(x, radius * 2 + 1, stride=1, padding=radius, count_include_pad=False)


@torch.no_grad()
def restore_bidirectional(crops, width, hypir, svfr):
    """Run opposing temporal windows, conditioned on the same original performance."""
    i = _reference_index(crops)
    hyp = hypir.restore_track_512(crops, width)
    forward = svfr.restore_track_512(crops, width, ref_512=hyp[i])
    reverse = svfr.restore_track_512(crops[::-1], width, ref_512=crops[i])[::-1]
    if not (len(forward) == len(reverse) == len(hyp) == len(crops)):
        raise RuntimeError("Incomplete D track")
    result = []
    for j in range(0, len(crops), 4):
        a, h, f, r = (_tensor(seq[j:j+4]) for seq in (crops, hyp, forward, reverse))
        # Disagreement between directions exposes unstable teeth, eyelids and contours.
        # Weight each candidate by its local agreement with the observed low frequencies.
        base = _low(a, 5)
        hl, fl, rl = (_low(x, 5) for x in (h, f, r))
        def confidence(x):
            return torch.exp(-(x - base).abs().mean(1, keepdim=True) / 16)
        wh, wf, wr = confidence(hl), confidence(fl), confidence(rl)
        trust = torch.exp(-_low((f - r).abs().mean(1, keepdim=True), 4) / 22)
        wa = 0.30 + 1.6 * (1 - trust)
        coarse = (wa * base + wh * hl + wf * fl + wr * rl) / (wa + wh + wf + wr)
        fine = 0.60 * (h - hl) + 0.20 * (f - fl) + 0.20 * (r - rl)
        fine_weight = (0.40 + 0.60 * trust) * (0.65 + 0.35 * wh)
        fused = coarse + fine_weight * fine + (1 - fine_weight) * (a - base)
        result.extend(fused.round().clamp_(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
    return result


def protect_expression(rest, source, landmarks, mar, ear):
    """Anchor only a drifting mouth or eye to this frame. No cross-frame pixel averaging."""
    mask = np.zeros(source.shape[:2], np.float32)
    for points, error, tolerance in ((landmarks[48:68], mar, 0.045),
                                     (landmarks[36:42], ear, 0.03), (landmarks[42:48], ear, 0.03)):
        if error <= tolerance:
            continue
        hull = cv2.convexHull(np.round(points).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, float(min(0.85, (error - tolerance) * 5)))
    if not mask.any():
        return rest
    mask = cv2.GaussianBlur(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))),
                            (0, 0), 9)[..., None]
    delta = source.astype(np.float32) - rest.astype(np.float32)
    correction = 0.75 * cv2.GaussianBlur(delta, (0, 0), 3) + 0.25 * delta
    return np.clip(rest + mask * correction, 0, 255).round().astype(np.uint8)


def anchor_contours(body, clean):
    """Constrain broad color/edge changes while retaining FlashVSR fine detail."""
    delta = body.astype(np.float32) - clean.astype(np.float32)
    drift = cv2.GaussianBlur(delta, (0, 0), 3.5)
    weight = np.clip((np.max(np.abs(drift), axis=2) - 6) / 24, 0, 1)
    weight = cv2.GaussianBlur(weight, (0, 0), 3)[..., None]
    return np.clip(body - weight * (0.55 * drift + 0.15 * delta), 0, 255)
