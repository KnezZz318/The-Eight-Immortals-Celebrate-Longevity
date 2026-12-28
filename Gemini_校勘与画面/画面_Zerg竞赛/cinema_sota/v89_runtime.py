"""V8.9 streaming, registration checks, and GPU postprocessing."""
import csv
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def valid_log(path, index, lo, hi):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            expected = ["tag", "frame", "track_id", "fw_608", "arcface_cos_raw", "best_1987_ref",
                        "arcface_cos_1987", "mar_diff", "ear_diff", "blur_struct_corr"]
            if next(rows, []) != expected:
                return False
            return all(len(row) == 10 and row[0] == f"chunk{index:03d}" and lo <= int(row[1]) <= hi
                       and row[2].isdigit() and np.isfinite(float(row[3])) for row in rows)
    except (ValueError, csv.Error):
        return False


@lru_cache(maxsize=48)
def _gaussian(sigma, radius, device, channels):
    k = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    return torch.softmax(-0.5 * (k / sigma).square(), dim=0).expand(channels, 1, 1, -1).contiguous()


def _gpu_blur(x, sigma, radius=None):
    """Separable Gaussian on NCHW, same reflect-101 border as OpenCV."""
    radius = max(1, round(4 * sigma)) if radius is None else radius
    radius = min(radius, min(x.shape[-2:]) - 1)
    channels = x.size(1)
    k = _gaussian(float(sigma), radius, x.device, channels)
    t = F.conv2d(F.pad(x.float(), (radius, radius, 0, 0), mode="reflect"), k, groups=channels)
    return F.conv2d(F.pad(t, (0, 0, radius, radius), mode="reflect"), k.transpose(2, 3), groups=channels)


def _tensor(array, device):
    return torch.as_tensor(array, device=device).permute(2, 0, 1).unsqueeze(0).float()


@torch.no_grad()
def finish_frame(bgr, source, wide, protect, fn, lut):
    import v89_quality as q
    x = _tensor(bgr, lut.device)
    if wide > 1e-4:
        ref = _tensor(source, lut.device)
        mask = torch.as_tensor(protect, device=lut.device)[None, None]
        guided = q.preserve_structure_v3(x, ref, wide, mask)
        x = torch.lerp(x, guided, q.transition(fn)).round().clamp_(0, 255)
    def luma(a):
        return a[:, :1] * 0.114 + a[:, 1:2] * 0.587 + a[:, 2:] * 0.299
    y = luma(x)
    mid = ((y - 18) / 36).clamp(0, 1) * ((242 - y) / 36).clamp(0, 1)
    fine = 0.28 * (x - _gpu_blur(x, 1.05)).clamp(-11, 11)
    fine += 0.14 * (x - _gpu_blur(x, 2.8)).clamp(-9, 9)
    x = (x + (1 - 0.45 * wide) * fine * mid).round().clamp_(0, 255)
    # Preserve the previous grain seed sequence while filtering it on device.
    noise = np.random.default_rng(1987 + fn).normal(size=bgr.shape[:2]).astype(np.float32)
    grain = _gpu_blur(torch.as_tensor(noise, device=x.device)[None, None], 0.55, 1)
    grain /= grain.std(unbiased=False).clamp_min(1e-5)
    y = luma(x)
    curtain = x[:, 1:2] - torch.maximum(x[:, 2:], x[:, :1] * 0.92)
    amp = (y / 55).clamp(0, 1) * ((252 - y) / 45).clamp(0, 1)
    amp *= 1 - 0.55 * ((curtain - 18) / 28).clamp(0, 1)
    x = (x + 1.6 * grain * amp).round().clamp_(0, 255)
    grid = x.flip(1).permute(0, 2, 3, 1).unsqueeze(1) / 127.5 - 1
    rgb = F.grid_sample(lut, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return (rgb[0, :, 0].flip(0).permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()


def wavelet_lock(x, ref, widths, blur):
    """Wavelet decomposition is linear. Filter the residual once, keep Cr/Cb at level 5."""
    low = x - ref
    for i in range(5):
        low = blur(low, 2 ** i)
    level6 = blur(low, 32)
    # Subtracting a common luma correction from RGB leaves chroma unchanged.
    luma = ((level6 - low) * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    w = ((58 - widths) / 10).clamp(0, 1)
    return x - low - luma * (w * w * (3 - 2 * w))[:, None, None, None]


def streaming_windows(frames, lead, count, payload, run):
    """Feed real context. Accumulate only output frames, crossfade fallback windows."""
    result = []
    for offset in range(0, count, payload):
        overlap = min(4, offset)
        first = lead + offset - overlap
        last = lead + min(count, offset + payload)
        left = max(0, first - 8)
        right = min(len(frames), last + 8)
        part = run(frames[left:right], first - left, last - left)
        if len(part) != last - first:
            raise RuntimeError("FlashVSR output length mismatch")
        for i in range(overlap):
            alpha = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / (overlap + 1))
            result[-overlap + i] = cv2.addWeighted(result[-overlap + i], 1 - alpha, part[i], alpha, 0)
        result.extend(part[overlap:])
    return result


def parse_batch(parser, images, batch=16):
    if parser.kind != "parsenet":
        return [parser._parse_seg_512(im)[0] for im in images]
    result = []
    while len(result) < len(images):
        try:
            part = images[len(result):len(result) + batch]
            t = torch.from_numpy(np.stack(part)).cuda().flip(-1).permute(0, 3, 1, 2).float()
            seg = parser.net(t / 127.5 - 1)[0].argmax(1).byte().cpu().numpy()
            result.extend(seg)
            del t
        except torch.cuda.OutOfMemoryError:
            if batch <= 1:
                raise
            batch //= 2
            t = None
        if len(result) < len(images) and batch < 16:
            torch.cuda.empty_cache()
    return result


def interior_fraction(seg):
    inner = seg[96:432, 96:416]
    return float(np.mean((inner >= 1) & (inner <= 13)))


def valid_track(samples, errors):
    return bool(samples and np.median([interior_fraction(s) for s in samples]) >= 0.12
                and np.median(errors) <= 58)


def hidden_behind(box, other_boxes, error):
    if error <= 48:
        return False
    x1, y1, x2, y2 = box
    for a, b, c, d in other_boxes:
        if c - a <= (x2 - x1) * 1.25:
            continue
        inter = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
        if inter >= 0.45 * (x2 - x1) * (y2 - y1):
            return True
    return False


def safe_warp(frame, matrix):
    return cv2.warpAffine(frame, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def valid_pixels(matrix):
    src = np.ones((960, 1280), dtype=np.uint8)
    valid = cv2.warpAffine(src, matrix, (512, 512), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.erode(valid, np.ones((5, 5), np.uint8))


def semantic_head(seg, raw_seg, raw, parser_kind):
    """ParseNet head mask, zero dilation, with collar and sleeve protection."""
    is_parse = parser_kind == "parsenet"
    head = ((seg >= 1) & (seg <= (15 if is_parse else 13)))
    if not is_parse:
        head |= seg >= 17
    head = cv2.morphologyEx(head.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = cv2.GaussianBlur(head.astype(np.float32), (0, 0), 2.6)
    a = cv2.cvtColor(raw, cv2.COLOR_BGR2LAB)[:, :, 1].astype(np.float32)
    alpha *= np.clip((a - 93) / 13, 0, 1)
    cloth = (raw_seg == (18 if is_parse else 16)).astype(np.float32)
    alpha *= 1 - cv2.GaussianBlur(cv2.dilate(cloth, np.ones((7, 7), np.uint8)), (0, 0), 3.5)
    edge = np.minimum(np.arange(512), np.arange(511, -1, -1))
    alpha *= np.clip((np.minimum(edge[:, None], edge[None, :]) - 8) / 14, 0, 1)
    return alpha.clip(0, 1)


def validate_tracks(tracks, frames, parser, fe, scale, affine, ffhq):
    import v89_quality as q
    accepted = []
    for tr in tracks:
        # A sampled non-face must never determine shot size or reach HYPIR.
        indices = np.unique(np.linspace(0, len(tr["fw_608"]) - 1, 3, dtype=int))
        crops = []
        for j in indices:
            m = affine(tr["kps_608"][j] * scale)
            if m is not None and np.isfinite(m).all():
                crops.append(safe_warp(frames[tr["start"] + j], m))
        if not crops:
            continue
        errors = [q.alignment_error(fe.get_landmarks_68_on_512(x), ffhq) for x in crops]
        if valid_track(parse_batch(parser, crops), errors):
            accepted.append(tr)
    return accepted


def accepted_detections(detections, tracks):
    filtered = []
    for i, dets in enumerate(detections):
        boxes = [t["bboxes"][i - t["start"]] for t in tracks if t["start"] <= i <= t["end"]]
        row = []
        for d in dets:
            box = np.asarray(d["bbox"])
            if box[2] - box[0] < 22 or any(np.max(np.abs(box - b)) < 8 for b in boxes):
                row.append(d)
        filtered.append(row)
    return filtered
