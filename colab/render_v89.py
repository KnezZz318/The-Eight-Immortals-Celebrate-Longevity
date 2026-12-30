"""Continue A from chunk_083 in a separate V8.9 directory after Cells 1–3."""
import argparse
from collections import deque
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

# A notebook can run this file via runpy without adding colab/ to sys.path.
_spec = importlib.util.spec_from_file_location("render_v85", Path(__file__).with_name("render_v85.py"))
v85 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v85)

FIRST_NEW = 83  # Zero-based filenames. chunk_083 starts at frame 6640.
PREVIEWS = (83, 89, 94, 98)
HARD_AUDIT = (140, 165, 218, 290, 292)
CHUNKS = f"chunks_{v85.CHUNK_SIZE}"
STAGE = Path("/content/stage_v89")
BLOCK_SIZE = 1024 * 1024
INVALID_MEDIA = (subprocess.CalledProcessError, RuntimeError, ValueError, KeyError, TypeError, csv.Error)


def run_dir(close_first=False):
    # Old notebooks pass no flag. Never mix their 512-only renders with close-first.
    name = v85.run_dir("A").name + ("_close" if close_first else "")
    return v85.OUT / "runs_v89" / name


def stage_dir(close_first=False):
    return STAGE.with_name(STAGE.name + "_close") if close_first else STAGE


def master_path(close_first=False):
    return run_dir(close_first) / "八仙庆寿 · 无字画面母版_V89.mp4"


def audio_path(close_first=False):
    return run_dir(close_first) / "八仙庆寿 · 原声观看版_V89.mp4"


def _drive(fn, *args, **kwargs):
    """Retry transient mount errors. Never interpret an I/O failure as corrupt media."""
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as exc:
            if attempt == 2:
                raise
            print(f"[V8.9] Drive 读写异常，稍后重试 {attempt + 1}/2 · {exc}", flush=True)
            time.sleep(2 ** attempt)


def _pair(root, index):
    stem = f"chunk_{index:03d}"
    return root / (stem + ".mp4"), root / "id_logs" / (stem + ".csv")


def _validate_pair(video, log, index):
    start = index * v85.CHUNK_SIZE
    stop = min(start + v85.CHUNK_SIZE, v85.FRAMES)
    if not 0 <= start < stop:
        raise ValueError(f"分段编号越界 {index}")
    video.stat()
    log.stat()
    streams = v85._streams(video)
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise RuntimeError(f"视频轨道异常 {video}")
    v = streams[0]
    if (int(v["nb_read_packets"]), v["width"], v["height"], v["r_frame_rate"]) != (
            stop - start, 1280, 960, "25/1"):
        raise RuntimeError(f"分段帧数、尺寸或帧率异常 {video}")
    # Wide shots may legitimately have just the CSV header.
    with log.open(encoding="utf-8-sig", newline="") as fh:
        rows = csv.reader(fh, strict=True)
        header = next(rows, [])
        if header[:3] != ["tag", "frame", "track_id"] or len(header) != 10:
            raise RuntimeError(f"日志表头异常 {log}")
        for row in rows:
            if (len(row) != len(header) or row[0] != f"chunk{index:03d}"
                    or not row[1].isdigit() or not start <= int(row[1]) < stop):
                raise RuntimeError(f"日志第 {rows.line_num} 行异常 {log}")


def _sha256(path, sink=None):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(BLOCK_SIZE), b""):
            digest.update(block)
            if sink is not None:
                sink.write(block)
    return digest.hexdigest()


def _stat_or_none(path):
    try:
        return path.stat()
    except FileNotFoundError:
        return None


def _matches(src, dest, entry):
    a, b = src.stat(), _stat_or_none(dest)
    if b is not None and b.st_size != a.st_size:
        raise RuntimeError(f"受保护的前缀与 V8.5 大小不一致，已停止，未覆盖 {dest}")
    if not isinstance(entry, dict) or len(str(entry.get("sha256", ""))) != 64:
        return False
    return (b is not None and a.st_size == b.st_size == entry.get("size")
            and a.st_mtime_ns == entry.get("source_mtime_ns")
            and b.st_mtime_ns == entry.get("mtime_ns"))


def _copy_once(src, dest):
    """Publish only byte-identical copies. Leave any conflicting file untouched."""
    original, existing = src.stat(), _stat_or_none(dest)
    if existing is not None:
        if existing.st_size != original.st_size or (digest := _sha256(src)) != _sha256(dest):
            raise RuntimeError(f"受保护的前缀与 V8.5 不一致，已停止，未覆盖 {dest}")
    else:
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with tmp.open("wb") as fh:
            digest = _sha256(src, sink=fh)
        if tmp.stat().st_size != original.st_size or _sha256(tmp) != digest:
            raise RuntimeError(f"复制校验失败，请在 Drive 同步后重试 {dest}")
        if _stat_or_none(dest) is not None:
            raise RuntimeError(f"发现另一进程写入，未覆盖 {dest}")
        tmp.replace(dest)
    current = src.stat()
    if current.st_mtime_ns != original.st_mtime_ns or current.st_size != original.st_size:
        raise RuntimeError(f"校验过程中原文件发生变化，请确认同步后重试 {src}")
    return {"size": original.st_size, "sha256": digest, "source_mtime_ns": original.st_mtime_ns,
            "mtime_ns": dest.stat().st_mtime_ns}


def _read_manifest(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def _write_manifest(path, data):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _seed_prefix(reverify_prefix=False, *, close_first=False):
    src = v85.run_dir("A") / CHUNKS
    dst = run_dir(close_first) / CHUNKS
    _drive((dst / "id_logs").mkdir, parents=True, exist_ok=True)
    path = dst / ".prefix_manifest.json"
    cache = _drive(_read_manifest, path)
    for i in range(FIRST_NEW):
        inputs = _pair(src, i)
        outputs = _pair(dst, i)
        keys = [out.relative_to(dst).as_posix() for out in outputs]
        if reverify_prefix or not all(_drive(_matches, a, b, cache.get(key))
                                      for a, b, key in zip(inputs, outputs, keys)):
            _drive(_validate_pair, *inputs, i)
            for a, b, key in zip(inputs, outputs, keys):
                cache[key] = _drive(_copy_once, a, b)
            _drive(_write_manifest, path, cache)
        if (i + 1) % 10 == 0 or i + 1 == FIRST_NEW:
            print(f"[V8.9] 已核对 V8.5 前缀 {i + 1}/{FIRST_NEW}", flush=True)


def build_command(preview_indices=None, *, close_first=False):
    cmd = v85.build_command("full", "A", protect_first=FIRST_NEW)
    cmd[cmd.index("--chunks-dir") + 1] = str(run_dir(close_first) / CHUNKS)
    cmd[cmd.index("--stage-dir") + 1] = str(stage_dir(close_first))
    cmd[cmd.index("--out-master") + 1] = str(master_path(close_first))
    cmd.append("--v89")
    if close_first:
        cmd.append("--close-first")
    if preview_indices is not None:
        if not preview_indices or not set(preview_indices).issubset(PREVIEWS + HARD_AUDIT):
            raise ValueError(f"试片必须选自 {PREVIEWS} 或 {HARD_AUDIT}")
        cmd += ["--preview-chunks", *map(str, preview_indices)]
    return cmd


def _validate_audio(path):
    v85._validate(path, with_sound=True)
    codec = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=codec_name", "-of", "csv=p=0", path,
    ], text=True).strip()
    if codec != "aac":
        raise RuntimeError(f"观看版音轨不是 AAC · {path}")


def validate_outputs(close_first=False):
    _drive(v85._validate, master_path(close_first), with_sound=False)
    _drive(_validate_audio, audio_path(close_first))


def _add_original_audio(close_first=False):
    master, output = master_path(close_first), audio_path(close_first)
    _drive(v85._validate, master, with_sound=False)
    existing = _drive(_stat_or_none, output)
    if existing and existing.st_mtime_ns >= _drive(master.stat).st_mtime_ns:
        try:
            _drive(_validate_audio, output)
            return output
        except INVALID_MEDIA as exc:
            print(f"原声观看版未通过检查，重新封装 · {exc}", flush=True)
    stage = stage_dir(close_first)
    stage.mkdir(parents=True, exist_ok=True)
    tmp = stage / "audio_master.tmp.mp4"
    partial = output.with_suffix(".partial.mp4")
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", master, "-i", v85.SOURCE, "-map", "0:v:0", "-map", "1:a:0",
            "-c", "copy", "-t", f"{v85.FRAMES / 25:.3f}", "-movflags", "+faststart", tmp,
        ], check=True)
        _validate_audio(tmp)
        _drive(shutil.copyfile, tmp, partial)
        if _drive(partial.stat).st_size != tmp.stat().st_size:
            raise RuntimeError(f"观看版上传不完整 · {partial}")
        _drive(_validate_audio, partial)
        _drive(partial.replace, output)
    finally:
        tmp.unlink(missing_ok=True)
    return output


def _preview_pending(i, overwrite=False, *, close_first=False):
    if i < FIRST_NEW or i not in PREVIEWS + HARD_AUDIT:
        raise ValueError(f"禁止改动非试片分段 {i}")
    root = run_dir(close_first) / CHUNKS
    video, log = _pair(root, i)
    candidates = [video, log, video.with_suffix(".copying.mp4"), log.with_suffix(".partial.csv"),
                  video.with_suffix(".mp4.partial"), log.with_suffix(".csv.partial")]
    present = [p for p in candidates if _drive(_stat_or_none, p) is not None]
    if not present:
        return True
    bucket = "quarantine"
    if video in present and log in present:
        try:
            _drive(_validate_pair, video, log, i)
        except INVALID_MEDIA as exc:
            print(f"试片 {i:03d} 未通过检查 · {exc}", flush=True)
        else:
            if not overwrite:
                return False
            bucket = "previous_previews"
    # Keep the old V8.9 files recoverable, including valid previews explicitly replaced.
    archive = root.parent / bucket / f"chunk_{i:03d}_{time.time_ns()}"
    _drive(archive.mkdir, parents=True, exist_ok=True)
    for item in present:
        _drive(item.rename, archive / item.name)
    print(f"已移存原试片 · {archive}", flush=True)
    return True


def _preview_estimate(folder, pending):
    """Estimate remaining render time from this GPU run, never from a previous session."""
    report = folder / "progress.json"
    if not pending or not report.is_file():
        return None
    p = json.loads(report.read_text(encoding="utf-8"))
    if (p.get("last_chunk") != max(pending) or p.get("remaining_in_range") != 0
            or p.get("rendered_this_run") != len(pending) * v85.CHUNK_SIZE):
        return None
    # This is a quick file listing, not the integrity check performed by the full run.
    pairs = {f.stem for f in folder.glob("chunk_*.mp4")} & {
        f.stem for f in (folder / "id_logs").glob("chunk_*.csv")}
    missing = sum(min(v85.CHUNK_SIZE, v85.FRAMES - start)
                  for start in range(FIRST_NEW * v85.CHUNK_SIZE, v85.FRAMES, v85.CHUNK_SIZE)
                  if f"chunk_{start // v85.CHUNK_SIZE:03d}" not in pairs)
    return p["gpu"], missing, missing * p["sec_per_frame"] / 3600


def _check_render_gpu():
    """Mirror Cell 1 for older notebooks. CPU validation does not import torch."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("渲染需要 GPU，请选择 L4 或 A100。已有成片请直接运行 Cell 7 验片。")
    gpu = torch.cuda.get_device_properties(0)
    vram = gpu.total_memory / 1e9
    print(f"[V8.9] {gpu.name} · 总显存 {vram:.1f} GB", flush=True)
    # Conservative floor for this profile, not a guarantee of available memory.
    if vram < 20:
        raise RuntimeError(
            f"{gpu.name} 总显存仅 {vram:.1f} GB，低于 V8.9 的 20 GB 预检线。"
            "T4 容易显存不足，已停止，未改动分段。请选择 L4 或 A100 后运行 Cell 1 → 2 → 3 → 6。"
            "已有成片请直接运行新版 Cell 7 验片。")


def _run_engine(command):
    """Relay child output through the notebook kernel and preserve a bounded error tail."""
    env = dict(os.environ, FACE_MODEL_DIR="/content/weights/buffalo_l", PYTHONUNBUFFERED="1")
    tail = deque(maxlen=60)
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", bufsize=1) as proc:
        try:
            for line in proc.stdout:
                tail.append(line[-2048:])
                print(line, end="", flush=True)
            status = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
    if status:
        detail = "".join(tail).strip() or "子进程没有输出，请检查运行时日志。"
        raise RuntimeError(f"[V8.9] 渲染引擎退出（退出码 {status}）。末尾日志如下。\n{detail}")


def run(preview=False, overwrite_preview=False, hard_audit=False, reverify_prefix=False, *, close_first=False):
    _check_render_gpu()
    if not v85.SOURCE.is_file() or not v85.OUT.is_dir():
        raise RuntimeError("未找到本地素材或 Drive 输出目录。新运行时请先运行 Cell 1–3。")
    folder = run_dir(close_first) / CHUNKS
    preview = preview or hard_audit or overwrite_preview
    mode = "仅试片，完成后停止" if preview else "全片渲染 / 续跑"
    profile = "近景优先" if close_first else "原版全 512"
    print(f"[V8.9] {mode} · A 组 · {profile} · {folder.parent}", flush=True)
    if preview:
        indices = HARD_AUDIT if hard_audit else PREVIEWS
        pending = [i for i in indices if _preview_pending(i, overwrite_preview, close_first=close_first)]
        if pending:
            _run_engine(build_command(pending, close_first=close_first))
        for i in indices:
            video, log = _pair(folder, i)
            _drive(_validate_pair, video, log, i)
            print("已验证试片", video, flush=True)
        print("试片已完成。上面的 ETA 只计算试片。", flush=True)
        try:
            estimate = _drive(_preview_estimate, folder, pending)
            if estimate:
                gpu, frames, hours = estimate
                print(f"按本次 {gpu} 的 {len(pending)} 段试片估算，整片约剩 {frames:,} 帧，"
                      f"还需 {hours:.1f} 小时。试片计时含模型预热，估算不含断线、重连或封装。"
                      "正式渲染后请看全片 ETA。", flush=True)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"暂时无法估时，已验证的试片可继续使用。{exc}", flush=True)
        return

    _seed_prefix(reverify_prefix, close_first=close_first)
    print("[V8.9] 保留 000–082，从 083 起仅复用本版已完成的分段。", flush=True)
    _run_engine(build_command(close_first=close_first))
    print("无声画面母版", master_path(close_first), flush=True)
    print("原声观看版", _add_original_audio(close_first), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="从 chunk_083 开始渲染或续跑 V8.9 全片。")
    parser.add_argument("--validate-only", action="store_true", help="只验收已有两份成片，无需 GPU 或模型。")
    parser.add_argument("--close-first", action="store_true", help="近景优先，使用独立的 _close 目录。")
    parser.add_argument("--preview", action="store_true", help="仅渲染 083、089、094、098，全片复用试片。")
    parser.add_argument("--hard-audit", action="store_true", help="仅试跑 140、165、218、290、292。")
    parser.add_argument("--overwrite-preview", action="store_true", help="备份并重做本组 V8.9 试片。")
    parser.add_argument("--reverify-prefix", action="store_true", help="重新逐字节校验 V8.5 前 83 段。")
    args = vars(parser.parse_args(argv))
    if args.pop("validate_only"):
        if any(args[k] for k in ("preview", "hard_audit", "overwrite_preview", "reverify_prefix")):
            parser.error("--validate-only 只能与 --close-first 搭配。")
        validate_outputs(args["close_first"])
        print("V8.9 无声母版和原声观看版通过校验", run_dir(args["close_first"]))
        return
    run(**args)


if __name__ == "__main__":
    main()
