"""Build a local, non-publishing V8.9 handoff from an explicit allowlist."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import render_v89 as runner

INPUT = Path("baxian_colab_input")
OUTPUT = Path("baxian_colab_output_v80")
PROFILE = "flashvsr4x_hypir512"
PATCHES = [(336, 350), (3118, 3118), (19644, 19644), (21866, 21866), (23269, 23286)]
TOTAL = runner.v85.FRAMES
STEP = runner.v85.CHUNK_SIZE
N = (TOTAL + STEP - 1) // STEP


def pair(index, close=False):
    old = index < runner.FIRST_NEW
    folder = OUTPUT / ("runs_v85" if old else "runs_v89")
    folder /= PROFILE + ("_close" if close and not old else "")
    return runner._pair(folder / runner.CHUNKS, index)


def inputs(root):
    yield INPUT / runner.v85.SOURCE.name
    yield INPUT / "baxian_T4_bright_faithful.cube"
    yield INPUT / "八仙庆寿_P15_顶部品红条候选时码.csv"
    manifest = INPUT / "patches" / "manifest.json"
    yield manifest
    data = json.loads((root / manifest).read_text(encoding="utf-8-sig"))
    if sorted((p["start"], p["end"]) for p in data) != PATCHES:
        raise ValueError("Unexpected patch ranges")
    for p in data:
        lo, hi = p["start"], p["end"]
        name = f"patch_{lo:05d}_{hi:05d}.yuv"
        if p["file"] != name:
            raise ValueError("Unexpected patch name")
        path = manifest.parent / name
        if (root / path).stat().st_size != (hi - lo + 1) * 640 * 480 * 3 // 2:
            raise ValueError(f"Wrong length: {path}")
        yield path


def digest(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Empty or missing: {path}")
    return {"bytes": path.stat().st_size, "sha256": runner._sha256(path)}


def allowed(root, last, close):
    if type(last) is not int or not runner.FIRST_NEW - 1 <= last < N or type(close) is not bool:
        raise ValueError("Expected last chunk 82–321 and a boolean profile flag")
    yield from inputs(root)
    for index in range(last + 1):
        yield from pair(index, close)


def verify(folder):
    report = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    root = folder / "MyDrive"
    if report["format"] != 1 or root.is_symlink():
        raise ValueError("Unknown format or linked root")
    expected = report["files"]
    seen = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlink in handoff: {path}")
        if path.is_file():
            seen.add(path.relative_to(root).as_posix())
    paths = list(allowed(root, report["last"], report["close_first"]))
    if seen != set(expected) or seen != {p.as_posix() for p in paths}:
        raise ValueError("Incomplete archive or extra files")
    for path in paths:
        if digest(root / path) != expected[path.as_posix()]:
            raise ValueError(f"Checksum mismatch: {path}")
    return report


def pack(root, dest, last, close=False):
    # Keep raw recordings, face logs and model caches out of the public index.
    paths = list(allowed(root, last, close))
    if any(not (root / p).resolve().is_relative_to(root.resolve()) for p in paths):
        raise ValueError("Input points outside the selected Drive root")
    for rel in paths:
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    dest.mkdir(parents=True, exist_ok=False)
    private = dest / "restricted"
    local = private / "MyDrive"
    files = {}
    for rel in paths:
        source, target = root / rel, local / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        files[rel.as_posix()] = digest(source)
        shutil.copyfile(source, target)
    rows = []
    for i in range(last + 1):
        video, log = pair(i, close)
        runner._validate_pair(local / video, local / log, i)
        meta = files[video.as_posix()]
        rows.append([i, i * STEP, min(TOTAL, (i+1)*STEP)-1, meta["bytes"], meta["sha256"]])
        if (i+1) % 20 == 0:
            print(f"Verified through {i:03d}", flush=True)
    report = dict(format=1, last=last, close_first=close, files=files)
    (private / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    verify(private)
    public = dest / "index"
    public.mkdir()
    with (public / "chunks.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["chunk", "first_frame", "last_frame", "bytes", "sha256"])
        out.writerows(rows)
    profile = "close-first" if close else "standard"
    (public / "README.md").write_text(
        "---\npretty_name: Baxian Qingshou restoration index\n"
        "language:\n- zh\ntags:\n- video-restoration\n- cultural-heritage\n"
        "configs:\n- config_name: default\n  data_files:\n  - split: train\n    path: chunks.csv\n---\n\n"
        f"# Baxian Qingshou · V8.9 · {profile}\n\n"
        f"1987 年北京单弦群曲《八仙庆寿》修复分段索引。共 {last + 1} 行，"
        f"覆盖帧 0–{rows[-1][2]}。用于核对文件、定位镜头和复核版本。"
        "表中只有文件元数据，无法单独恢复渲染。train 是数据集读取器使用的表名。\n\n"
        f"The P15 timeline uses 25 fps, 1280 × 960. This export covers 000–{last:03d}. "
        "Chunks 000–082 use V8.5 A. Any later chunks use the V8.9 profile named above. "
        "Restored textures may be inaccurate, especially on distant faces.\n\n"
        "## Reading chunks.csv\n\n"
        "- Write the zero-based chunk number with three digits to locate chunk_NNN.mp4.\n"
        "- first_frame and last_frame are inclusive. Divide by 25 for seconds.\n"
        "- bytes and sha256 refer to the silent MP4, before concatenation or audio muxing.\n\n"
        "## Access and rights\n\n"
        "This index includes no recordings, weights or face logs. No permission to redistribute "
        "the underlying performance or third-party materials is implied by the code license. "
        "[Project and access notes](https://github.com/KnezZz318/The-Eight-Immortals-Celebrate-Longevity/blob/main/docs/HANDOFF.md).\n",
        encoding="utf-8")
    print("Verified. Review index/ before sharing. Keep restricted/ private.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("pack")
    build.add_argument("--drive", type=Path, required=True)
    build.add_argument("--dest", type=Path, required=True)
    build.add_argument("--last", type=int, required=True)
    build.add_argument("--close-first", action="store_true")
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.drive, args.dest, args.last, args.close_first)
    else:
        report = verify(args.directory)
        print(f"SHA-256 OK. Last chunk {report['last']:03d}, close_first={report['close_first']}")
