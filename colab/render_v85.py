"""Run a V8.5 Colab stage with the assets prepared by Cells 1–3."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
ZERG = PROJECT / "Gemini_校勘与画面" / "画面_Zerg竞赛"
ENGINE = ZERG / "cinema_sota" / "v80_megacook_a100_titan.py"
INPUT = Path("/content/local_input")
SOURCE = INPUT / "176699367-1-160.mp4"
OUT = Path("/content/drive/MyDrive/baxian_colab_output_v80")
FACES = {"A": "hypir512", "B": "svfr", "C": "svfr_hypir", "D": "svfr_bidir"}
CHUNK_SIZE = 80
FRAMES = 25701


def run_dir(choice):
    return OUT / "runs_v85" / ("flashvsr4x_" + FACES[choice])


def master_path(choice):
    return run_dir(choice) / "八仙庆寿 · 无字画面母版_V85.mp4"


def build_command(mode, choice="A", protect_first=0):
    args = [
        sys.executable, "-u", ENGINE, "--mode", mode,
        "--p15", SOURCE, "--patch-dir", INPUT / "patches",
        "--magenta-csv", INPUT / "八仙庆寿_P15_顶部品红条候选时码.csv",
        "--lut", INPUT / "baxian_T4_bright_faithful.cube",
        "--ref-dir", ZERG / "_performer_refs",
        "--dat-weight", "/content/weights/4xNomos8kDAT.safetensors",
        "--flashvsr-repo", "/content/FlashVSR_plus",
        "--flashvsr-model-dir", "/content/weights/FlashVSR-v1.1",
        "--hypir-repo", "/content/HYPIR",
        "--base-sd2", "/content/weights/sd2-1-base",
        "--hypir-weight", "/content/weights/HYPIR_sd2.pth",
        "--svfr-repo", "/content/SVFR",
        "--svd-dir", "/content/weights/svd-xt-1-1",
        "--svfr-weights-dir", "/content/weights/SVFR_weights/face_restoration",
        "--svfr-steps", "25", "--keep-repo", "/content/KEEP",
        "--parsenet-weight", "/content/weights/parsing_parsenet.pth",
        "--rife-dir", "/content/Practical-RIFE",
    ]
    if mode == "showdown":
        args += ["--pilot-out", OUT / "showdown_v85"]
    else:
        args += ["--body-engine", "flashvsr4x", "--face-engine", FACES[choice]]
        if mode == "pilot":
            args += ["--pilot-out", run_dir(choice) / "pilot"]
        elif mode == "full":
            args += ["--chunks-dir", run_dir(choice) / f"chunks_{CHUNK_SIZE}",
                     "--stage-dir", "/content/stage", "--out-master", master_path(choice),
                     "--chunk-size", str(CHUNK_SIZE), "--protect-first", str(protect_first)]
        else:
            raise ValueError(mode)
    return list(map(str, args))


def _streams(path):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_packets", "-show_entries",
        "stream=codec_type,nb_read_packets,duration,r_frame_rate,width,height",
        "-of", "json", path,
    ], text=True)
    return json.loads(result)["streams"]


def _validate(path, with_sound):
    streams = _streams(path)
    expected = ["video", "audio"] if with_sound else ["video"]
    if [s["codec_type"] for s in streams] != expected:
        raise RuntimeError(f"音视频轨道异常 {path}")
    video = streams[0]
    if (int(video["nb_read_packets"]), video["width"], video["height"], video["r_frame_rate"]) != (
            FRAMES, 1280, 960, "25/1"):
        raise RuntimeError(f"全片帧数、尺寸或帧率异常 {path}")
    if with_sound and abs(float(streams[1]["duration"]) - FRAMES / 25) > 0.10:
        raise RuntimeError(f"声画时长不匹配 {path}")


def add_original_audio(master):
    """Keep the silent master intact. The source AAC starts at time zero."""
    _validate(master, with_sound=False)
    output = master.with_name("八仙庆寿 · 原声观看版_V85.mp4")
    temp = output.with_suffix(".partial.mp4")
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", master, "-i", SOURCE, "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-t", f"{FRAMES / 25:.3f}", "-movflags", "+faststart", temp,
    ], check=True)
    _validate(temp, with_sound=True)
    temp.replace(output)
    return output


def run(mode, choice="A", protect_first=0):
    if not SOURCE.is_file() or not OUT.is_dir():
        raise RuntimeError("未找到本地素材或 Drive 输出目录。新运行时请先运行 Cell 1–3。")
    if mode == "full":
        print(f"直接渲染全片 · {choice} 组 · {FACES[choice]} · {run_dir(choice)}", flush=True)
    env = dict(os.environ, FACE_MODEL_DIR="/content/weights/buffalo_l", PYTHONUNBUFFERED="1")
    subprocess.run(build_command(mode, choice, protect_first), env=env, check=True)
    if mode == "full":
        master = master_path(choice)
        print("无声画面母版", master, flush=True)
        print("原声观看版", add_original_audio(master), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render or resume a full V8.5 film after Cells 1–3.")
    parser.add_argument("choice", choices=FACES, nargs="?", default="A")
    parser.add_argument("--protect-first", type=int, default=0,
                        help="Protect the first N chunks from re-rendering even if Drive reads fail.")
    args = parser.parse_args()
    run("full", args.choice, args.protect_first)
