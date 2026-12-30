"""Restore the supplied P15/R1 audio and attach the candidate to a silent V8.9 master."""
import argparse
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import tempfile

FRAMES, FPS, SR = 25701, 25, 44100
SAMPLES = FRAMES * SR // FPS
MASTER = Path("baxian_colab_output_v80/runs_v89/flashvsr4x_hypir512/八仙庆寿 · 无字画面母版_V89.mp4")
MODULES = ("gpu_restore.py", "learn.py", "engine.py", "driver.py", "excerpts.py")


def version():
    # Keep driver.run's existing directory keys, including resumable 250-step checkpoints.
    return hashlib.sha256(b"".join(Path(__file__).with_name(m).read_bytes() for m in MODULES)).hexdigest()[:10]


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def streams(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", path
    ]))["streams"]


def check_audio(path):
    data = streams(path)
    if len(data) != 1 or data[0]["codec_name"] != "flac":
        raise ValueError(f"需要单条 FLAC 音轨 · {path}")
    a = data[0]
    if (int(a["sample_rate"]), a["channels"], int(a["bits_per_raw_sample"]),
            int(a["duration_ts"]) * Fraction(a["time_base"]) * SR) != (SR, 2, 24, SAMPLES):
        raise ValueError(f"音频应为 44.1 kHz、双声道、24 位，每声道 {SAMPLES} 个采样 · {path}")


def check_picture(path, sound=False):
    data = streams(path)
    if [s["codec_type"] for s in data] != (["video", "audio"] if sound else ["video"]):
        raise ValueError(f"轨道不符，请确认使用无声画面母版 · {path}")
    v = data[0]
    if (int(v["nb_read_packets"]), v["width"], v["height"], Fraction(v["avg_frame_rate"])) != (
            FRAMES, 1280, 960, FPS) or abs(float(v["start_time"])) > .001 or abs(
                float(v["duration"]) - FRAMES / FPS) > .001:
        raise ValueError(f"视频时间轴或画幅不符 · {path}")
    if sound:
        a = data[1]
        if (a["codec_name"], int(a["sample_rate"]), a["channels"]) != ("aac", SR, 2) or (
                abs(float(a["start_time"])) > .001 or abs(float(a["duration"]) - FRAMES / FPS) > 1024 / SR):
            raise ValueError(f"AAC 轨道规格或时间轴不符 · {path}")


def picture_hash(path):
    # Compare the compressed video payload before and after muxing, excluding MP4 headers.
    return subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path, "-map", "0:v:0",
        "-c:v", "copy", "-f", "hash", "-hash", "sha256", "-"
    ], text=True).strip().split("=", 1)[1]


def publish(src, dest):
    digest = sha(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha(dest) != digest:
            raise FileExistsError(f"已有同名文件且内容不同，已保留，请先核对 · {dest}")
        return digest
    partial = dest.with_suffix(dest.suffix + ".partial")
    shutil.copyfile(src, partial)
    if sha(partial) != digest:
        raise IOError(f"Drive 写入校验失败 · {partial}")
    os.replace(partial, dest)
    return digest


def mux(master, audio, work):
    """Work on local storage. Never overwrite the source, R1, or the original viewing copy."""
    check_audio(audio)
    video = work / "video.mp4"
    print("复制并检查 V8.9 无声母版", flush=True)
    shutil.copyfile(master, video)
    check_picture(video)
    out = work / f"V89_{audio.stem}.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-i", video, "-i", audio,
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", out
    ], check=True)
    check_picture(out, sound=True)
    payload = picture_hash(video)
    if picture_hash(out) != payload:
        raise ValueError("混流后视频数据发生变化，停止发布")
    dest = audio.parent / "v89" / out.name
    receipt = dict(video_payload_sha256=payload, audio_flac_sha256=sha(audio),
                   output_sha256=publish(out, dest), frames=FRAMES, fps=FPS,
                   samples_per_channel=SAMPLES, candidate=audio.stem, video_profile="V8.9 A standard")
    proof = out.with_suffix(".json")
    proof.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    publish(proof, dest.with_suffix(".json"))
    return dest


def verified_candidate(root, profile, choice):
    path = root / f"Baxian_R2_{choice}.flac"
    report = root / "report.json"
    if not path.is_file() or not report.is_file():
        return None
    data = json.loads(report.read_text(encoding="utf-8"))
    if choice not in data:
        return None
    if (data.get("profile"), data.get("code"), data[choice].get("hash")) != (profile, version(), sha(path)):
        raise ValueError(f"已有音频与报告不一致，已停止，未覆盖 · {path}")
    return path


def run(drive, work, mode="AUTO", profile="MEGA", choice="consensus"):
    source = drive / "baxian_audio_r1"
    master = drive / MASTER
    if mode != "AUDIO_ONLY" and not master.is_file():
        raise FileNotFoundError(f"找不到无声母版 · {master}。仅处理音频可选 AUDIO_ONLY。")
    root = source / "results" / f"{profile}_{version()}"
    audio = verified_candidate(root, profile, choice)
    print("音频工作目录", root, flush=True)
    if audio is None:
        if mode == "MUX_ONLY":
            raise FileNotFoundError(f"缺少已验证的 {choice} 母带或报告，MUX_ONLY 不会启动训练。")
        if not (source / "P15.m4a").is_file() or not (
                (source / "R1.flac").is_file() or all((source / f"R1.flac.00{i}").is_file() for i in (1, 2))):
            raise FileNotFoundError(f"需要 P15.m4a 及 R1.flac 或两份 R1 分卷 · {source}")
        import driver
        driver.run(source, work / "audio", source / "results", profile=profile, full=True, choice=choice)
        audio = verified_candidate(root, profile, choice)
        if audio is None:
            raise RuntimeError("修复结束但缺少对应母带或报告，未混流")
    print("候选母带", audio, flush=True)
    if mode == "AUDIO_ONLY":
        check_audio(audio)
        return audio
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        return mux(master, audio, Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, default=Path("/content/drive/MyDrive"))
    parser.add_argument("--work", type=Path, default=Path("/content/baxian_audio_work"))
    parser.add_argument("--mode", choices=["AUTO", "AUDIO_ONLY", "MUX_ONLY"], default="AUTO")
    parser.add_argument("--profile", choices=["MEGA", "CHECK"], default="MEGA")
    parser.add_argument("--choice", choices=["consensus", "solver", "learned"], default="consensus")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    print("完成", run(**vars(args)), flush=True)
