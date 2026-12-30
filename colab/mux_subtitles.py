"""CPU subtitle delivery for the 25 fps V8.9 R2 viewing copy. Requires FFmpeg with libass."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

FRAMES, FPS, SR = 25701, 25, 44100
FONTS = ("fonts/xingkai.ttf", "fonts/huiwen.otf")
STYLES = ("xingkai", "mincho")


def unpack(bundle, assets):
    """Read only the six named files. Treat uploaded archives as data."""
    required = (*FONTS, "chapters.ffmeta", "xingkai.ass", "mincho.ass", "lyrics.srt")
    with zipfile.ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != sorted(required):
            raise ValueError("字幕包应包含两套 ASS、SRT、章节与两份字体子集")
        for name in required:
            item = archive.getinfo(name)
            if not 0 < item.file_size <= 8 * 1024 * 1024:
                raise ValueError(f"字幕包文件大小异常 · {name}")
            target = assets / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(archive.read(name))
    return assets


def locate(results, version=""):
    """Only consider full MEGA consensus outputs, never CHECK or the original sound."""
    if version and (Path(version).name != version or not version.startswith("MEGA_")):
        raise ValueError("请填写 MEGA_ 开头的目录名")
    folders = [results / version] if version else sorted(results.glob("MEGA_*"))
    files = [p / "v89" / "V89_Baxian_R2_consensus.mp4" for p in folders]
    files = [f for f in files if f.is_file() and f.with_suffix(".json").is_file()]
    if len(files) != 1:
        raise RuntimeError("请确认成片与校验单齐全。若有多个版本，请在 VERSION 指定目录名。"
                           + str([f.parents[1].name for f in files]))
    return files[0]


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_packets", "-show_streams", "-show_chapters",
        "-show_format", "-of", "json", path
    ]))


def _check(path, codec, output=False):
    data = _probe(path)
    streams = data["streams"]
    v, a = streams[:2]
    if (v["codec_name"], v["width"], v["height"], Fraction(v["avg_frame_rate"]),
            int(v["nb_read_packets"])) != ("h264", 1280, 960, FPS, FRAMES):
        raise ValueError(f"画幅、帧率或视频包数不符 · {path}")
    if (a["codec_name"], int(a["sample_rate"]), a["channels"]) != (codec, SR, 2):
        raise ValueError(f"音频规格不符 · {path}")
    if (abs(float(data["format"]["duration"]) - FRAMES / FPS) > .04
            or abs(float(v["start_time"]) - float(a["start_time"])) > .025):
        raise ValueError(f"声画时间轴不符 · {path}")
    if not output:
        if len(streams) != 2 or abs(float(a["duration"]) - FRAMES / FPS) > .025:
            raise ValueError(f"请使用完整的 R2 无字幕 MP4 · {path}")
        return
    if len(data["chapters"]) != 13:
        raise ValueError(f"应为片头与 12 个曲牌章节 · {path}")
    if path.suffix == ".mkv":
        if ([s["codec_name"] for s in streams if s["codec_type"] == "subtitle"] != ["ass", "ass"]
                or sum(s["codec_type"] == "attachment" for s in streams) != 2):
            raise ValueError(f"字幕轨或字体附件不完整 · {path}")
    elif (v.get("color_space"), v.get("color_range")) != ("bt709", "tv"):
        raise ValueError(f"色彩标记异常 · {path}")


def _stream_hash(path, track):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", f"0:{track}:0",
        "-c", "copy", "-f", "hash", "-hash", "sha256", "-"
    ])


def _publish(path, target):
    digest = _sha(path)
    if target.exists():
        if _sha(target) != digest:
            raise FileExistsError(f"目标文件内容有差异，未覆盖 · {target}")
        return digest
    partial = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(path, partial)
    if _sha(partial) != digest:
        raise OSError(f"写入不完整 · {partial}")
    os.replace(partial, target)
    return digest


def _encode(src, assets, target, style, lossless):
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-nostats", "-progress", "pipe:1", "-xerror", "-n",
           "-i", src, "-f", "ffmetadata", "-i", "chapters.ffmeta"]
    tracks = ["-map", "0:v:0", "-map", "0:a:0", "-map_chapters", "1", "-c:a", "copy"]
    if target.suffix == ".mp4":
        cmd += tracks + ["-vf", f"ass={style}.ass:fontsdir=fonts", "-c:v", "libx264",
                         "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
                         "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
                         "-color_trc", "bt709", "-movflags", "+faststart"]
    else:
        cmd += ["-i", "xingkai.ass", "-i", "mincho.ass"]
        if lossless:
            cmd += ["-i", lossless]
            tracks[3] = "4:a:0"
        cmd += tracks + ["-map", "2:s:0", "-map", "3:s:0", "-c:v", "copy", "-c:s", "copy",
                         "-avoid_negative_ts", "disabled"]
        for i, (font, title, mime) in enumerate(zip(FONTS, ("华文行楷", "汇文明朝"),
                                                    ("application/x-truetype-font", "application/vnd.ms-opentype"))):
            cmd += [f"-metadata:s:s:{i}", "language=chi", f"-metadata:s:s:{i}", f"title={title}",
                    f"-disposition:s:{i}", "default" if STYLES[i] == style else "0",
                    "-attach", font, f"-metadata:s:t:{i}", f"mimetype={mime}"]
    threshold = 0
    errors = []
    with subprocess.Popen([*cmd, target], cwd=assets, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as proc:
        try:
            for line in proc.stdout:
                if line.startswith("frame=") and line[6:].strip().isdigit():
                    frame = int(line[6:])
                    if frame >= threshold or frame == FRAMES:
                        print(f"已处理 {frame:,} / {FRAMES:,} 帧", flush=True)
                        threshold = frame + 1000
                elif "=" not in line or line.startswith("["):
                    errors = [*errors[-15:], line]
            if proc.wait():
                raise RuntimeError(f"FFmpeg 未完成（{proc.returncode}）\n" + "".join(errors))
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise


def mux(video: Path, assets: Path, dest: Path, mode="MP4", style="xingkai", flac=None):
    """Render a fixed-caption MP4, a selectable dual-ASS MKV, or both. Return the media paths."""
    if mode not in ("MP4", "MKV", "BOTH") or style not in STYLES:
        raise ValueError("模式选择 MP4 / MKV / BOTH，字体选择 xingkai / mincho")
    video, assets, dest = (Path(p).resolve() for p in (video, assets, dest))
    dest.mkdir(parents=True, exist_ok=True)
    receipt = video.with_suffix(".json")
    r2 = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else None
    outputs = []
    with tempfile.TemporaryDirectory() as td:
        work = Path(td).resolve()
        src = work / "r2.mp4"
        print("正在读取 R2 并核验声画时间轴", flush=True)
        shutil.copyfile(video, src)
        source_sha = _sha(src)
        if r2 is not None and source_sha != r2["output_sha256"]:
            raise ValueError("R2 MP4 与混流校验单不匹配")
        _check(src, "aac")
        lossless = None
        if mode != "MP4" and flac is not None:
            lossless = work / "r2.flac"
            shutil.copyfile(flac, lossless)
            a = _probe(lossless)["streams"][0]
            if (a["codec_name"], int(a["sample_rate"]), a["channels"], int(a["bits_per_raw_sample"]),
                    int(a["duration_ts"]) * Fraction(a["time_base"])) != ("flac", SR, 2, 24, Fraction(FRAMES, FPS)):
                raise ValueError("请使用与全片对齐的 24 位 R2 FLAC")
            if r2 is not None and _sha(lossless) != r2["audio_flac_sha256"]:
                raise ValueError("FLAC 与 R2 混流校验单不匹配")
        for kind in (["MP4", "MKV"] if mode == "BOTH" else [mode]):
            mkv = kind == "MKV"
            codec = "flac" if mkv and lossless else "aac"
            target = dest / (f"V89_R2_dual_{codec.upper()}.mkv" if mkv else f"V89_R2_{style}.mp4")
            proof = target.with_suffix(".json")
            inputs = [*FONTS, "chapters.ffmeta", *(["xingkai.ass", "mincho.ass"] if mkv else [style + ".ass"])]
            key = dict(video=source_sha, style=style, assets={p: _sha(assets / p) for p in inputs},
                       flac=_sha(lossless) if codec == "flac" else None, settings=1)
            if proof.exists():
                old = json.loads(proof.read_text(encoding="utf-8"))
                if old["inputs"] != key or not target.is_file() or _sha(target) != old["output_sha256"]:
                    raise FileExistsError(f"已有文件或来源发生变化，请另选交付目录 · {target}")
                print("已校验并复用", target, flush=True)
            else:
                tmp = work / target.name
                print("正在制作", target.name, flush=True)
                _encode(src, assets, tmp, style, lossless if mkv else None)
                _check(tmp, codec, output=True)
                if mkv and _stream_hash(src, "v") != _stream_hash(tmp, "v"):
                    raise ValueError("MKV 视频流发生变化")
                if _stream_hash(lossless if codec == "flac" else src, "a") != _stream_hash(tmp, "a"):
                    raise ValueError("音频数据发生变化")
                checksum = _publish(tmp, target)
                tmp.unlink()
                info = dict(inputs=key, output_sha256=checksum, frames=FRAMES, fps=FPS, chapters=13)
                meta = work / proof.name
                meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
                _publish(meta, proof)
                print("完成", target, flush=True)
            outputs.append(target)
    return outputs
