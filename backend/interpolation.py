"""
AudioStory — Frame Interpolation (FFmpeg minterpolate)

Generates fewer images (density budget) and fills the gaps between two
generated images with motion-interpolated frames. Only used INSIDE one scene:
Stage 4 never interpolates across a scene boundary. Cuts and flashes stay.

Requires the `ffmpeg` binary on PATH. If ffmpeg is missing or a run fails,
callers fall back to holding the generated image (no crash).
"""

import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


def ffmpeg_path():
    """Finds an ffmpeg binary: PATH first, then moviepy's bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffmpeg_available() -> bool:
    return ffmpeg_path() is not None


def _read_frames(folder: str) -> list:
    frames = []
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    except OSError:
        return frames
    for name in names:
        img = cv2.imread(os.path.join(folder, name))
        if img is not None:
            frames.append(img)
    return frames


def interpolate_frames(
    path_a: str,
    path_b: str,
    num_frames: int,
    size=(1080, 1080),
    timeout: int = 180,
):
    """Returns `num_frames` BGR frames moving from image A toward image B.

    The first frame is A. The last frame is one step before B, so the next
    generated frame (B) continues smoothly. Returns None when ffmpeg is
    unavailable or fails — the caller then holds image A.
    """
    num_frames = int(num_frames)
    if num_frames <= 1 or not path_a or not path_b:
        return None
    if not os.path.isfile(path_a) or not os.path.isfile(path_b):
        return None
    exe = ffmpeg_path()
    if not exe:
        return None

    width, height = int(size[0]), int(size[1])
    fps_out = max(2, num_frames)

    with tempfile.TemporaryDirectory(prefix="audiostory_interp_") as tmp:
        out_pattern = os.path.join(tmp, "f_%05d.png")
        scale_a = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24[a]"
        )
        scale_b = (
            f"[1:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24[b]"
        )
        filter_complex = (
            f"{scale_a};{scale_b};"
            "[a][b]concat=n=2:v=1:a=0,"
            f"minterpolate=fps={fps_out}:mi_mode=mci:mc_mode=aobmc:vsbmc=1,"
            f"trim=end_frame={num_frames}"
        )
        cmd = [
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", "1", "-t", "1", "-i", path_a,
            "-loop", "1", "-framerate", "1", "-t", "1", "-i", path_b,
            "-filter_complex", filter_complex,
            "-frames:v", str(num_frames),
            out_pattern,
        ]
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=timeout, check=False,
            )
        except Exception:
            return None
        if proc.returncode != 0:
            return None
        frames = _read_frames(tmp)
        if not frames:
            return None
        # Guarantee exact count and target size
        if len(frames) < num_frames:
            frames = frames + [frames[-1]] * (num_frames - len(frames))
        frames = frames[:num_frames]
        out = []
        for img in frames:
            if img.shape[0] != height or img.shape[1] != width:
                img = cv2.resize(img, (width, height))
            out.append(img)
        return out
