"""
AudioStory — Stage 4: Video Effects Engine

Takes generated frames, optionally fills gaps between images with FFmpeg
motion interpolation (inside a scene only), applies beat-driven visual
effects, and assembles the final video with the original audio.

Uses moviepy v2 API.
"""

import os

import cv2
import numpy as np
from moviepy import ImageSequenceClip, AudioFileClip, CompositeVideoClip

from models.schemas import (
    GeneratedFrameSet, AudioAnalysisResult, FinalVideo, GeneratedFrame,
)
from utils.audio_utils import (
    get_energy_at_time, get_brightness_at_time, is_near_onset,
)
from job_manager import log_progress
from interpolation import interpolate_frames, ffmpeg_available

# ── Configuration ──────────────────────────────────────────────────────────────
TARGET_FPS = 30
OUTPUT_RESOLUTION = (1080, 1080)  # 1:1 for TikTok/Instagram

# Scene transition animation length in seconds (hard_cut is instant)
TRANSITION_SECONDS = {
    "dissolve": 0.40,
    "glitch_cut": 0.30,
    "flash_cut": 0.25,
    "hard_cut": 0.0,
}


def apply_mood_grade(clip, mood_key: str):
    """
    Applies a colour grade to a video clip based on the detected mood.
    Returns the original clip when the mood has no grade (neutral,
    neutral_cinematic, unknown).
    """
    from models.lora_registry import MOOD_GRADES
    entry = MOOD_GRADES.get(mood_key, MOOD_GRADES["neutral"])
    grade = entry.get("grade") if entry else None
    if not grade:
        return clip

    sat = grade["saturation"]
    bri = grade["brightness"]
    cr, cg, cb = grade["color_shift"]

    def grade_frame(frame):
        f = frame.astype(np.float32) / 255.0 * bri
        f[:, :, 0] *= cr   # Blue channel (BGR)
        f[:, :, 1] *= cg   # Green channel
        f[:, :, 2] *= cb   # Red channel
        lum = (0.299 * f[:, :, 2] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 0])[:, :, np.newaxis]
        f = lum + (f - lum) * sat
        return np.clip(f * 255, 0, 255).astype(np.uint8)

    # MoviePy 2 renamed fl_image to image_transform.
    if hasattr(clip, "image_transform"):
        return clip.image_transform(grade_frame)
    return clip.fl_image(grade_frame)


def _is_placeholder_frame(image_path: str, raw_image: np.ndarray) -> bool:
    """Legacy detection: flat grey/black image from an old placeholder run."""
    try:
        file_size = os.path.getsize(image_path)
        gray = cv2.cvtColor(raw_image, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        std_brightness = float(np.std(gray))
        return file_size < 5000 or (mean_brightness < 20 and std_brightness < 5)
    except Exception:
        return False


def build_video(
    frame_set: GeneratedFrameSet,
    audio_data: AudioAnalysisResult,
    audio_path: str,
    job_id: str,
    output_dir: str,
    detected_mood: str = "neutral",
    clip_length: float = None,
    interpolation: bool = False,
) -> FinalVideo:
    """
    Main entry point: renders every frame with beat-synced effects,
    composes them into a video clip, and writes the final MP4.
    """
    output_path = os.path.join(output_dir, job_id, "output.mp4")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    clips = []
    effects_log = set()
    running_start = 0.0
    previous_scene_last_frame = None

    total_frames = len(frame_set.frames)
    use_interp = bool(interpolation and ffmpeg_available())
    if interpolation and not use_interp:
        log_progress(job_id, "[Stage 4] Interpolation is ON but ffmpeg was not found — "
                             "holding generated images instead", "warn")
    if use_interp:
        effects_log.add("frame_interpolation")
        log_progress(job_id, "[Stage 4] Frame interpolation ON (FFmpeg minterpolate, "
                             "inside scenes only)", "info")

    print(f"[Stage 4] Building video from {total_frames} frames at {TARGET_FPS}fps...")

    for i, frame in enumerate(frame_set.frames):
        print(f"[Stage 4] Rendering frame {frame.frame_id}/{total_frames} "
              f"({frame.type}) at t={frame.timestamp:.2f}s... "
              f"(hold={frame.hold_duration or frame.duration:.2f}s)")

        raw_image = load_and_resize(frame.image_path, OUTPUT_RESOLUTION)

        # No silent grey placeholders: Stage 3 never writes them now. If an old
        # placeholder is found, stop so the job can be resumed/regenerated.
        if _is_placeholder_frame(frame.image_path, raw_image):
            msg = (f"Frame {frame.frame_id} is a grey/black placeholder at "
                   f"{frame.image_path}. Resume the job to regenerate it.")
            log_progress(job_id, f"[Stage 4] ERROR: {msg}", "error")
            raise RuntimeError(msg)

        duration = frame.hold_duration or frame.duration
        num_frames = max(1, int(round(duration * TARGET_FPS)))

        energy = get_energy_at_time(
            audio_data.rms_values, audio_data.rms_timestamps, frame.timestamp
        )
        brightness = get_brightness_at_time(
            audio_data.spectral_centroid_over_time,
            audio_data.rms_timestamps,
            frame.timestamp
        )
        is_onset = is_near_onset(audio_data.onset_times, frame.timestamp)
        is_first_of_scene = (i == 0 or frame_set.frames[i - 1].scene_id != frame.scene_id)
        next_frame = frame_set.frames[i + 1] if i + 1 < total_frames else None

        # ── Task H: Storyboard-driven scene transition ───────────────────────
        scene_transition = None
        if is_first_of_scene and frame.transition_from_previous:
            scene_transition = frame.transition_from_previous
        transition_frames = 0
        if scene_transition and scene_transition in TRANSITION_SECONDS and previous_scene_last_frame is not None:
            effects_log.add(f"scene_transition:{scene_transition}")
            log_progress(job_id,
                f"[Stage 4] Frame {frame.frame_id}: scene transition = {scene_transition}", "info")
            secs = TRANSITION_SECONDS[scene_transition]
            if scene_transition == "hard_cut" or secs <= 0:
                transition_frames = 1
            else:
                transition_frames = max(1, min(num_frames, int(round(secs * TARGET_FPS))))

        # ── Base sub-frames: interpolated (same scene) or held image ─────────
        base_frames = None
        if (use_interp and next_frame is not None
                and next_frame.scene_id == frame.scene_id and num_frames > 1):
            base_frames = interpolate_frames(
                frame.image_path, next_frame.image_path,
                num_frames=num_frames, size=OUTPUT_RESOLUTION,
            )
        if base_frames is None:
            base_frames = [raw_image] * num_frames

        # ── Effect: push-in zoom ramps across the frame before a boundary ────
        next_is_boundary = (next_frame is None or next_frame.scene_id != frame.scene_id)

        frame_images = []
        for f_idx in range(num_frames):
            current_frame = base_frames[f_idx].copy()

            # Scene transition animated over its sub-frames
            if (transition_frames > 0 and previous_scene_last_frame is not None
                    and f_idx < transition_frames):
                progress = min(1.0, (f_idx + 1) / float(transition_frames))
                current_frame = apply_scene_transition(
                    current_frame, previous_scene_last_frame, scene_transition,
                    progress=progress,
                )

            # Progressive push-in zoom over the whole last frame of a scene
            if next_is_boundary:
                zoom_progress = (f_idx + 1) / float(num_frames)
                current_frame = apply_zoom(current_frame, 1.05 + 0.07 * zoom_progress)
                effects_log.add("push_in_zoom")

            # Beat Flash (first 3 sub-frames of any keyframe)
            if f_idx < 3 and frame.type.value == "KEYFRAME":
                flash_strength = min(0.7, energy * 0.9)
                current_frame = apply_flash(current_frame, flash_strength)
                effects_log.add("beat_flash")

            # Glitch (onset frames only)
            if is_onset and f_idx < 5:
                current_frame = apply_glitch(current_frame, intensity=energy * 0.6)
                effects_log.add("glitch")

            # Colour grading driven by spectral centroid
            current_frame = apply_color_grade(current_frame, energy, brightness)
            effects_log.add("color_grade")

            # Vignette at low energy
            if energy < 0.35:
                current_frame = apply_vignette(current_frame, strength=0.6 - energy)
                effects_log.add("vignette")

            # Zoom punch at very high energy onsets
            if is_onset and energy > 0.8 and f_idx < 8:
                zoom_factor = 1.0 + (0.06 * (1.0 - f_idx / 8.0))
                current_frame = apply_zoom(current_frame, zoom_factor)
                effects_log.add("zoom_punch")

            frame_images.append(cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB))

        # Remember the last generated image for the next scene's dissolve
        previous_scene_last_frame = raw_image.copy()

        clip = ImageSequenceClip(frame_images, fps=TARGET_FPS)
        clip = clip.with_start(running_start)
        clips.append(clip)
        running_start += duration

    print(f"[Stage 4] Assembling {len(clips)} clips into final video...")
    final_video = CompositeVideoClip(clips, size=OUTPUT_RESOLUTION)

    # Attach original audio (trimmed to selected clip length)
    if clip_length is not None:
        try:
            clip_duration = min(float(clip_length), audio_data.duration)
        except (TypeError, ValueError):
            clip_duration = min(30.0, audio_data.duration)
    else:
        clip_duration = min(30.0, audio_data.duration)
    log_progress(job_id, f"[Stage 4] Loading audio: {audio_path} (clip={clip_duration:.1f}s)", "info")
    try:
        audio = AudioFileClip(audio_path).subclipped(0, clip_duration)
        final_video = final_video.with_audio(audio)
        log_progress(job_id, "[Stage 4] Audio attached successfully", "success")
    except Exception as e:
        log_progress(job_id, f"[Stage 4] WARNING: Could not attach audio: {e}", "error")

    # Mood-based colour grade (safe for moods without a grade)
    if detected_mood:
        graded = apply_mood_grade(final_video, detected_mood)
        if graded is not final_video:
            print(f"[Stage 4] Applying mood grade: {detected_mood}")
        final_video = graded

    print(f"[Stage 4] Writing video to: {output_path}")
    final_video.write_videofile(
        output_path,
        fps=TARGET_FPS,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile=os.path.join(output_dir, job_id, "temp_audio.m4a"),
        remove_temp=True,
        logger=None
    )

    return FinalVideo(
        job_id=job_id,
        output_path=output_path,
        duration=clip_duration,
        total_frames_used=total_frames,
        effects_applied=sorted(effects_log),
        audio_source=audio_path
    )


# ═══════════════════════════════════════════════════════
# EFFECTS LIBRARY
# ═══════════════════════════════════════════════════════

def apply_scene_transition(current_frame, prev_frame, transition_type: str,
                           progress: float = 0.0, duration: float = 1.0):
    """
    Applies a storyboard-driven scene transition at a scene boundary.

    progress: 0.0 = just entering the new scene, 1.0 = transition finished.
    Stage 4 calls this for each sub-frame of the transition window so the
    dissolve/flash/glitch actually animate instead of lasting one frame.
    """
    if prev_frame.shape != current_frame.shape:
        prev_frame = cv2.resize(prev_frame, (current_frame.shape[1], current_frame.shape[0]))
    progress = float(np.clip(progress, 0.0, 1.0))

    if transition_type == "hard_cut":
        return current_frame.copy()

    if transition_type == "dissolve":
        alpha = progress
        return cv2.addWeighted(prev_frame, 1.0 - alpha, current_frame, alpha, 0)

    if transition_type == "glitch_cut":
        if progress >= 1.0:
            return current_frame.copy()
        intensity = 0.9 * (1.0 - progress)
        return apply_glitch(current_frame, intensity=max(0.05, intensity))

    if transition_type == "flash_cut":
        if progress >= 1.0:
            return current_frame.copy()
        flash_strength = 1.0 - progress
        return apply_flash(current_frame, flash_strength)

    return current_frame.copy()


def apply_ken_burns(image, t, duration, energy):
    """Slow continuous zoom that makes still images feel alive."""
    zoom_speed = 0.04 + (energy * 0.06)
    progress = t / max(duration, 0.001)
    zoom = 1.0 + (zoom_speed * progress)
    h, w = image.shape[:2]
    new_w = int(w * zoom)
    new_h = int(h * zoom)
    resized = cv2.resize(image, (new_w, new_h))
    x_off = (new_w - w) // 2
    y_off = (new_h - h) // 2
    return resized[y_off:y_off + h, x_off:x_off + w]


def apply_flash(image, strength):
    """White flash on beat cuts. Strength 0.0 = no flash, 1.0 = pure white."""
    white = np.ones_like(image, dtype=np.uint8) * 255
    return cv2.addWeighted(image, 1.0 - strength, white, strength, 0)


def apply_glitch(image, intensity):
    """Chromatic aberration + horizontal pixel slice displacement."""
    img = image.copy()
    shift = max(1, int(intensity * 25))
    if shift < img.shape[1]:
        img[:, shift:, 2] = image[:, :-shift, 2]    # red channel right
        img[:, :-shift, 0] = image[:, shift:, 0]    # blue channel left

    num_slices = int(intensity * 8) + 2
    for _ in range(num_slices):
        y = np.random.randint(0, max(1, img.shape[0] - 20))
        slice_h = np.random.randint(2, min(18, img.shape[0] - y))
        slice_shift = np.random.randint(-35, 35)
        img[y:y + slice_h] = np.roll(img[y:y + slice_h], slice_shift, axis=1)
    return img


def apply_color_grade(image, energy, brightness):
    """Warm grade for bright/energetic audio, cool grade for dark/heavy audio."""
    img = image.astype(np.float32)
    if brightness > 0.55:
        img[:, :, 2] = np.clip(img[:, :, 2] * (1.0 + energy * 0.35), 0, 255)  # R
        img[:, :, 0] = np.clip(img[:, :, 0] * (1.0 - energy * 0.15), 0, 255)  # B
    else:
        img[:, :, 0] = np.clip(img[:, :, 0] * (1.0 + energy * 0.35), 0, 255)  # B
        img[:, :, 2] = np.clip(img[:, :, 2] * (1.0 - energy * 0.15), 0, 255)  # R

    if energy > 0.6:
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + energy * 0.4), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def apply_vignette(image, strength):
    """Dark oval vignette at low energy moments."""
    h, w = image.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
    mask = np.clip(1.0 - dist * strength, 0, 1)[:, :, np.newaxis]
    return (image * mask).astype(np.uint8)


def apply_zoom(image, zoom_factor):
    """Center zoom (crop back to original size)."""
    h, w = image.shape[:2]
    new_w = int(w * zoom_factor)
    new_h = int(h * zoom_factor)
    resized = cv2.resize(image, (new_w, new_h))
    x_off = (new_w - w) // 2
    y_off = (new_h - h) // 2
    return resized[y_off:y_off + h, x_off:x_off + w]


# ──────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────

def load_and_resize(image_path: str, target_size: tuple) -> np.ndarray:
    """Loads an image and resizes it to target_size (width, height). BGR array."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load frame image: {image_path}")
    return cv2.resize(img, target_size)


if __name__ == "__main__":
    print("Stage 4 — Video Effects Engine")
    print("This module is called by the pipeline orchestrator.")
    print("Usage: from stages.stage4_video import build_video")
