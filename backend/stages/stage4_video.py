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
    "dissolve": 0.50,
    "glitch_cut": 0.30,
    "flash_cut": 0.25,
    "hard_cut": 0.0,
    "fade_black": 0.70,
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
    clip_start: float = 0.0,
) -> FinalVideo:
    """
    Main entry point: renders every frame with a per-scene feeling colour
    mood, slow camera moves, animated scene transitions, and sparse effects
    at the major audio moments, then writes the final MP4.

    Flash/zoom effects fire only at the major audio moments (a few biggest
    hits in the whole song). Every other frame stays clean.
    """
    output_path = os.path.join(output_dir, job_id, "output.mp4")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        clip_start = max(0.0, float(clip_start or 0.0))
    except (TypeError, ValueError):
        clip_start = 0.0

    clips = []
    effects_log = set()
    running_start = 0.0
    previous_scene_last_frame = None

    total_frames = len(frame_set.frames)

    # Scene time bounds, so a slow camera move runs over the whole scene and
    # does not jump back at every generated image.
    scene_bounds = {}
    for _fr in frame_set.frames:
        _a = float(_fr.timestamp)
        _b = _a + float(_fr.hold_duration or _fr.duration or 0.0)
        _lo, _hi = scene_bounds.get(_fr.scene_id, (_a, _b))
        scene_bounds[_fr.scene_id] = (min(_lo, _a), max(_hi, _b))
    use_interp = bool(interpolation and ffmpeg_available())
    if interpolation and not use_interp:
        log_progress(job_id, "[Stage 4] Interpolation is ON but ffmpeg was not found — "
                             "holding generated images instead", "warn")
    if use_interp:
        effects_log.add("frame_interpolation")
        log_progress(job_id, "[Stage 4] Frame interpolation ON (FFmpeg minterpolate, "
                             "inside scenes only)", "info")

    logged_mood_scenes = set()
    major_times = sorted(float(t) for t in (getattr(audio_data, "major_moments", None) or []))
    if major_times:
        log_progress(job_id, "[Stage 4] Major audio moments (effects only here): "
                     + ", ".join(f"{t:.2f}s" for t in major_times), "info")
    else:
        log_progress(job_id, "[Stage 4] No major audio moments found — clean video, no effects", "info")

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

        # Major moments that land inside this frame's hold time. Effects fire
        # here only — not on every frame, not on every beat.
        hit_indices = []
        for m in major_times:
            if frame.timestamp - 0.05 <= m < frame.timestamp + duration:
                hit_indices.append(max(
                    0, min(num_frames - 1, int(round((m - frame.timestamp) * TARGET_FPS)))
                ))

        emotion_word = getattr(frame, "emotion", None) or getattr(audio_data, "detected_mood", None)
        emotion_grade = lookup_emotion_grade(emotion_word)
        if frame.scene_id not in logged_mood_scenes:
            logged_mood_scenes.add(frame.scene_id)
            if emotion_grade is not None:
                log_progress(job_id,
                    f"[Stage 4] Scene {frame.scene_id} colour mood: {emotion_word}", "info")

        camera_move = getattr(frame, "camera_move", None)
        s_start, s_end = scene_bounds.get(
            frame.scene_id, (frame.timestamp, frame.timestamp + duration)
        )
        scene_len = max(0.01, s_end - s_start)
        fade_in_frames = min(num_frames, int(round(0.4 * TARGET_FPS))) if i == 0 else 0

        frame_images = []
        for f_idx in range(num_frames):
            current_frame = base_frames[f_idx].copy()

            # Slow camera move for the whole scene (zoom / pan), not on a beat
            if camera_move and camera_move != "still":
                cam_progress = (frame.timestamp - s_start
                                + (f_idx + 1) / float(TARGET_FPS)) / scene_len
                current_frame = apply_camera_move(current_frame, cam_progress, camera_move)
                effects_log.add("camera_move")

            # Fade in from black at the start of the video
            if fade_in_frames > 0 and f_idx < fade_in_frames:
                alpha = (f_idx + 1) / float(fade_in_frames)
                current_frame = cv2.addWeighted(
                    current_frame, alpha, np.zeros_like(current_frame), 1.0 - alpha, 0
                )
                effects_log.add("fade_in")

            # Scene transition animated over its sub-frames
            if (transition_frames > 0 and previous_scene_last_frame is not None
                    and f_idx < transition_frames):
                t_progress = min(1.0, (f_idx + 1) / float(transition_frames))
                current_frame = apply_scene_transition(
                    current_frame, previous_scene_last_frame, scene_transition,
                    progress=t_progress,
                )

            # Major-moment hit: one short zoom punch + flash + colour split
            # (about 0.2s), then the frame settles back to the clean image.
            for hit_idx in hit_indices:
                age = f_idx - hit_idx
                if 0 <= age < 6:
                    decay = 1.0 - (age / 6.0)
                    current_frame = apply_zoom(current_frame, 1.0 + 0.05 * decay)
                    current_frame = apply_brightness(current_frame, 1.0 + 0.08 * decay)
                    if age < 2:
                        current_frame = apply_flash(current_frame, 0.22 * decay)
                        current_frame = apply_chroma_split(current_frame, 0.30 * decay)
                    effects_log.add("major_moment_hit")
                    break

            # Static look only: feeling colour mood + colour tone + light film
            # grain. These do not move the image, so the shot stays calm
            # between major moments.
            if emotion_grade is not None:
                current_frame = apply_emotion_grade(current_frame, emotion_word)
                effects_log.add("emotion_grade")
            current_frame = apply_color_grade(current_frame, energy, brightness)
            effects_log.add("color_grade")
            current_frame = apply_film_grain(
                current_frame, amount=4.0, seed=frame.frame_id * 131 + f_idx,
            )
            effects_log.add("film_grain")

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
    log_progress(job_id,
        f"[Stage 4] Loading audio: {audio_path} "
        f"(song {clip_start:.1f}s–{clip_start + clip_duration:.1f}s)", "info")
    try:
        audio_file = AudioFileClip(audio_path)
        audio_len = float(audio_file.duration)
        a_start = max(0.0, min(clip_start, max(0.0, audio_len - 0.05)))
        a_end = min(a_start + clip_duration, audio_len)
        audio = audio_file.subclipped(a_start, a_end)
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
        alpha = progress * progress * (3.0 - 2.0 * progress)  # smooth ease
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

    if transition_type == "fade_black":
        # Fade the old scene to black, then fade the new scene in from black.
        black = np.zeros_like(current_frame)
        if progress < 0.5:
            alpha = 1.0 - progress * 2.0
            return cv2.addWeighted(prev_frame, alpha, black, 1.0 - alpha, 0)
        alpha = (progress - 0.5) * 2.0
        return cv2.addWeighted(black, 1.0 - alpha, current_frame, alpha, 0)

    return current_frame.copy()


def apply_camera_move(image, progress, move: str):
    """Slow camera move inside one scene. No beat sync, no jump.

    move: zoom_in, zoom_out, pan_left, pan_right, still.
    progress: 0.0 at the start of the scene, 1.0 at the end.
    """
    move = str(move or "still").strip().lower()
    if move not in ("zoom_in", "zoom_out", "pan_left", "pan_right"):
        return image
    p = float(np.clip(progress, 0.0, 1.0))
    eased = p * p * (3.0 - 2.0 * p)
    h, w = image.shape[:2]
    if move == "zoom_in":
        scale = 1.0 + 0.07 * eased
    elif move == "zoom_out":
        scale = 1.07 - 0.07 * eased
    else:
        scale = 1.07
    if abs(scale - 1.0) < 1e-4:
        return image.copy()
    new_w = max(w, int(round(w * scale)))
    new_h = max(h, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    max_dx = new_w - w
    max_dy = new_h - h
    if move == "pan_left":
        x0 = int(round(max_dx * (1.0 - eased)))
    elif move == "pan_right":
        x0 = int(round(max_dx * eased))
    else:
        x0 = max_dx // 2
    y0 = max_dy // 2
    x0 = max(0, min(max_dx, x0))
    y0 = max(0, min(max_dy, y0))
    return np.ascontiguousarray(resized[y0:y0 + h, x0:x0 + w])


def apply_camera_motion(image, progress, energy, frame_seed=1):
    """Slow eased zoom + small pan for every frame, so stills feel alive.

    progress: 0.0 at the start of the frame, 1.0 at the end.
    The pan direction alternates between frames so there is no jump at the
    frame boundary.
    """
    p = float(np.clip(progress, 0.0, 1.0))
    eased = p * p * (3.0 - 2.0 * p)
    e = float(np.clip(energy or 0.0, 0.0, 1.0))
    zoom = 1.0 + (0.04 + 0.04 * e) * eased
    h, w = image.shape[:2]
    new_w = max(w, int(round(w * zoom)))
    new_h = max(h, int(round(h * zoom)))
    if new_w == w and new_h == h:
        return image.copy()
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    max_dx = (new_w - w) // 2
    max_dy = (new_h - h) // 2
    direction = 1.0 if (int(frame_seed) % 2 == 0) else -1.0
    dx = int(round(max_dx * (0.2 + 0.6 * eased) * direction))
    dy = int(round(max_dy * 0.3 * direction))
    x0 = (new_w - w) // 2 + dx
    y0 = (new_h - h) // 2 + dy
    x0 = max(0, min(new_w - w, x0))
    y0 = max(0, min(new_h - h, y0))
    return resized[y0:y0 + h, x0:x0 + w]


def _beat_near(times, t, window: float = 0.12) -> bool:
    """True when a beat lands on or just after timestamp t."""
    if not times:
        return False
    return any(abs(float(b) - t) <= window for b in times)


def apply_brightness(image, factor):
    """Multiplies pixel values by factor and clips to 0-255."""
    if abs(factor - 1.0) < 1e-3:
        return image
    out = image.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_chroma_split(image, strength):
    """Small red/blue channel offset for a clean beat accent."""
    shift = max(1, int(round(strength * 12)))
    if shift >= image.shape[1]:
        return image
    img = image.copy()
    img[:, shift:, 2] = image[:, :-shift, 2]
    img[:, :-shift, 0] = image[:, shift:, 0]
    return img


def apply_film_grain(image, amount=4.0, seed=0):
    """Adds light luminance grain (same seed gives the same grain)."""
    if amount <= 0:
        return image
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, amount, image.shape[:2]).astype(np.int16)
    out = image.astype(np.int16) + noise[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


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

    num_slices = int(intensity * 5) + 1
    for _ in range(num_slices):
        y = np.random.randint(0, max(1, img.shape[0] - 20))
        slice_h = np.random.randint(2, min(14, img.shape[0] - y))
        slice_shift = np.random.randint(-24, 24)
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
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + energy * 0.25), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


# Per-scene feeling -> colour look. This is a static colour grade for the whole
# scene (not a beat-synced effect). It turns the feeling of the lyric line into
# a visible mood: warm faded orange for nostalgic, cold blue for sad, and so on.
# Channels are B, G, R multipliers. "fade" lifts the blacks like old film.
EMOTION_GRADES = {
    "nostalgic": {"r": 1.08, "g": 1.01, "b": 0.88, "sat": 0.86, "bri": 1.02, "fade": 0.06},
    "sad":       {"r": 0.92, "g": 0.98, "b": 1.10, "sat": 0.76, "bri": 0.96, "fade": 0.03},
    "lonely":    {"r": 0.92, "g": 0.98, "b": 1.10, "sat": 0.74, "bri": 0.95, "fade": 0.03},
    "happy":     {"r": 1.07, "g": 1.03, "b": 0.96, "sat": 1.16, "bri": 1.04, "fade": 0.0},
    "joyful":    {"r": 1.07, "g": 1.03, "b": 0.96, "sat": 1.16, "bri": 1.04, "fade": 0.0},
    "hopeful":   {"r": 1.07, "g": 1.02, "b": 0.99, "sat": 1.08, "bri": 1.04, "fade": 0.02},
    "peaceful":  {"r": 0.98, "g": 1.03, "b": 1.03, "sat": 0.92, "bri": 1.02, "fade": 0.05},
    "romantic":  {"r": 1.07, "g": 0.99, "b": 1.02, "sat": 1.00, "bri": 1.02, "fade": 0.04},
    "angry":     {"r": 1.12, "g": 0.94, "b": 0.90, "sat": 1.14, "bri": 0.97, "fade": 0.0, "contrast": 1.10},
    "tense":     {"r": 1.10, "g": 0.94, "b": 0.92, "sat": 1.06, "bri": 0.96, "fade": 0.0, "contrast": 1.08},
    "dark":      {"r": 0.94, "g": 0.97, "b": 1.10, "sat": 0.90, "bri": 0.94, "fade": 0.0},
    "energetic": {"r": 1.05, "g": 1.01, "b": 0.97, "sat": 1.18, "bri": 1.03, "fade": 0.0},
}


def lookup_emotion_grade(emotion):
    """Finds the colour mood for a feeling word, or None."""
    key = str(emotion or "").strip().lower()
    if not key:
        return None
    if key in EMOTION_GRADES:
        return EMOTION_GRADES[key]
    for word, grade in EMOTION_GRADES.items():
        if word in key:
            return grade
    return None


def apply_emotion_grade(image, emotion, strength: float = 1.0):
    """Applies the colour mood of a feeling word. Unknown feeling = no change."""
    grade = lookup_emotion_grade(emotion)
    if grade is None:
        return image
    k = float(np.clip(strength, 0.0, 1.0))
    if k <= 0.0:
        return image
    f = image.astype(np.float32)
    f[:, :, 2] *= 1.0 + (grade["r"] - 1.0) * k     # red
    f[:, :, 1] *= 1.0 + (grade["g"] - 1.0) * k     # green
    f[:, :, 0] *= 1.0 + (grade["b"] - 1.0) * k     # blue
    c = 1.0 + (grade.get("contrast", 1.0) - 1.0) * k
    if abs(c - 1.0) > 1e-3:
        f = (f - 127.5) * c + 127.5
    f *= 1.0 + (grade["bri"] - 1.0) * k
    sat = 1.0 + (grade["sat"] - 1.0) * k
    if abs(sat - 1.0) > 1e-3:
        lum = (0.299 * f[:, :, 2] + 0.587 * f[:, :, 1]
               + 0.114 * f[:, :, 0])[:, :, np.newaxis]
        f = lum + (f - lum) * sat
    fade = float(grade.get("fade", 0.0)) * k
    if fade > 0:
        f = f * (1.0 - fade) + 255.0 * fade
    return np.clip(f, 0, 255).astype(np.uint8)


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
