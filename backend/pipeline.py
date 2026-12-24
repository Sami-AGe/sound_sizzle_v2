"""
AudioStory — Pipeline Orchestrator

Single function that calls all four stages in sequence:
  Stage 1: Audio Analysis (librosa + Whisper)
  Stage 2: Storyboard Generation (Gemini LLM + Director timeline)
  Stage 3: Image Generation (ComfyUI local, checkpointed / resumable)
  Stage 4: Video Effects + Interpolation + Assembly (OpenCV + FFmpeg + MoviePy)

run_pipeline(...)      — fresh run
resume_pipeline(id)    — continue an interrupted job from its last saved frame
"""

import os
import uuid
import json
import time
import shutil

from models.schemas import AudioAnalysisResult, Storyboard
from models.lora_registry import get_style
from stages.stage1_audio import analyze_audio
from stages.stage2_storyboard import generate_storyboard
from stages.stage3_images import (
    generate_all_frames, save_frameset_metadata, FrameGenerationError,
    USE_COMFYUI, COMFYUI_MODEL, TEXT_TO_IMAGE_MODEL,
)
from stages.stage4_video import build_video
from job_manager import (
    update_job, log_progress, is_cancelled, get_job, mark_interrupted,
)
from director import normalize_clip_length, normalize_density

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./temp")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _resolve_settings(clip_length, density, interpolation, max_frames):
    if clip_length is None:
        clip_length = os.environ.get("CLIP_LENGTH", "30")
    try:
        clip_length = float(clip_length)
    except (TypeError, ValueError):
        clip_length = 30.0
    clip_length = max(1.0, min(30.0, clip_length))

    if density is None:
        density = os.environ.get("DENSITY", "alloc")
    density = normalize_density(density)

    if interpolation is None:
        interpolation = _env_bool("INTERPOLATION", True)

    if max_frames is None:
        env_max = os.environ.get("MAX_FRAMES")
        max_frames = int(env_max) if env_max else None

    return clip_length, density, bool(interpolation), max_frames


def run_pipeline(
    audio_path: str,
    style_key: str,
    whisper_model_size: str = WHISPER_MODEL_SIZE,
    max_frames: int = None,
    generation_mode: str = None,
    job_id: str = None,
    progress_job_id: str = None,
    gen_params: dict = None,
    clip_length=None,
    density=None,
    interpolation=None,
    clip_start=0.0,
    resume: bool = False,
) -> dict:
    """Runs (or resumes) the complete AudioStory pipeline."""
    if generation_mode is None:
        generation_mode = os.environ.get("GENERATION_MODE", "quality")
    clip_length, density, interpolation, max_frames = _resolve_settings(
        clip_length, density, interpolation, max_frames
    )
    try:
        clip_start = max(0.0, float(clip_start or 0.0))
    except (TypeError, ValueError):
        clip_start = 0.0

    if job_id is None:
        job_id = progress_job_id if progress_job_id else str(uuid.uuid4())[:8]
    job_dir = os.path.join(OUTPUT_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    audio_path = os.path.abspath(audio_path)
    job_audio_path = audio_path
    if not resume:
        # Copy audio into the job directory so it survives upload cleanup.
        audio_ext = os.path.splitext(audio_path)[1] or ".wav"
        job_audio_path = os.path.abspath(os.path.join(job_dir, f"input_audio{audio_ext}"))
        shutil.copy2(audio_path, job_audio_path)
        audio_path = job_audio_path

    style = get_style(style_key)

    if progress_job_id:
        update_job(
            progress_job_id,
            status="running",
            current_stage=0,
            cancelled=False,
            resumable=False,
            params={
                "audio_path": audio_path,
                "style_key": style_key,
                "generation_mode": generation_mode,
                "max_frames": max_frames,
                "clip_length": clip_length,
                "clip_start": clip_start,
                "density": density,
                "interpolation": interpolation,
                "gen_params": gen_params or {},
                "whisper_model_size": whisper_model_size,
            },
        )

    log_progress(progress_job_id, f"JOB {job_id} {'RESUMED' if resume else 'STARTED'}", "success")
    log_progress(progress_job_id, f"Audio: {audio_path}", "info")
    log_progress(progress_job_id, f"Style: {style_key} ({style['display_name']})", "info")
    log_progress(progress_job_id,
                 f"Mode: {generation_mode} | Clip: {clip_length:.0f}s at {clip_start:.1f}s | Density: {density} | "
                 f"Interpolation: {'on' if interpolation else 'off'}", "info")

    print(f"\n{'='*50}")
    print(f"JOB {job_id} {'RESUMED' if resume else 'STARTED'}")
    print(f"Audio: {audio_path}")
    print(f"Style: {style_key} ({style['display_name']})")
    print(f"Mode: {generation_mode} | Clip: {clip_length:.0f}s at {clip_start:.1f}s | Density: {density} | Interp: {interpolation}")
    print(f"{'='*50}\n")

    try:
        audio_data = None
        storyboard = None
        t0 = time.time()

        if resume:
            audio_json = os.path.join(job_dir, "audio_data.json")
            storyboard_json = os.path.join(job_dir, "storyboard.json")
            if not os.path.isfile(audio_json) or not os.path.isfile(storyboard_json):
                raise RuntimeError(
                    "Cannot resume: saved audio_data.json/storyboard.json not found in job folder."
                )
            with open(audio_json) as f:
                audio_data = AudioAnalysisResult(**json.load(f))
            with open(storyboard_json) as f:
                storyboard = Storyboard(**json.load(f))
            log_progress(progress_job_id,
                f"[Resume] Loaded Stage 1+2 artifacts: {storyboard.total_scenes} scenes, "
                f"{sum(len(s.frames) for s in storyboard.scenes)} frames planned", "info")
            if progress_job_id:
                update_job(progress_job_id, current_stage=3, stage_progress_msg="Generating images (resume)")
        else:
            # ── STAGE 1: Audio Analysis ──────────────────────────────────────
            log_progress(progress_job_id, "[Stage 1] Analyzing audio with librosa + Whisper...", "info")
            if progress_job_id:
                update_job(progress_job_id, current_stage=1, stage_progress_msg="Analyzing audio")
            ts = time.time()
            audio_data = analyze_audio(
                audio_path=audio_path,
                whisper_model_size=whisper_model_size,
                save_path=os.path.join(job_dir, "audio_data.json"),
                max_frames=max_frames,
                clip_length=clip_length,
                clip_start=clip_start,
            )
            log_progress(progress_job_id,
                f"[Stage 1] Complete in {time.time()-ts:.1f}s. Mood: {audio_data.detected_mood}", "success")

            if is_cancelled(progress_job_id):
                log_progress(progress_job_id, "[Pipeline] Cancelled before Stage 2", "warn")
                update_job(progress_job_id, status="cancelled", end_time=time.time())
                return {"job_id": job_id, "status": "cancelled"}

            # ── STAGE 2: Storyboard Generation (Director timeline + LLM content) ──
            log_progress(progress_job_id,
                f"[Stage 2] Director timeline + Gemini storyboard (mode={generation_mode}, "
                f"clip={clip_length:.0f}s, density={density})...", "info")
            if progress_job_id:
                update_job(progress_job_id, current_stage=2, stage_progress_msg="Generating storyboard")
            ts = time.time()
            storyboard = generate_storyboard(
                audio_data=audio_data,
                style_name=style["display_name"],
                style_description=style["description"],
                style_trigger_word=style["trigger_word"],
                save_path=os.path.join(job_dir, "storyboard.json"),
                max_frames=max_frames,
                generation_mode=generation_mode,
                style_key=style_key,
                detected_mood=audio_data.detected_mood,
                clip_length=clip_length,
                density=density,
            )
            total_frames_in_story = sum(len(s.frames) for s in storyboard.scenes)
            log_progress(progress_job_id,
                f"[Stage 2] Complete in {time.time()-ts:.1f}s. "
                f"{storyboard.total_scenes} scenes, {total_frames_in_story} frames", "success")

            if is_cancelled(progress_job_id):
                log_progress(progress_job_id, "[Pipeline] Cancelled before Stage 3", "warn")
                update_job(progress_job_id, status="cancelled", end_time=time.time())
                return {"job_id": job_id, "status": "cancelled"}

        # ── STAGE 3: Image Generation (checkpointed / resumable) ─────────────
        if USE_COMFYUI:
            log_progress(progress_job_id, f"[Stage 3] Generating images via ComfyUI ({COMFYUI_MODEL})...", "info")
        else:
            log_progress(progress_job_id, "[Stage 3] Generating images via HuggingFace API...", "info")
        if progress_job_id:
            update_job(progress_job_id, current_stage=3, stage_progress_msg="Generating images")
        ts = time.time()
        try:
            frame_set = generate_all_frames(
                storyboard=storyboard,
                style_name=style["display_name"],
                style_trigger_word=style["trigger_word"],
                job_id=job_id,
                output_dir=OUTPUT_DIR,
                progress_job_id=progress_job_id,
                gen_params=gen_params if gen_params else None,
                style_key=style_key,
                resume=resume,
            )
        except FrameGenerationError as e:
            mark_interrupted(progress_job_id, str(e))
            log_progress(progress_job_id,
                f"[Pipeline] Interrupted: {e}. Progress saved — resume will continue from the last finished frame.",
                "warn")
            return {"job_id": job_id, "status": "interrupted", "error": str(e)}

        save_frameset_metadata(frame_set, os.path.join(job_dir, "frameset.json"))
        log_progress(progress_job_id,
            f"[Stage 3] Complete in {time.time()-ts:.1f}s. {frame_set.total_frames} frames generated", "success")

        if is_cancelled(progress_job_id):
            log_progress(progress_job_id, "[Pipeline] Cancelled before Stage 4", "warn")
            update_job(progress_job_id, status="cancelled", end_time=time.time())
            return {"job_id": job_id, "status": "cancelled"}

        # ── STAGE 4: Video Assembly ──────────────────────────────────────────
        log_progress(progress_job_id,
            "[Stage 4] Building video with scene transitions, camera moves and sparse effects"
            + (" + frame interpolation..." if interpolation else "..."), "info")
        if progress_job_id:
            update_job(progress_job_id, current_stage=4, stage_progress_msg="Building video")
        ts = time.time()
        try:
            final_video = build_video(
                frame_set=frame_set,
                audio_data=audio_data,
                audio_path=audio_path,
                job_id=job_id,
                output_dir=OUTPUT_DIR,
                detected_mood=audio_data.detected_mood,
                clip_length=clip_length,
                interpolation=interpolation,
                clip_start=clip_start,
            )
        except Exception as e:
            mark_interrupted(progress_job_id, f"Stage 4 failed: {e}")
            log_progress(progress_job_id,
                f"[Pipeline] Stage 4 failed: {e}. Frames are saved — resume will retry video assembly.",
                "error")
            return {"job_id": job_id, "status": "interrupted", "error": str(e)}

        log_progress(progress_job_id, f"[Stage 4] Complete in {time.time()-ts:.1f}s", "success")

        log_progress(progress_job_id,
            f"JOB {job_id} COMPLETE — Total time: {time.time()-t0:.1f}s", "success")
        log_progress(progress_job_id, f"Output: {final_video.output_path}", "info")
        log_progress(progress_job_id, f"Effects applied: {', '.join(final_video.effects_applied)}", "info")

        result = {
            "job_id": job_id,
            "output_path": final_video.output_path,
            "story": storyboard.main_story,
            "style": style["display_name"],
            "mood_detected": audio_data.detected_mood,
            "total_scenes": storyboard.total_scenes,
            "total_frames": frame_set.total_frames,
            "max_frames_target": max_frames,
            "clip_length": clip_length,
            "clip_start": clip_start,
            "density": density,
            "interpolation": interpolation,
            "effects_applied": final_video.effects_applied,
            "processing_time_seconds": round(time.time() - t0, 1),
            "generation_mode": generation_mode,
        }

        if progress_job_id:
            update_job(progress_job_id, status="completed", end_time=time.time(),
                       result=result, resumable=False)

        return result

    except FrameGenerationError as e:
        log_progress(progress_job_id, f"[Pipeline] ERROR: {e}", "error")
        mark_interrupted(progress_job_id, str(e))
        return {"job_id": job_id, "status": "interrupted", "error": str(e)}
    except Exception as e:
        log_progress(progress_job_id, f"[Pipeline] ERROR: {e}", "error")
        if progress_job_id:
            update_job(progress_job_id, status="failed", end_time=time.time(), error=str(e))
        raise


def resume_pipeline(job_id: str) -> dict:
    """Resumes an interrupted job from its saved params and last frame."""
    job = get_job(job_id)
    if job is None:
        raise ValueError(f"Job {job_id} not found")
    if job.status == "completed":
        raise ValueError(f"Job {job_id} is already completed")
    params = dict(job.params or {})

    audio_path = params.get("audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        # Fallback: look for the copied input audio in the job folder
        job_dir = os.path.join(OUTPUT_DIR, job_id)
        audio_path = None
        if os.path.isdir(job_dir):
            for name in os.listdir(job_dir):
                if name.startswith("input_audio"):
                    audio_path = os.path.abspath(os.path.join(job_dir, name))
                    break
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError(f"Job {job_id} has no saved audio file to resume from")

    return run_pipeline(
        audio_path=audio_path,
        style_key=params.get("style_key", "none"),
        whisper_model_size=params.get("whisper_model_size", WHISPER_MODEL_SIZE),
        max_frames=params.get("max_frames"),
        generation_mode=params.get("generation_mode"),
        job_id=job_id,
        progress_job_id=job_id,
        gen_params=params.get("gen_params"),
        clip_length=params.get("clip_length"),
        density=params.get("density"),
        interpolation=params.get("interpolation"),
        clip_start=params.get("clip_start", 0.0),
        resume=True,
    )


if __name__ == "__main__":
    import sys
    from models.lora_registry import LORA_STYLES

    if len(sys.argv) < 3:
        print("Usage: python -m backend.pipeline <audio_path> <style_key>")
        print("Styles:", list(LORA_STYLES.keys()))
        sys.exit(1)

    result = run_pipeline(
        sys.argv[1], sys.argv[2],
        max_frames=int(os.environ.get("MAX_FRAMES", "0")) or None,
        generation_mode=os.environ.get("GENERATION_MODE", "quality"),
        clip_length=os.environ.get("CLIP_LENGTH"),
        density=os.environ.get("DENSITY"),
    )
    print(json.dumps(result, indent=2))
