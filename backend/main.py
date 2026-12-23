"""
AudioStory — FastAPI Backend

Endpoints:
  GET  /styles          — List available visual styles
  GET  /models          — List available ComfyUI checkpoint models
  POST /generate        — Run the full pipeline (audio → video)
  GET  /download/{job_id} — Download a completed video
  GET  /jobs            — List persisted jobs (newest first)
  GET  /jobs/{job_id}   — Check job status / metadata
  GET  /jobs/{job_id}/frames/{n} — Frame image for the progress thumbnails
  POST /jobs/{job_id}/resume — Resume an interrupted job from the last finished frame
  POST /test/stage1     — Run only Stage 1 (audio analysis) for debugging
  POST /test/stage2     — Run Stage 1 + Stage 2 (audio + storyboard) for debugging
"""

import os
import sys
import time
import uuid
import json
import shutil

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add backend directory to Python path so flat imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from project root .env (works regardless of CWD)
from dotenv import load_dotenv
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT_DIR, ".env"))

# Print key configuration at startup so users can verify env loaded correctly
_frame_delay = float(os.environ.get("FRAME_DELAY", "8.0"))
_max_frames = os.environ.get("MAX_FRAMES", "30")
print(f"[Config] FRAME_DELAY = {_frame_delay}s (restart server after changing .env)")
print(f"[Config] MAX_FRAMES = {_max_frames}")

from pipeline import run_pipeline, resume_pipeline
from models.lora_registry import LORA_STYLES, STYLE_LORAS, get_style, list_styles
from models.comfyui_registry import list_models
from models.schemas import AudioAnalysisResult
from stages.stage1_audio import analyze_audio, determine_scene_count
from stages.stage2_storyboard import generate_storyboard
from job_manager import (
    create_job, get_job, cancel_job, log_progress, update_job,
    load_jobs_from_disk, list_jobs,
)
from director import DENSITY_IMAGES_PER_SECOND, VALID_CLIP_LENGTHS
from interpolation import ffmpeg_available

app = FastAPI(title="AudioStory API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

TEMP_DIR = os.environ.get("OUTPUT_DIR", "./temp")
os.makedirs(TEMP_DIR, exist_ok=True)

# Restore persisted jobs at startup. Jobs that were running when the server
# stopped become 'interrupted' and can be resumed from the last finished frame.
_loaded_jobs = load_jobs_from_disk(mark_orphans=True)
if _loaded_jobs:
    print(f"[Jobs] Restored {_loaded_jobs} job(s) from disk")


# ─────────────────────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def read_root():
    return {"service": "AudioStory", "version": "1.0.0", "status": "running"}


@app.get("/health")
def health_check():
    """Health check endpoint for monitoring and load balancers."""
    from stages.stage3_images import USE_COMFYUI
    from comfyui_client import COMFYUI_HOST
    from models.comfyui_registry import list_models
    import socket

    # Check ComfyUI connectivity
    comfyui_reachable = False
    try:
        host = os.environ.get("COMFYUI_HOST", COMFYUI_HOST).replace("http://", "").replace("https://", "")
        parts = host.split(":")
        ip = parts[0]
        port = int(parts[1]) if len(parts) > 1 else 8188
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        sock.connect((ip, port))
        sock.close()
        comfyui_reachable = True
    except Exception:
        comfyui_reachable = False

    from job_manager import _jobs as _job_registry

    return {
        "status": "healthy",
        "comfyui_reachable": comfyui_reachable,
        "use_comfyui": USE_COMFYUI,
        "active_jobs": len([j for j in _job_registry.values() if j.status in ("running", "pending")]),
        "models_registered": len(list_models()),
    }


@app.get("/styles")
def get_styles():
    """Lists all available visual styles with their display names and descriptions."""
    return list_styles()


@app.get("/models")
def get_models():
    """Lists all available ComfyUI checkpoint models with optimal generation parameters."""
    return list_models()


@app.get("/config")
def get_config():
    """Returns the current backend configuration for the frontend to display."""
    from stages.stage3_images import USE_COMFYUI, COMFYUI_MODEL
    from comfyui_client import COMFYUI_HOST
    from models.comfyui_registry import default_model_key
    return {
        "use_comfyui": USE_COMFYUI,
        "comfyui_host": os.environ.get("COMFYUI_HOST", COMFYUI_HOST),
        "comfyui_model": COMFYUI_MODEL,
        "comfyui_model_key": default_model_key,
        "hf_provider": os.environ.get("HF_PROVIDER", "replicate"),
        "text_to_image_model": os.environ.get("TEXT_TO_IMAGE_MODEL", "stabilityai/stable-diffusion-3-medium"),
        "image_to_image_model": os.environ.get("IMAGE_TO_IMAGE_MODEL", "black-forest-labs/FLUX.1-Kontext-dev"),
        "generation_mode_default": os.environ.get("GENERATION_MODE", "quality"),
        "max_frames_default": int(os.environ.get("MAX_FRAMES", "30")),
        "whisper_model_size": os.environ.get("WHISPER_MODEL_SIZE", "base"),
        "clip_length_default": int(float(os.environ.get("CLIP_LENGTH", "30"))),
        "clip_length_options": list(VALID_CLIP_LENGTHS),
        "density_default": os.environ.get("DENSITY", "standard"),
        "density_options": DENSITY_IMAGES_PER_SECOND,
        "interpolation_default": os.environ.get("INTERPOLATION", "true").lower() in ("1", "true", "yes", "on"),
        "ffmpeg_available": ffmpeg_available(),
    }


@app.post("/generate")
async def generate_video(
    audio: UploadFile = File(...),
    style: str = Form(...),
    max_frames: int = Form(None),
    mode: str = Form(None),        # "fast" or "quality"; None = read from .env
    steps: int = Form(None),       # Inference steps override
    guidance: float = Form(None),  # Guidance scale override
    width: int = Form(None),       # Image width override
    height: int = Form(None),      # Image height override
    denoise: float = Form(None),   # Strength/denoise override (Quality mode)
    seed: int = Form(None),        # Seed override (-1 = random)
    model: str = Form(None),        # ComfyUI checkpoint model key (e.g. "meinamix")
    sampler: str = Form(None),      # ComfyUI sampler (e.g. "euler", "dpmpp_2m")
    scheduler: str = Form(None),    # ComfyUI scheduler (e.g. "normal", "karras")
    denoise_continuation: float = Form(None),  # Denoise for continuation frames (Quality mode)
    style_key: str = Form("none"),  # LoRA style key (e.g. "none", "mha", "ghibli", "cyberpunk_anime")
    clip_length: int = Form(None),   # 10, 20 or 30 seconds
    clip_start: float = Form(0.0),   # where the clip starts inside the full song (s)
    density: str = Form(None),       # light | standard | dense | max
    interpolation: bool = Form(None),  # fill gaps between generated images (FFmpeg)
):
    """
    Runs the complete AudioStory pipeline asynchronously.

    Uploads the full audio file plus the selected slice (clip_start, clip_length).
    The backend analyzes the whole song and cuts the slice from it.
    Returns immediately with a job_id for polling progress via /jobs/{job_id}.

    Parameters:
    - audio: The audio file (mp3, wav, m4a, ogg)
    - style: Visual style key (e.g. "cyberpunk", "mha_anime")
    - max_frames: Optional target total frame count
    - mode: Optional generation mode: "fast" (default) or "quality"
    - steps: Override for inference steps (default from env/code)
    - guidance: Override for guidance scale
    - width: Override for image width
    - height: Override for image height
    - denoise: Override for img2img denoise/strength (Quality mode, keyframes)
    - seed: Override for generation seed (-1 = random)
    - model: ComfyUI checkpoint model key (e.g. "meinamix")
    - sampler: ComfyUI sampler name (e.g. "euler", "dpmpp_2m")
    - scheduler: ComfyUI scheduler name (e.g. "normal", "karras")
    - denoise_continuation: Denoise for continuation frames (Quality mode)

    Returns:
    - JSON with job_id, status, and configuration (poll /jobs/{job_id} for progress)
    """
    if mode and mode not in ("fast", "quality"):
        raise HTTPException(400, "mode must be 'fast' or 'quality'")

    # Clip length: 10, 20 or 30 seconds
    if clip_length is None:
        clip_length = int(float(os.environ.get("CLIP_LENGTH", "30")))
    if clip_length not in VALID_CLIP_LENGTHS:
        raise HTTPException(400, f"clip_length must be one of {list(VALID_CLIP_LENGTHS)}")
    try:
        clip_start = max(0.0, float(clip_start if clip_start is not None else 0.0))
    except (TypeError, ValueError):
        raise HTTPException(400, "clip_start must be a number of seconds")

    # Density: light | standard | dense | max
    if density is None:
        density = os.environ.get("DENSITY", "standard")
    density = str(density).strip().lower()
    if density not in DENSITY_IMAGES_PER_SECOND:
        raise HTTPException(400, f"density must be one of {list(DENSITY_IMAGES_PER_SECOND.keys())}")

    if interpolation is None:
        interpolation = os.environ.get("INTERPOLATION", "true").lower() in ("1", "true", "yes", "on")

    # Validate audio type
    if not audio.filename.endswith((".mp3", ".wav", ".m4a", ".ogg")):
        raise HTTPException(400, "Unsupported audio format. Use mp3, wav, m4a, or ogg.")

    if style not in LORA_STYLES:
        raise HTTPException(400, f"Invalid style. Choose from: {list(LORA_STYLES.keys())}")

    # Save uploaded file
    upload_id = str(uuid.uuid4())[:8]
    upload_path = os.path.join(
        TEMP_DIR, f"upload_{upload_id}{os.path.splitext(audio.filename)[1]}"
    )

    with open(upload_path, "wb") as f:
        content = await audio.read()
        f.write(content)

    # Build generation params dict (only include non-None overrides)
    gen_params = {}
    if steps is not None: gen_params["steps"] = steps
    if guidance is not None: gen_params["guidance_scale"] = guidance
    if width is not None: gen_params["width"] = width
    if height is not None: gen_params["height"] = height
    if denoise is not None: gen_params["denoise"] = denoise
    if seed is not None: gen_params["seed"] = seed
    if model is not None: gen_params["model"] = model
    if sampler is not None: gen_params["sampler"] = sampler
    if scheduler is not None: gen_params["scheduler"] = scheduler
    if denoise_continuation is not None: gen_params["denoise_continuation"] = denoise_continuation

    # Create job for progress tracking (persisted to disk)
    job_id = str(uuid.uuid4())[:8]
    create_job(job_id, params={
        "style_key": style,
        "generation_mode": mode or os.environ.get("GENERATION_MODE", "quality"),
        "clip_length": clip_length,
        "clip_start": clip_start,
        "density": density,
        "interpolation": bool(interpolation),
        "max_frames": max_frames,
        "gen_params": gen_params or {},
    })
    log_progress(job_id, f"Pipeline started: job_id={job_id}, style={style}, mode={mode}, "
                         f"clip={clip_length}s, density={density}, interpolation={interpolation}", "info")

    # Run pipeline in background thread so the response returns immediately
    import threading

    def run_pipeline_background():
        try:
            run_pipeline(
                audio_path=upload_path,
                style_key=style,
                max_frames=max_frames,
                generation_mode=mode,
                progress_job_id=job_id,
                gen_params=gen_params if gen_params else None,
                clip_length=clip_length,
                density=density,
                interpolation=bool(interpolation),
                clip_start=clip_start,
            )
        except Exception as e:
            log_progress(job_id, f"Pipeline failed: {e}", "error")
        finally:
            if os.path.exists(upload_path):
                os.remove(upload_path)

    thread = threading.Thread(target=run_pipeline_background, daemon=True)
    thread.start()

    # Return immediately with job_id for polling
    return JSONResponse({
        "job_id": job_id,
        "status": "processing",
        "message": "Generation started. Poll /jobs/{job_id} for progress.",
        "style": style,
        "mode": mode or os.environ.get("GENERATION_MODE", "quality"),
        "max_frames": max_frames,
        "clip_length": clip_length,
        "clip_start": clip_start,
        "density": density,
        "interpolation": bool(interpolation),
    })


@app.get("/jobs")
def list_all_jobs(limit: int = 100):
    """Lists persisted jobs (newest first) for the frontend jobs list."""
    return JSONResponse({"jobs": list_jobs(limit=limit)})


@app.get("/jobs/{job_id}/frames/{frame_number}")
def get_job_frame_thumbnail(job_id: str, frame_number: int):
    """Serves a generated frame image for the progress thumbnails strip."""
    frame_path = os.path.join(TEMP_DIR, job_id, "frames", f"frame_{frame_number:03d}.png")
    if not os.path.isfile(frame_path):
        raise HTTPException(404, "Frame not found")
    return FileResponse(frame_path, media_type="image/png")


@app.post("/jobs/{job_id}/resume")
def resume_job_endpoint(job_id: str):
    """Resumes an interrupted job from the last finished frame."""
    job = get_job(job_id)
    if job is None:
        load_jobs_from_disk(mark_orphans=False)
        job = get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status == "completed":
        raise HTTPException(400, "Job is already completed")
    if job.status == "running":
        raise HTTPException(409, "Job is already running")

    # Validate audio path up front so we return a clear error synchronously
    audio_path = (job.params or {}).get("audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        job_dir = os.path.join(TEMP_DIR, job_id)
        found = None
        if os.path.isdir(job_dir):
            for name in os.listdir(job_dir):
                if name.startswith("input_audio"):
                    found = os.path.join(job_dir, name)
                    break
        if not found:
            raise HTTPException(400, "Job has no saved audio file to resume from")

    update_job(job_id, status="running", cancelled=False, resumable=False)

    import threading

    def run_resume_background():
        try:
            resume_pipeline(job_id)
        except Exception as e:
            log_progress(job_id, f"Resume failed: {e}", "error")
            update_job(job_id, status="failed", error=str(e), end_time=time.time())

    threading.Thread(target=run_resume_background, daemon=True).start()
    return JSONResponse({
        "job_id": job_id,
        "status": "resuming",
        "message": "Resume started. Poll /jobs/{job_id} for progress.",
    })


@app.get("/download/{job_id}")
def download_video(job_id: str):
    """Downloads a completed video by job ID."""
    video_path = os.path.join(TEMP_DIR, job_id, "output.mp4")
    if not os.path.exists(video_path):
        raise HTTPException(404, "Video not found")
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"audiostory_{job_id}.mp4"
    )


@app.get("/stream/{job_id}")
def stream_video(job_id: str):
    """Streams a completed video for inline playback (no Content-Disposition: attachment)."""
    video_path = os.path.join(TEMP_DIR, job_id, "output.mp4")
    if not os.path.exists(video_path):
        raise HTTPException(404, "Video not found")
    return FileResponse(
        video_path,
        media_type="video/mp4",
    )


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str, lite: bool = False):
    """
    Returns metadata and live progress about a job.

    If the job is still running, returns the current status and logs from
    the in-memory job registry. If the job has completed (or on server
    restart), falls back to reading files from the filesystem.

    lite=True (used by the frontend's 2s polling loop): omits the heavy
    JSON artifacts (audio_data / storyboard / frameset, together ~130KB)
    and returns only status, current_stage, logs and result. The full
    payload is fetched once at completion (showResults does its own fetch
    of /jobs/{id} without lite).
    """
    # Check in-memory job registry first (for live progress)
    job = get_job(job_id)
    if job is not None:
        if lite:
            return JSONResponse(job.to_dict())
        job_dict = job.to_dict()
        # Merge in filesystem data (for completed jobs that may have files)
        job_dir = os.path.join(TEMP_DIR, job_id)
        if os.path.exists(job_dir):
            for fname in sorted(os.listdir(job_dir)):
                fpath = os.path.join(job_dir, fname)
                if os.path.isfile(fpath):
                    job_dict.setdefault("files", []).append({
                        "name": fname,
                        "size_bytes": os.path.getsize(fpath)
                    })
            for json_file in ["audio_data.json", "storyboard.json", "frameset.json"]:
                jpath = os.path.join(job_dir, json_file)
                if os.path.exists(jpath):
                    with open(jpath) as f:
                        job_dict[json_file.replace(".json", "")] = json.load(f)
            video_path = os.path.join(job_dir, "output.mp4")
            job_dict["video_available"] = os.path.exists(video_path)
            if job_dict["video_available"]:
                job_dict["video_size_bytes"] = os.path.getsize(video_path)
        return JSONResponse(job_dict)

    # Fallback: check filesystem only (for jobs that completed before server restart)
    job_dir = os.path.join(TEMP_DIR, job_id)
    if not os.path.exists(job_dir):
        raise HTTPException(404, "Job not found")

    result = {"job_id": job_id, "status": "completed", "files": []}

    # List all files in job directory
    for fname in sorted(os.listdir(job_dir)):
        fpath = os.path.join(job_dir, fname)
        if os.path.isfile(fpath):
            result["files"].append({
                "name": fname,
                "size_bytes": os.path.getsize(fpath)
            })

    # Load and include key JSON files
    for json_file in ["audio_data.json", "storyboard.json", "frameset.json"]:
        jpath = os.path.join(job_dir, json_file)
        if os.path.exists(jpath):
            with open(jpath) as f:
                result[json_file.replace(".json", "")] = json.load(f)

    # Check if video exists
    video_path = os.path.join(job_dir, "output.mp4")
    result["video_available"] = os.path.exists(video_path)
    if result["video_available"]:
        result["video_size_bytes"] = os.path.getsize(video_path)

    return JSONResponse(result)


# ─────────────────────────────────────────────────────────────────────────────
# Debug / Testing Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/test/stage1")
async def test_stage1(
    audio: UploadFile = File(...),
    whisper_model: str = Form("base"),
    clip_length: int = Form(None),
    clip_start: float = Form(0.0),
):
    """Run ONLY Stage 1 (audio analysis) for debugging. Returns the analysis JSON."""
    upload_id = str(uuid.uuid4())[:8]
    upload_path = os.path.join(
        TEMP_DIR, f"test_{upload_id}{os.path.splitext(audio.filename)[1]}"
    )

    with open(upload_path, "wb") as f:
        content = await audio.read()
        f.write(content)

    try:
        audio_data = analyze_audio(
            upload_path,
            whisper_model_size=whisper_model,
            save_path=os.path.join(TEMP_DIR, f"test_{upload_id}_analysis.json"),
            clip_length=clip_length,
            clip_start=clip_start,
        )
        return JSONResponse(audio_data.model_dump())
    except Exception as e:
        raise HTTPException(500, f"Stage 1 failed: {str(e)}")
    finally:
        if os.path.exists(upload_path):
            os.remove(upload_path)


@app.post("/test/stage2")
async def test_stage2(
    audio: UploadFile = File(...),
    style: str = Form("none"),
    whisper_model: str = Form("base"),
    mode: str = Form("quality"),
    max_frames: int = Form(None),
    clip_length: int = Form(None),
    clip_start: float = Form(0.0),
    density: str = Form(None),
):
    """Run Stage 1 + Stage 2 (audio analysis + storyboard) for debugging."""
    if mode not in ("fast", "quality"):
        raise HTTPException(400, "mode must be 'fast' or 'quality'")

    if style not in LORA_STYLES:
        raise HTTPException(400, f"Invalid style. Choose from: {list(LORA_STYLES.keys())}")

    upload_id = str(uuid.uuid4())[:8]
    upload_path = os.path.join(
        TEMP_DIR, f"test_{upload_id}{os.path.splitext(audio.filename)[1]}"
    )

    with open(upload_path, "wb") as f:
        content = await audio.read()
        f.write(content)

    try:
        # Stage 1
        analysis_path = os.path.join(TEMP_DIR, f"test_{upload_id}_analysis.json")
        if clip_length is None:
            clip_length = int(float(os.environ.get("CLIP_LENGTH", "30")))
        if clip_length not in VALID_CLIP_LENGTHS:
            raise HTTPException(400, f"clip_length must be one of {list(VALID_CLIP_LENGTHS)}")
        if density is None:
            density = os.environ.get("DENSITY", "standard")
        density = str(density).strip().lower()
        if density not in DENSITY_IMAGES_PER_SECOND:
            raise HTTPException(400, f"density must be one of {list(DENSITY_IMAGES_PER_SECOND.keys())}")

        audio_data = analyze_audio(upload_path, whisper_model_size=whisper_model,
                            save_path=analysis_path, clip_length=clip_length,
                            clip_start=clip_start)

        # Stage 2
        style_info = get_style(style)
        storyboard = generate_storyboard(
            audio_data=audio_data,
            style_name=style_info["display_name"],
            style_description=style_info["description"],
            style_trigger_word=style_info["trigger_word"],
            save_path=os.path.join(TEMP_DIR, f"test_{upload_id}_storyboard.json"),
            generation_mode=mode,
            max_frames=max_frames or int(os.environ.get("MAX_FRAMES", "30")) or None,
            style_key=style,
            detected_mood=audio_data.detected_mood,
            clip_length=clip_length,
            density=density,
        )

        return JSONResponse({
            "audio_analysis": audio_data.model_dump(),
            "storyboard": storyboard.model_dump()
        })
    except Exception as e:
        raise HTTPException(500, f"Stage 2 test failed: {str(e)}")
    finally:
        if os.path.exists(upload_path):
            os.remove(upload_path)


@app.post("/jobs/{job_id}/cancel")
def cancel_job_endpoint(job_id: str):
    """Requests cancellation of a running pipeline job. Sets a flag the pipeline polls."""
    success = cancel_job(job_id)
    if not success:
        raise HTTPException(404, "Job not found or already completed")
    return JSONResponse({"job_id": job_id, "status": "cancelling", "message": "Cancellation requested. The pipeline will stop after the current frame."})


# ─────────────────────────────────────────────────────────────────────────────
# Static file serving for frontend
# ─────────────────────────────────────────────────────────────────────────────

# Mount frontend at /app
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
if os.path.exists(frontend_path):
    app.mount("/app", StaticFiles(directory=frontend_path, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
