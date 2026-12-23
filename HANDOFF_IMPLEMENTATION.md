# AudioStory — Handoff for Continuing Implementation

Date: 2026-12-23
Workspace branch: `freebuff/c39afeda63111da0f44f677b`
Base: GitHub `main` commit `628f0e2` (v38).
All changes are **uncommitted** in the workspace.

## Scope (agreed)

Core six + Phase 0 fixes:

1. Selectable clip length: 10 / 20 / 30 seconds.
2. Director module decides frame timestamps in code (drops, downbeats, energy changes). LLM only writes what each frame shows.
3. Density budget: `light 0.5`, `standard 1`, `dense 2`, `max 5` images per second. Max = 50 images in 10 s (150 in 30 s).
4. Frame interpolation with FFmpeg `minterpolate`, **inside each scene only**, never across scene cuts.
5. Long-job protection: jobs saved to disk, resume from last finished frame, no silent grey placeholders, resume button.
6. Better progress: frame thumbnails, live ETA from measured speed, jobs list.

Deferred (not started, by decision): loop mode, better audio analysis (Demucs + All-In-One).

## Changed / Created Files

### New files (untracked)

- `backend/director.py`
  - `build_frame_plan(audio_data, clip_length, density) -> FramePlan`
  - `FramePlan`, `PlannedFrame`, `PlannedScene`
  - Constants: `VALID_CLIP_LENGTHS = (10, 20, 30)`, `DENSITY_IMAGES_PER_SECOND`, `DEFAULT_DENSITY = "standard"`
  - Helpers: `normalize_density`, `normalize_clip_length`, `target_image_count`, `default_transition`, `FramePlan.summary_for_prompt()`.
  - Owns scene ids, frame ids, types (`KEYFRAME` / `CONTINUATION`), timestamps, bounds, hold durations.
  - First frame timestamp = 0.0. Each scene has one KEYFRAME, at least 2 frames per scene.
  - Validated for all 9 combinations (10/20/30 × light/standard/dense/max): image count matches density, timestamps strictly increasing, hold durations sum to clip length, scene bounds cover 0..clip.
- `backend/interpolation.py`
  - `ffmpeg_available()`
  - `interpolate_frames(path_a, path_b, num_frames, size) -> list[str] | None` using FFmpeg `minterpolate` per pair. Returns `None` on failure. Degrades gracefully when ffmpeg is missing.
- `HANDOFF_IMPLEMENTATION.md` (this file).

### Modified files

- `backend/models/schemas.py`
  - Added optional `downbeat_times` to `AudioAnalysisResult`.
  - Fixed stale comments.

- `backend/stages/stage1_audio.py`
  - `analyze_audio(..., clip_length)` supports 10/20/30 s window and duration handling.
  - Mood LLM model now from `GROQ_MOOD_MODEL` (default `openai/gpt-oss-20b`). Retired `llama3-8b-8192` removed.
  - Added feature-based fallback `_feature_mood` when the mood LLM fails.
  - Populates `downbeat_times = beat_times[::4]`.
  - Groq client now created lazily/only when key exists.

- `backend/utils/prompt_builder.py`
  - `build_storyboard_prompt(..., frame_plan=...)` adds a "DIRECTOR FRAME PLAN" section from `frame_plan.summary_for_prompt()`.
  - Prompt now states the actual clip length and frame/scene count instead of hardcoded 30 s.
  - Quality mode wording fixed (img2img chain, not "fresh text_to_image").
  - Template token braces fixed so output contains single `{character_anchor}`.
  - New structure requirements.
  - Verified: prompt builds for fast and quality with 10 s plan; contains "DIRECTOR FRAME PLAN" and "10-second".

- `backend/stages/stage2_storyboard.py`
  - `generate_storyboard(..., clip_length=None, density=None, frame_plan=...)` builds the plan inside, passes it to prompt builder.
  - New `_apply_frame_plan(storyboard, frame_plan, generation_mode, audio_data, anchor)`:
    - forces LLM content onto planned slots,
    - assigns scene ids 1..N and frame ids 1..M,
    - overwrites types, timestamps, bounds, hold durations,
    - reuses LLM content by id then by order,
    - fills safe non-empty defaults,
    - picks valid transitions,
    - clamps continuation strength 0.50–0.88,
    - fast mode: continuations have full_prompt, no modifier_prompt/strength,
    - quality mode: continuations have modifier_prompt + strength, full_prompt=None.
  - Calls `validate_storyboard()` after applying the plan.
  - Old `_enforce_frame_distribution` / `_rebalance_frame_timestamps` still exist in the file but are no longer used.
  - CLI updated with `--clip-length`, `--density`; default style `none`.
  - **Fixed during testing:** added `from director import default_transition` inside `_apply_frame_plan` (it was only imported inside `generate_storyboard`).
  - Verified with a fake AudioAnalysisResult and deliberately wrong LLM JSON: fast and quality both pass; `validate_storyboard()` returned `[]`.

- `backend/job_manager.py` (rewritten)
  - Jobs saved to `temp/<job_id>/job.json` (atomic replace) after state/log/progress changes.
  - `JobState` adds `resumable`, `params`, `progress`.
  - New/changed API: `create_job(job_id, params=None)`, `update_job(...)`, `report_frame_progress(job_id, completed_frames, total_frames, avg_seconds_per_frame=None, elapsed_seconds=None)`, `mark_interrupted`, `load_jobs_from_disk(mark_orphans=True)`, `list_jobs(limit=100)`.
  - Jobs left as `running`/`pending` at reload become `interrupted` + `resumable`.
  - `_jobs_root()` reads env `OUTPUT_DIR` (default `./temp`).
  - Frame progress stores `completed_frames`, `total_frames`, `avg_seconds_per_frame`, `eta_seconds`.
  - `list_jobs()` returns summaries with style, mode, clip_length, density, frame counts, ETA, start time, etc. (plus whatever follows line 359).

- `backend/stages/stage3_images.py` (rewritten)
  - Per-frame checkpoint at `temp/<job_id>/generation_progress.json`; restore with `resume=True`.
  - `FrameGenerationError` raised on frame failure; **no grey placeholder fallback**.
  - Reference image failure raises.
  - Seed fix `_random_or_user_seed` (seed 0 handled).
  - Continuation strength clamped 0.50–0.88 (`CONTINUATION_STRENGTH_MIN/MAX`), default 0.60.
  - Records actual continuation prompt.
  - Reports frame progress to job manager.

- `backend/stages/stage4_video.py` (rewritten)
  - `build_video(..., clip_length=None, interpolation=True)`.
  - Mood grade safe when grade is `None` (fixes `neutral_cinematic` crash).
  - Placeholder missing frame raises instead of substituting.
  - Animated transitions over `TRANSITION_SECONDS`; push-in zoom ramp.
  - FFmpeg interpolation inside same scene only.
  - Temp audio in job dir.
  - **Not yet runtime-tested** (ffmpeg absent in sandbox).

- `backend/pipeline.py` (rewritten)
  - New params: `clip_length`, `density`, `interpolation`, `resume`.
  - `FrameGenerationError` → job `interrupted` (resumable).
  - Stage 4 failure → `interrupted`.
  - New `resume_pipeline(job_id)`.
  - Default mode `quality`.
  - Saves job params (audio path, style, mode, clip length, density, etc.).

- `backend/main.py`
  - `/generate` accepts `clip_length`, `density`, `interpolation` with validation.
  - Job params saved.
  - `/config` returns clip/density/interpolation options + `ffmpeg_available`.
  - New endpoints: `GET /jobs`, `GET /jobs/{job_id}/frames/{frame_number}`, `POST /jobs/{job_id}/resume`.
  - `load_jobs_from_disk()` at startup.
  - `/test/stage1` accepts `clip_length`.
  - `/test/stage2` accepts `clip_length`, `density`, default mode `quality`; validates and passes through.
  - **Fixed indentation error** in `/test/stage2` after editing.
  - `py_compile` passed after fix. Route list/import not yet verified (test was interrupted).

- `backend/comfyui_client.py`
  - Default `COMFYUI_MODEL` → `meinamix_v12Final.safetensors`.

- `backend/models/comfyui_registry.py`
  - `sd15` continuation strength 0.45 → 0.55.

- `backend/recover_job.py` (rewritten thin wrapper)
  - CLI: `cd backend && python3 recover_job.py <job_id> [audio_path]`.
  - Calls `load_jobs_from_disk`, then `pipeline.resume_pipeline(job_id)`.
  - Old custom recovery/placeholder code removed.

- `requirements.txt`
  - Added `google-generativeai==0.8.6`.

- `.env.example`
  - Added `GEMINI_API_KEY`, `GROQ_MOOD_MODEL`, clip/density/interpolation defaults, `USE_COMFYUI=true`, `GENERATION_MODE=quality`.

- `frontend/index.html`
  - Clip length picker (10s / 20s / 30s) with `clipLength` state; wired to `AudioSlicer` constructor window, `cropAudio()`, `previewSlice()`, file duration check, slicer display and info text, and `/generate` (`clip_length`).
  - Frame density picker (light / standard / dense / max) with `density` state; removes old `maxFrames` slider (`maxFrames` and `updateFrameCount` references = 0). Shows approximate image count.
  - Interpolation checkbox (`interpToggle`, default on), sends `interpolation=true|false`.
  - Smart-params bypass fix: `selectModel(key, modelInfo, markDefaultsTouched=true)`; auto-select in `loadModels()` passes `false`, so model defaults do not mark fields touched on page load. Uses `backendConfig.comfyui_model_key` if present.
  - Defaults aligned: quality denoise 0.82 / continuation 0.60; fast 0.75 / 0.55. Comments updated to 0.50–0.88 clamp. Quality mode description no longer says "FLUX Kontext".
  - Progress panel: thumbnails strip (`#thumbsStrip`) loading `/jobs/{id}/frames/{n}`, ETA label (`#progressEta`), structured progress override in Stage 3; ETA and thumbs updated in `updateThumbsAndEta(job)`.
  - Interrupted job: polling stops, resume panel appears (`#resumePanel`, `showResumePanel`, `hideResumePanel`, `resumeCurrentJob()` calls `POST /jobs/{id}/resume` and resumes polling). Failed job with `resumable` also shows resume.
  - Jobs list panel (`#jobsPanel`, `#jobsList`) with `loadJobs()`, `openJob(id)`, `resumeJobFromList(id)`; refreshed on init and after job end. `openJob` loads the full job and shows video results if available.
  - `showResults` tabs fix: only passes `jobData` as artifacts if it has `storyboard` or `frameset`; otherwise fetches full `/jobs/{id}`.
  - `resetStages()` clears thumbs/ETA and starts fresh.
  - `initApp()` applies `backendConfig` defaults (clip/density/interpolation), loads jobs; removed duplicate `loadModels()`.
  - JS checked with `node --check` — syntax OK.

### Not modified (docs still need update)

- `CURRENT_STATE.md`
- `README.md`
- `HANDOFF.md` (old file)

## Checks Already Done

- `python3 -m py_compile` on all edited backend files: passed (last full run before stage2 import fix; stage2 fixed line then imported successfully in venv).
- `director.build_frame_plan`: passed all 12 cases (10/20/30 × 4 densities), prints counts:
  - 10s: light 5, standard 10, dense 20, max 50
  - 20s: 10 / 20 / 40 / 100
  - 30s: 15 / 30 / 60 / 150
- Prompt builder: passed for fast and quality with director plan.
- Stage 2 `_apply_frame_plan`: passed with wrong LLM output; frame ids/timestamps/types/holds mapped; strengths clamped; no "None" in prompts; fast and quality both valid; `validate_storyboard` returned `[]`.
- Frontend inline JS: `node --check` passed.

## Not Yet Checked

- Full app start/import and route registration for `backend/main.py` (test was interrupted by user; no code error seen).
- `job_manager` persistence test in venv (test harness used a wrong attribute `jm.OUTPUT_DIR`; use `os.environ["OUTPUT_DIR"] = tmpdir` and `_jobs.clear()` for the test).
- `stage3_images` runtime (needs ComfyUI; import may attempt a health check unless `USE_COMFYUI=true`/`COMFYUI_HOST` points to a closed local port).
- `stage4_video` runtime and FFmpeg interpolation (FFmpeg is **not installed** in the sandbox; MoviePy/OpenCV were installed in `.venv` for import checks but no video was rendered).
- Real API keys (Gemini, Groq) and ComfyUI are unavailable. No end-to-end run was done.
- Frontend UI was not opened in a browser. Layout, buttons, thumbnails, resume flow and jobs list need checking in the UI.

## Sandbox Notes

- `.venv` was created in workspace with light deps: `pydantic==2.13.5`, `google-generativeai==0.8.6`, `requests==2.32.5`, `Pillow==11.3.0`, `python-dotenv==1.2.1`, `numpy==2.0.2`, `scipy==1.13.1`, `fastapi==0.128.8`, `python-multipart==0.0.20`, `opencv-python-headless`, `moviepy==2.2.1`.
- Heavy deps (`librosa`, `whisper`, `groq`) were stubbed in tests, not installed. `torch` was avoided.
- FFmpeg binary is not available.
- To run the real backend use Python 3.12 and install full `requirements.txt` (includes `torch`, `openai-whisper`, `librosa`, `moviepy`, etc.); run from `backend/` because imports are flat (`from director import ...`, `from stages...`).

## Remaining Work for Next Model

1. Run the app once with full deps (or at least import `main` with stubs) and confirm all routes:
   `/generate`, `/config`, `/jobs`, `/jobs/{job_id}`, `/jobs/{job_id}/frames/{frame_number}`, `/jobs/{job_id}/resume`, `/stream/{job_id}`, `/download/{job_id}`, `/test/stage1`, `/test/stage2`.
2. Check `job_manager` reload behavior with a temp `OUTPUT_DIR` (orphan `running`/`pending` → `interrupted`, `resumable=True`; `list_jobs()` fields).
3. Verify `main.py` calls to `pipeline.run_pipeline` / `resume_pipeline` match their current signatures, and saved job `params` keys match what `resume_pipeline` reads.
4. Check `stage3_images.py` checkpoint restore path and that `FrameGenerationError` is raised/imported consistently in `pipeline.py`.
5. Check `stage4_video.py` with real FFmpeg and MoviePy 2.2.1 (the sandbox installed MoviePy 2.x; project code may target 1.x API — check imports/method names).
6. Open the frontend in a browser and test: clip length switch (including slicer window), all 4 density buttons, interpolation toggle, upload/generate flow, thumbnail strip, ETA, interrupted/resume panel, jobs list open/resume. Confirm `/jobs/{id}/frames/{n}` auth/URL matches `API_BASE` (`http://localhost:8000` fallback).
7. Confirm `generateVideo` sends `clip_length`, `density`, `interpolation`; backend `/generate` expects those exact names. Confirm `testStage2` fields match `/test/stage2`.
8. Consider removing the unused old `_enforce_frame_distribution` / `_rebalance_frame_timestamps` functions in `stage2_storyboard.py`.
9. Update docs: `CURRENT_STATE.md`, `README.md`, `HANDOFF.md` with new features, env vars (`GEMINI_API_KEY`, `GROQ_MOOD_MODEL`, `CLIP_LENGTH`, `DENSITY`, `INTERPOLATION`, `USE_COMFYUI`, `GENERATION_MODE`), new endpoints, resume flow, density table, and FFmpeg requirement.
10. Optional cleanups: inline `__import__("interpolation")` and `__import__("time")` in `main.py` can be normal imports.
