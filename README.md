# AudioStory

> Transform short audio clips (30 seconds max) into beat-synced AI-generated video stories.

AudioStory takes a short audio clip, analyzes its emotional and rhythmic structure, generates an AI-written storyboard, produces stylized images with consistent characters, and syncs visual effects to the audio's beats and drops. The user chooses the clip length (10, 20 or 30 seconds), the frame density and whether FFmpeg interpolation fills the gaps between generated images.

## Quick Start

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Configure API keys
cp .env.example .env  # then edit .env with your keys

# 3. Start the backend API (ComfyUI must be running on COMFYUI_HOST with --listen)
cd backend && FRAME_DELAY=8.0 ../.venv/bin/python3 -m uvicorn main:app --reload --port 8001

# 4. Open the frontend
# Visit http://localhost:8001/app/ for the UI
# Or use the API directly at http://localhost:8001/docs
```

FFmpeg is needed for frame interpolation. `ffmpeg` on PATH is used first; if there is none, the bundled `imageio-ffmpeg` binary that ships with MoviePy is used. Without FFmpeg the video is still built (images are held, not interpolated).

---

## How It Works

```
Audio Clip (10 / 20 / 30 s)
    ↓ Stage 1: Audio Analysis (librosa + Whisper)
    Tempo, beats, onsets, RMS energy, spectral centroid, mood, transcription, downbeats, unique moments
    ↓ Stage 2: Storyboard Generation (Gemini 3.5-flash-lite, dual-call)
    Director (code) decides scene/frame timestamps, ids, types and hold durations for the chosen
    clip length and density. Call 1: locked character anchor. Call 2: only what each frame shows.
    ↓ Stage 3: Image Generation (ComfyUI local — primary, checkpointed / resumable)
    Fast mode:   ALL frames → text-to-image (checkpoint, seed-locked per scene)
    Quality mode: Reference image + img2img chain (pixel inheritance, strength 0.50–0.88)
    Every finished frame is saved to temp/<job_id>/generation_progress.json. No grey placeholders.
    ↓ Stage 4: Video Assembly (OpenCV + FFmpeg + MoviePy v2)
    FFmpeg minterpolate inside each scene only (never across scene cuts),
    per-scene feeling colour mood + slow camera moves + animated scene transitions
    + one short effect at the major audio moments
    → 1080×1080 MP4 video output
```

---

## Architecture

| Stage | Component | Stack |
|-------|-----------|-------|
| 1 | Audio Analysis | librosa + Whisper (Groq API) |
| 2 | Storyboard | **Gemini 3.5-flash-lite** (native JSON mode, 1500 req/day free tier) |
| 3 | Image Generation | **ComfyUI** (local, `--listen 0.0.0.0:8188`) — SD3-Medium (txt2img) + FLUX.1-Kontext (img2img) |
| 4 | Video Assembly | OpenCV (effects) + FFmpeg (interpolation) + MoviePy v2 (composition) |
| Backend API | FastAPI | Python 3.9+ |
| Frontend | HTML/CSS/JS | Vanilla JS (no framework), served at `/app/` |

### Dual-Mode Generation

| Mode | Method | Consistency | Best For |
|------|--------|-------------|----------|
| **Fast** | Every frame = text-to-image (SD3-Medium) | Character Anchor tokens + scene seed | Speed, lower VRAM, consistent style |
| **Quality** | Reference image + img2img chain (FLUX.1-Kontext) | Pixel inheritance: Reference → Keyframe → Cont1 → Cont2... | Maximum visual fidelity, smooth motion, character lock |

**Quality mode is now the primary workflow** (default in frontend). The img2img inheritance chain:
1. **Reference image** — `text_to_image` from code-built anchor prompt (guarantees character)
2. **Keyframes** — `image_to_image` from reference at strength ~0.82 (new scene, identity persists)
3. **Continuations** — chained `image_to_image` from previous frame (pixel-perfect inheritance)
4. Each continuation carries `short_anchor_text` + `color_palette` in prompt for context

Smart parameter submission (`cfTouched` tracking): Frontend only sends ComfyUI params the user actually edited. Storyboard-driven per-frame continuation strengths (motion-scaled by Gemini) take priority over UI defaults.

---

## Visual Styles

Defined in `backend/models/lora_registry.py`. Each style maps to a `.safetensors` LoRA file in ComfyUI's `models/loras/` directory.

| Style Key | Display Name | Trigger Word | LoRA File | Weight | Description |
|-----------|-------------|--------------|-----------|--------|-------------|
| `none` | Default | — | — | 0 | No style LoRA — standard anime illustration |
| `mha` | My Hero Academia | `anime style, vibrant` | `AnimeKiss.safetensors` | 0.75 | Shonen anime style, bold dynamic action |
| `ghibli` | Studio Ghibli | `ghibli style, painterly, soft` | `bluestyle-000005.safetensors` | 0.7 | Soft painterly aesthetic, whimsical nature |
| `cyberpunk_anime` | Cyberpunk Anime | `cyberpunk, neon lights, futuristic` | `Cyberpunk_Anime-10.safetensors` | 0.8 | Neon-lit urban, rain-slicked streets |

Styles include Stage 2 direction hints and negative prompts for the storyboard LLM.

---

## Mood Grades

Detected in Stage 1, drives Stage 2 narrative direction and Stage 4 color grading.

| Mood | Stage 2 Direction | Stage 4 Color Grade |
|------|-------------------|---------------------|
| `neutral` | — | None |
| `neutral_cinematic` | Cinematic pacing, wide shots, deliberate angles | None |
| `energetic` | Fast cuts, dynamic poses, high contrast | Saturation 1.3, Brightness 1.1, Warm shift |
| `melancholic` | Slow pacing, long holds, muted tones, rain/fog | Saturation 0.75, Brightness 0.9, Cool shift |
| `euphoric` | Warm light floods, wide smiles, upward angles | Saturation 1.4, Brightness 1.15, Warm shift |
| `tense` | Tight close-ups, low angles, harsh shadows | Saturation 1.1, Brightness 0.85, Red shift |
| `dark_intense` | (alias → tense) | Same as tense |

---

## ComfyUI Checkpoint Models

Defined in `backend/models/comfyui_registry.py`. Each entry maps to a `.safetensors` file in ComfyUI's `models/Stable-diffusion/`.

| Model Key | Display Name | Filename | Optimal Steps | Guidance | Denoise (KF) | Denoise (Cont) | Sampler | Scheduler | Notes |
|-----------|-------------|----------|---------------|----------|--------------|----------------|---------|-----------|-------|
| `meinamix` | MeinaMix V12 | `meinamix_v12Final.safetensors` | 20 | 7.0 | 0.55 | 0.70 | euler | normal | Anime/manga, excellent character consistency (SD 1.5) |
| `sd15` | Stable Diffusion 1.5 | `v1-5-pruned-emaonly-fp16.safetensors` | 20 | 7.5 | 0.70 | 0.55 | euler | normal | Base SD 1.5, use with LoRAs |

Frontend auto-fills these parameters when a model is selected.

---

## Project Structure

```
sound_sizzle_fyp/
├── backend/
│   ├── main.py                      # FastAPI entry point (/generate, /jobs, /stream, /models, /styles, /health, /config)
│   ├── pipeline.py                  # Orchestrates Stages 1–4 + resume_pipeline(job_id)
│   ├── director.py                  # Timeline owner: build_frame_plan() → scene/frame ids, timestamps, holds; density limits
│   ├── interpolation.py             # FFmpeg minterpolate between two images (inside one scene only), bundled-ffmpeg fallback
│   ├── comfyui_client.py            # ComfyUI HTTP client + workflow builder (text_to_image, image_to_image)
│   ├── job_manager.py               # Thread-safe job registry, persisted to temp/<job_id>/job.json; resume/orphan handling
│   ├── recover_job.py               # CLI wrapper: resume a job from temp/ (calls pipeline.resume_pipeline)
│   ├── models/
│   │   ├── schemas.py               # Pydantic data contracts (AudioAnalysisResult, Storyboard, GeneratedFrame, etc.)
│   │   ├── lora_registry.py         # Style + mood definitions, LoRA metadata, Stage 2/4 direction
│   │   └── comfyui_registry.py      # Checkpoint registry with optimal generation parameters
│   ├── stages/
│   │   ├── stage1_audio.py          # librosa analysis + Whisper transcription + mood (Groq + feature fallback) + downbeats
│   │   ├── stage2_storyboard.py     # Gemini dual-call storyboard; maps LLM content onto the director frame plan
│   │   ├── stage3_images.py         # Fast/Quality image generation via ComfyUI, per-frame checkpoint, resume, no placeholders
│   │   ├── stage4_video.py          # Interpolation inside scenes + beat-synced effects + transitions + mood grade
│   │   └── beat_utils.py            # Beat-aligned frame durations (do not modify)
│   └── utils/
│       ├── prompt_builder.py        # Mode-aware storyboard prompts (Fast/Quality schemas, director frame plan)
│       └── audio_utils.py           # Energy/brightness/onset interpolation helpers
├── frontend/
│   └── index.html                   # Full UI: upload, clip length, density, interpolation, style, params, progress, resume, jobs list
├── .env                             # API keys + runtime config (see below)
├── requirements.txt
├── CURRENT_STATE.md                 # Living task/bug tracker (read first)
├── HANDOFF_IMPLEMENTATION.md        # Detailed v39 change handoff
└── README.md
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Service info |
| `GET` | `/health` | Health check (ComfyUI connectivity, active jobs, registered models) |
| `GET` | `/config` | Current backend config for frontend (mode, model, clip/density/interpolation options, `ffmpeg_available`) |
| `GET` | `/styles` | List available visual styles with metadata |
| `GET` | `/models` | List available ComfyUI checkpoints with optimal params |
| `POST` | `/generate` | Run full pipeline (multipart: audio, style, mode, clip_length, density, interpolation, gen_params) |
| `GET` | `/stream/{job_id}` | Stream completed video for inline playback |
| `GET` | `/download/{job_id}` | Download generated video |
| `GET` | `/jobs` | List persisted jobs, newest first (summaries for the jobs list) |
| `GET` | `/jobs/{job_id}` | Get job details, artifacts, logs, JSON files (`?lite=1` omits heavy JSON) |
| `GET` | `/jobs/{job_id}/frames/{n}` | Frame image `frame_{n:03d}.png` for the progress thumbnails |
| `POST` | `/jobs/{job_id}/resume` | Resume an interrupted job from its last finished frame |
| `POST` | `/jobs/{job_id}/cancel` | Request cancellation of running job |
| `POST` | `/test/stage1` | Run only audio analysis (debug; accepts `clip_length`) |
| `POST` | `/test/stage2` | Run audio + storyboard generation (debug; accepts `clip_length`, `density`, `mode`) |

### Generate Request (multipart/form-data)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `audio` | file | Yes | Audio file (mp3/wav/m4a/ogg, clip window 10/20/30 s) |
| `style` | string | Yes | Style key: `none`, `mha`, `ghibli`, `cyberpunk_anime` |
| `mode` | string | No | `fast` or `quality` (default: `GENERATION_MODE` env, default `quality`) |
| `clip_length` | int | No | `10`, `20` or `30` seconds (default: `CLIP_LENGTH` env) |
| `density` | string | No | `alloc` (dynamic frame allocation, default), `light` (0.5 img/s), `standard` (1), `dense` (2), `max` (5) (default: `DENSITY` env) |
| `interpolation` | bool | No | `true` = FFmpeg `minterpolate` fills gaps inside each scene (default: `INTERPOLATION` env) |
| `max_frames` | int | No | Legacy target; the director plan (clip length × density) now decides the frame count |
| `steps` | int | No | Inference steps override |
| `guidance` | float | No | Guidance scale override |
| `width` | int | No | Image width override |
| `height` | int | No | Image height override |
| `denoise` | float | No | Denoise for keyframes (Quality mode) |
| `denoise_continuation` | float | No | Denoise for continuation frames (Quality mode) |
| `seed` | int | No | Generation seed (-1 = random) |
| `model` | string | No | ComfyUI checkpoint key: `meinamix`, `sd15` |
| `sampler` | string | No | ComfyUI sampler (e.g., `euler`, `dpmpp_2m`) |
| `scheduler` | string | No | ComfyUI scheduler (e.g., `normal`, `karras`) |

### Job Response

```json
{
  "job_id": "abc12345",
  "status": "processing",
  "message": "Generation started. Poll /jobs/{job_id} for progress.",
  "style": "cyberpunk_anime",
  "mode": "quality",
  "max_frames": null,
  "clip_length": 20,
  "density": "standard",
  "interpolation": true
}
```

### Job Status Response (`/jobs/{job_id}`)

```json
{
  "job_id": "abc12345",
  "status": "running",
  "current_stage": 3,
  "stage_progress_msg": "Generating images",
  "resumable": false,
  "params": {"style_key": "cyberpunk_anime", "clip_length": 20, "density": "standard", "interpolation": true},
  "progress": {"completed_frames": 5, "total_frames": 20, "avg_seconds_per_frame": 42.1, "eta_seconds": 631.5},
  "logs": [{"timestamp": "14:32:15", "message": "[Stage 3] Frame 5/20 saved ✓", "type": "success"}],
  "audio_data": {...},
  "storyboard": {...},
  "frameset": {...},
  "video_available": true,
  "video_size_bytes": 1234567
}
```

A job that fails on a frame or stops when the server restarts has status `interrupted` and `resumable: true`.
Call `POST /jobs/{job_id}/resume` to continue from the last finished frame. No placeholder images are written.

---

## Environment Variables

```env
# ── Required API Keys ──────────────────────────────────────────────────────
GEMINI_API_KEY=your_gemini_api_key          # From https://aistudio.google.com/apikey (Stage 2)
GROQ_API_KEY=your_groq_api_key              # From https://console.groq.com (Stage 1 mood; optional, feature fallback)
GROQ_MOOD_MODEL=openai/gpt-oss-20b          # Groq model for mood classification
HF_TOKEN=your_huggingface_token             # Fallback if USE_COMFYUI=false
FAL_KEY=your_fal_key                        # Unused, reserved for future

# ── ComfyUI Connection ─────────────────────────────────────────────────────
COMFYUI_HOST=http://192.168.1.10:8188        # Windows PC on LAN with --listen 0.0.0.0
USE_COMFYUI=true                            # true = ComfyUI (primary), false = HF Inference API
COMFYUI_MODEL=meinamix_v12Final.safetensors # Default checkpoint filename

# ── HuggingFace Models (fallback when USE_COMFYUI=false) ───────────────────
HF_PROVIDER=replicate                       # HF Inference provider
TEXT_TO_IMAGE_MODEL=stabilityai/stable-diffusion-3-medium
IMAGE_TO_IMAGE_MODEL=black-forest-labs/FLUX.1-Kontext-dev

# ── Generation Defaults ────────────────────────────────────────────────────
CLIP_LENGTH=30                              # 10 | 20 | 30 seconds
DENSITY=alloc                               # alloc (director allocates, default) | light (0.5 img/s) | standard (1) | dense (2) | max (5)
INTERPOLATION=true                          # true = FFmpeg minterpolate inside each scene
GENERATION_MODE=quality                     # fast | quality
FRAME_DELAY=8.0                             # Seconds between frames (GPU thermal management)
WHISPER_MODEL_SIZE=base                     # tiny | base | small | medium
OUTPUT_DIR=./temp                           # Job output + saved job state (job.json)
MAX_AUDIO_DURATION=30                       # Hard limit on input audio
MAX_FRAMES=30                               # Legacy value; director plan decides the real count

# ── Base Model (legacy/unused) ─────────────────────────────────────────────
BASE_MODEL=stabilityai/stable-diffusion-2-1
```

---

## Key Features

### Director Timeline, Clip Length and Density (v39)
- **Clip length**: 10 / 20 / 30 seconds (`clip_length` in the UI and API, `CLIP_LENGTH` env).
- **Director (`backend/director.py`)**: code builds the frame plan from the audio analysis (drops, downbeats,
  energy changes). The LLM writes only what each frame shows. The plan fixes scene ids, frame ids, timestamps,
  types (`KEYFRAME` / `CONTINUATION`), scene bounds and hold durations. Stage 2 copies the LLM content onto
  these slots, clamps continuation strength to 0.50–0.88 and validates the storyboard.
- **Density budget** (`density` / `DENSITY` env):

| Density | Images per second | 10 s | 20 s | 30 s |
|---------|-------------------|------|------|------|
| `light` | 0.5 | 5 | 10 | 15 |
| `standard` | 1 | 10 | 20 | 30 |
| `dense` | 2 | 20 | 40 | 60 |
| `max` | 5 | 50 | 100 | 150 |
| `alloc` | up to 2 (ceiling) | up to 20 | up to 40 | up to 60 |

- **Dynamic frame allocation** (`alloc`, default): the LLM writes a scene outline (one action, action
  states, importance). Code gives a still scene 1 image and an action scene 2-8 images, and drops the
  weakest scenes when the budget is small.
- **Scene change and emotion**: each scene reads the lyric line sung in its time window. The scene gets
  a new place or clearly new shot, a feeling word (`emotion`), a slow camera move (`zoom_in`, `zoom_out`,
  `pan_left`, `pan_right`) and an insert shot with no character in the middle of the clip. Code keeps
  camera moves varied. A change of feeling group (for example sad to happy) uses `fade_black`.
  Stage 4 gives each scene a static colour mood from its feeling word and adds a 0.4 s fade-in from black.
  Flash/zoom effects still fire only at the major audio moments.
- **FFmpeg interpolation** (`interpolation` / `INTERPOLATION` env): `minterpolate` fills the frames between
  two generated images **inside one scene only**. It never interpolates across a scene cut. If FFmpeg is
  missing or fails, Stage 4 holds the image instead (no crash).

### Resumable Jobs and Long-Job Protection (v39)
- Job state is saved to `temp/<job_id>/job.json` after each change (atomic replace).
- Stage 3 saves each finished frame to `temp/<job_id>/generation_progress.json`.
- A failed frame, ComfyUI drop or server restart marks the job `interrupted` with `resumable: true`.
  No grey placeholder images are saved. Resume continues from the last finished frame; in Quality mode the
  img2img chain continues from that frame.
- Resume from the UI (Resume button in the interrupted panel or the jobs list) or `POST /jobs/{id}/resume`,
  or from the CLI: `cd backend && python3 recover_job.py <job_id>`.
- Jobs left as `running`/`pending` when the server starts again are marked `interrupted` and resumable.

### Character Consistency (Task A, C, F, G)
- **Locked anchor (Call 1)**: Single Gemini call generates hair, eyes, clothing, body, distinguishing traits
- **Short anchor (8–12 words)**: `teal bob hair, amber eyes, black trench coat, pink circuit patterns` — injected into every Fast mode prompt via `{character_anchor}` token
- **Full anchor**: Complete description used for Quality mode reference image generation
- **Fast mode**: Text-to-image with `{character_anchor}` token + scene seed locking for all frames in a scene
- **Quality mode**: Reference image + img2img with pixel inheritance from previous frame
- **Prompt order (Task A)**: Environment → Lighting → Style → `{character_anchor}` LAST (never lead with character)

### Beat-Synced Everything (Task D, beat_utils.py)
- Frame timestamps aligned to nearest beat via `compute_beat_aligned_frame_durations()`
- Frame hold durations computed from beat intervals
- 6 visual effects triggered by audio features:
  1. **Beat Flash** — white flash on keyframes (energy-driven, strength = min(0.7, energy × 0.9))
  2. **Glitch** — chromatic aberration + horizontal slice displacement (onset-driven, intensity = energy × 0.6)
  3. **Push-in Zoom** — progressive zoom before scene cuts (1.05→1.12 over frame duration)
  4. **Color Grade** — warm/cool + saturation boost (spectral centroid + energy driven)
  5. **Vignette** — dark oval vignette at low energy moments (strength = 0.6 - energy)
  6. **Zoom Punch** — instant zoom at high-energy onsets (energy > 0.8, zoom 1.06→1.0)

### Storyboard-Driven Scene Transitions (Task H)
Stage 2 declares `transition_from_previous` per scene; Stage 4 applies it at scene boundaries:

| Transition | Description | Parameters |
|------------|-------------|------------|
| `glitch_cut` | Chromatic aberration + slice displacement, quick fade-out | Intensity 0.9, duration 0.3s |
| `hard_cut` | Instant frame replacement (no crossfade) | — |
| `flash_cut` | White flash synchronized to onset | 0.25s fade |
| `dissolve` | Linear crossfade with previous scene's last frame | Uses `previous_scene_last_frame` |

Stage 3 copies `scene.transition_from_previous` onto keyframe `GeneratedFrame` objects; Stage 4 calls `apply_scene_transition()` at `is_first_of_scene`.

### Smart Scene Pacing (Task G)
- Target: 1 keyframe every 3–5 seconds → **6–8 scenes for 30s audio**
- Each scene: 1 keyframe + 2–4 continuations (3–5 frames total)
- Continuation strengths: **0.50–0.88** (enforced in prompt + validation)
  - Subtle motion (blink, breath, hair sway): 0.50–0.60
  - Moderate motion (arm raise, head turn, lighting shift): 0.65–0.75
  - Strong motion (body rotation, zoom, element change): 0.75–0.88
- Values below 0.50 are invisible in video — explicitly banned in prompt

### Unique Moment Keyframe Placement (v31)
- Stage 1 detects distinctive audio moments via combined novelty score:
  - Spectral flux (timbral change rate)
  - Energy deviation (local mean, last 5 frames — catches relative spikes)
  - Onset proximity (peaks near onsets)
- Precedence-based clustering: peaks within `min_scene_gap` grouped, only highest kept
- Stage 2 snaps keyframe timestamps to nearest unique moment
- Falls back to beat-aligned timestamps if no peaks found

### Frame Distribution Enforcement (v31)
- `_enforce_frame_distribution()` pads every scene to `target_per_scene` frames
- Previously only padded scenes with < 3 frames — now pads any scene below target
- Creates specific motion prompts for continuations: "character's head turns slightly right, weight shifts to right leg"
- Snap keyframe timestamps to unique moments when within 1.5s

---

## Usage

### CLI (from `backend/` directory)

```bash
# Full pipeline
python -m backend.pipeline /path/to/audio.mp3 cyberpunk_anime

# With overrides
CLIP_LENGTH=20 DENSITY=dense INTERPOLATION=true GENERATION_MODE=quality python -m backend.pipeline audio.mp3 mha

# Resume an interrupted job
cd backend && python3 recover_job.py <job_id>

# Individual stages (for debugging)
python -m backend.stages.stage1_audio audio.mp3 base
python -m backend.stages.stage2_storyboard audio.mp3 cyberpunk_anime --mode quality --clip-length 20 --density standard
python -m backend.stages.stage3_images audio.mp3 cyberpunk_anime
```

### API

```bash
# Generate video
curl -X POST "http://localhost:8001/generate" \
  -F "audio=@my_clip.mp3" \
  -F "style=cyberpunk_anime" \
  -F "mode=quality" \
  -F "clip_length=20" \
  -F "density=standard" \
  -F "interpolation=true"

# Poll job progress
curl "http://localhost:8001/jobs/abc12345?lite=1"

# Resume an interrupted job
curl -X POST "http://localhost:8001/jobs/abc12345/resume"

# List jobs
curl "http://localhost:8001/jobs"

# Download result
curl -O "http://localhost:8001/download/abc12345"

# Stream for inline playback
curl "http://localhost:8001/stream/abc12345"
```

### Frontend UI

Open `http://localhost:8001/app/` — features:
- **Audio upload** with drag/drop, format validation, duration display
- **Clip length picker**: 10 / 20 / 30 seconds (sets the audio slicer window and the request)
- **Frame density picker**: Light / Standard / Dense / Max with the approximate generated image count
- **Frame interpolation toggle**: FFmpeg fills gaps inside each scene (default on)
- **Audio slicer** for clips >30s: waveform canvas with draggable clip window, preview playback
- **Style gallery** with display name, description, LoRA preview
- **Generation mode toggle** (Fast/Quality) with badges — **Quality is default**
- **Advanced ComfyUI panel**: model cards (auto-fill optimal params), sampler, scheduler, steps, guidance, denoise (KF/continuation), width/height, seed
- **Smart param handling**: Only fields you edit are sent; storyboard per-frame continuation strengths take priority
- **Real-time progress** via `/jobs/{id}?lite=1` polling: stage pills, frame counter, generated frame thumbnails, live ETA from measured speed, log console (lite omits 130KB JSON artifacts)
- **Interrupted/resume panel**: shows when a job is interrupted or resumable; Resume continues from the last finished frame
- **Jobs list**: recent persisted jobs with status, style, clip length, density; open or resume a job
- **Video player** with custom controls: play/pause, scrubber, volume, fullscreen
- **Results panel**: story text, stats grid, tabs for Storyboard/Frameset/Job JSON inspectors
- **Developer console** with timestamped logs (info/success/warn/error)

---

## Development

```bash
# Install dependencies
pip install -r requirements.txt

# FFmpeg: install ffmpeg on PATH, or rely on MoviePy's bundled binary (imageio-ffmpeg)

# Install ComfyUI client deps (if not in requirements)
pip install websocket-client aiohttp

# Run import checks
cd backend && python -c "from pipeline import run_pipeline; print('OK')"

# Start dev server (with FRAME_DELAY for GPU thermal management)
cd backend && FRAME_DELAY=8.0 python -m uvicorn main:app --reload --port 8001

# View current task/bug status
cat CURRENT_STATE.md
```

### Running Stage Tests

```bash
# Stage 1 only
cd backend && python -m backend.stages.stage1_audio /path/to/audio.mp3 base

# Stage 1 + 2
cd backend && python -m backend.stages.stage2_storyboard /path/to/audio.mp3 cyberpunk_anime --mode fast --max-frames 30

# Stage 1-3
cd backend && python -m backend.stages.stage3_images /path/to/audio.mp3 cyberpunk_anime
```

---

## Requirements

- **Python 3.9+** (3.11+ recommended for Gemini SDK)
- **Gemini API key** (free tier: 1500 req/day on 3.5-flash-lite)
- **Groq API key** (free tier: for Whisper transcription only)
- **ComfyUI server** running on a Windows PC with GPU, accessible via ZeroTier (`--listen` flag)
  - Required checkpoints: `meinamix_v12Final.safetensors`, `v1-5-pruned-emaonly-fp16.safetensors`, SD3-Medium, FLUX.1-Kontext-dev
  - Required LoRAs: one per style (see `backend/models/lora_registry.py`)
- **HuggingFace token** (optional, fallback only)
- **ffmpeg** (for MoviePy video encoding)
- **ZeroTier** network for Mac→Windows ComfyUI connectivity

---

## Important Notes

| Topic | Detail |
|-------|--------|
| **Frame delay** | `FRAME_DELAY` is re-read from env **each frame** — restart server after changing `.env` |
| **Max frames** | Default 30. For 30s audio: 6–8 scenes × 3–5 frames = dynamic video, not slideshow |
| **Continuation strength** | 0.50–0.88 only. Below 0.50 = invisible. Prompt enforces this; validation warns. |
| **Character anchor** | Generated once (Call 1), frozen for entire pipeline. Short anchor = 8–12 words with exact colors. |
| **ComfyUI model param** | HuggingFace model IDs (containing `/`) are ignored; falls back to `ckpt_name` kwarg or `COMFYUI_MODEL` env |
| **Gemini model** | Currently `gemini-3.5-flash-lite` (1500 req/day). Was `gemini-3.8-flash` (50 req/day). |
| **Deprecated SDK** | `google.generativeai` shows FutureWarning; migrate to `google.genai` when possible. |
| **Style keys** | Use `mha`, `ghibli`, `cyberpunk_anime`, `none` — NOT `mha_anime`, `cyberpunk`, etc. |
| **ComfyUI defaults** | `USE_COMFYUI=false` in .env (currently using HF Inference API). Set to `true` for local ComfyUI. |
| **Quality mode default** | Frontend defaults to Quality (img2img inheritance chain). Fast = text2img only. |
| **Smart params** | Frontend only sends touched ComfyUI params; storyboard per-frame strengths take priority |
| **Tempo correction** | Stage 1 folds librosa tempo into 60–180 BPM range (fixes double/half-time detection) |

---

## Task Status (from CURRENT_STATE.md)

| Task | Status | Notes |
|------|--------|-------|
| Task 1 — guidance_scale, Bug 6–10 | ✅ Done | guidance 0.22→0.45, ComfyUI wiring |
| Task 2 — beat-first frame timing | ✅ Done | beat_utils.py, hold_duration wiring |
| Task 3 — /stream endpoint + download fix | ✅ Done | |
| Task 4 — model registry + browser model selection | ✅ Done | ComfyUI model cards in UI |
| Task A — Prompt order (environment first) | ✅ Done | Confirmed working in user test |
| Task B — Black frames fix | ✅ Done | Stage 4 placeholder substitution |
| Task C — character_anchor: null guard | ✅ Done | Stage 2 validation |
| Task D — FRAME_DELAY fix | ✅ Done | Fresh env read each frame + log line |
| Task E1 — Default/max frames → 30 | ✅ Done | |
| Task E2 — Optimal parameter suggestions panel | ✅ Done | Model cards auto-fill + suggestion banner |
| Task F — Keyframe=text2img, continuation=prev frame | ✅ Done | Confirmed working in user test |
| Task 5 — Style LoRA + mood system | ✅ Done | lora_registry + MOOD_GRADES |
| Task 6 — Real browser test | ⬜ **Pending** | |
| Task 7 — Frontend professionalism + audio fixes + slicer | ✅ Done | |
| Task G — Continuation strength + scene pacing | ✅ Done | 0.50–0.88, 6–8 scenes, 8–12 word anchor |
| Task H — Storyboard-driven scene transitions | ✅ Done | Commit 9225f6c (glitch_cut, hard_cut, flash_cut, dissolve) |
| Task I — Groq → Gemini migration | ✅ Done | Commit fd9ddb2, gemini-3.5-flash-lite, native JSON mode |
| **Task J — Quality Mode overhaul (img2img chain)** | ✅ Done | Reference→Keyframe→Cont chain, Fixes A-F |
| **Task K — Smart param submission (cfTouched)** | ✅ Done | Only touched params sent; storyboard strengths win |
| **Task L — Tempo octave correction (Stage 1)** | ✅ Done | Folds into 60–180 BPM range |

---

## Bug Fixes (Do Not Re-fix)

| Bug | Fix |
|-----|-----|
| Bug 6 | Global `frame_progress` counter (frame path overwriting) |
| Bug 7 | `/upload/image` with correct params |
| Bug 8 | `max_tokens=5500` in stage2 |
| Bug 9 | `pipeline.py` uses `progress_job_id` (job_id mismatch → /download 404) |
| Bug 10 | `guidance_scale=guidance` NameError fixed |
| Bug 11 | Whisper transcription block moved before mood detection |
| Bug 12 | `short_anchor_text` added to `FAST_MODE_JSON_SCHEMA` |
| Bug 13 | Transcript truncated to 300 chars; max_tokens reduced to 5500 |
| Bug 14 | Model/LoRA filenames updated to match actual ComfyUI server files |
| Bug 15 | Stage 4 `progress_job_id` NameError — replaced with `job_id` |
| Bug 16 | `COMFYUI_MODEL` default typo `meinmix_v12Final` → `meinamix_v12Final.safetensors` |
| Bug 17 | TPM partial fix: prompt trimming (significant_beats[:15], lyrics[:100]) |
| Bug 18 | ComfyUI 400 on text_to_image: ignore HF model IDs in `model` param (contains `/`) |

---

## License

MIT