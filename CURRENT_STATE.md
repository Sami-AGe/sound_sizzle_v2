# AUDIOSTORY — CURRENT_STATE.md
# v39 (2026-12-23) — Director timeline, clip length 10/20/30, density budget, interpolation, resumable jobs, new UI
# v38 (2026-12-23) — Major Quality Mode overhaul + Smart param handling + Tempo octave fix
# v37 (2026-12-23) — Complete documentation sync with actual codebase
# v36 (2026-11-21) — README.md complete overhaul reflecting current architecture
# v35 (2026-11-02) — Bug 18 fix: ComfyUI 400 Bad Request (HF model IDs ignored in model param)
# v34 (2026-10-31) — Model swap to gemini-3.5-flash-lite; doc cleanup; e2e pipeline test passed
# v33 (2026-10-16) — Task I plan added (Groq→Gemini 2.0 Flash migration); Bug 17 (TPM partial fix); 250-line cap removed
# v32 (2026-10-16) — Task G: Continuation strength + scene pacing fix; user test findings
# v31 (2026-10-16) — Precedence-based unique moment clustering, frame distribution fix, startup diagnostics
# v30 (2026-10-16) — Unique moment keyframe detection, simplified visual language, FRAME_DELAY=8.0
# v29 (2026-10-16) — Bug 15+16 fixes, Stage 3 verified, Tasks 1-5/A-F complete
# READ THIS FIRST. Only read HANDOFF.md for historical context on a specific decision.

---

## ⚠️ API CALL BUDGET — READ BEFORE TOUCHING ANYTHING
- Do not read a file unless you are about to edit it.
- Do not launch exploration agents. Use `grep -n` with line ranges instead.
- Do not re-verify completed tasks. Tasks 1–7 and A–F are committed.
- Pattern: grep for insertion point → write the change → import-check → done.

---

## Status Snapshot

| Task | Status | Commit |
|------|--------|--------|
| Task 1 — guidance_scale, 0.22→0.45, Bug 6–10 | ✅ DONE | a515d1d, 1e996b1 |
| Task 2 — beat-first frame timing (beat_utils.py) | ✅ DONE | ce09a68 |
| Task 3 — /stream endpoint + download fix | ✅ DONE | |
| Task 4 — model registry + browser model selection | ✅ DONE | beb7887 |
| Task A — Prompt order (environment first) | ✅ DONE | Confirmed working in user test |
| Task B — Black frames fix (stage4_video.py) | ✅ DONE | |
| Task C — character_anchor: null guard | ✅ DONE | |
| Task D — FRAME_DELAY fix (fresh env read + log line) | ✅ DONE | Confirmed working in user test |
| Task E1 — Default/max frames → 30 | ✅ DONE | |
| Task E2 — Optimal parameter suggestions panel | ✅ DONE | |
| Task F — Keyframe uses text_to_image, continuation uses prev frame | ✅ DONE | Confirmed working |
| Task 5 — Style LoRA + mood system | ✅ DONE | lora_registry.py, MOOD_GRADES |
| Task 6 — Real browser test | ⬜ **PENDING** | |
| Task 7 — Frontend professionalism + audio fixes + slicer preview | ✅ DONE | |
| Task G — Continuation strength + scene pacing | ✅ DONE | 0.50–0.88, 6–8 scenes, 8–12 word anchor |
| **Task H — Storyboard-driven scene transitions** | ✅ DONE | Committed 9225f6c |
| **Task I — Migrate Stage 2 LLM: Groq → Gemini 3.5-flash-lite** | ✅ DONE | Committed fd9ddb2 |
| **Task J — Quality Mode overhaul (img2img inheritance chain)** | ✅ DONE | Uncommitted (this session) |
| **Task K — Smart param submission (cfTouched tracking)** | ✅ DONE | Uncommitted (this session) |
| **Task L — Tempo octave correction (Stage 1)** | ✅ DONE | Uncommitted (this session) |
| **Task M — Director timeline, clip length, density, interpolation, resume, UI** | ✅ DONE | v39, commit `8e23db5` + fix commit |

---

## ✨ v39 (2026-12-23) — Director timeline + resumable jobs + new UI

Pushed to a separate repository: `https://github.com/Sami-AGe/sound_sizzle_v2` (branch `main`).
The old v38 code stays in `https://github.com/Sami-AGe/sound_sizzle_fyp` (main at `628f0e2`).
Detailed change list: `HANDOFF_IMPLEMENTATION.md`.

### What is new
- **Clip length 10 / 20 / 30 s** chosen in the UI (`clip_length`), default from `CLIP_LENGTH` env.
- **Director (`backend/director.py`)**: code decides scene/frame timestamps, ids, types, hold durations.
  The LLM only writes what each frame shows. First frame at 0.0 s, one KEYFRAME per scene, at least 2 frames per scene.
- **Density budget**: `light` 0.5, `standard` 1, `dense` 2, `max` 5 images per second.
  Images per clip: 10 s = 5/10/20/50; 20 s = 10/20/40/100; 30 s = 15/30/60/150.
- **Frame interpolation**: FFmpeg `minterpolate` between two generated frames, **inside one scene only**.
  Uses `ffmpeg` from PATH, or MoviePy's bundled binary (`imageio-ffmpeg`) when PATH has none.
  If FFmpeg is missing, Stage 4 holds the image (no crash).
- **Resumable jobs**: every job state is saved to `temp/<job_id>/job.json`; frame progress is saved to
  `temp/<job_id>/generation_progress.json`. A failed frame or server restart marks the job `interrupted`
  with `resumable=true`. No grey placeholder images. Resume continues from the last finished frame
  (Quality mode continues the img2img chain from that frame).
- **New endpoints**: `GET /jobs`, `GET /jobs/{job_id}/frames/{n}`, `POST /jobs/{job_id}/resume`.
  `/config` now returns clip/density/interpolation options and `ffmpeg_available`.
- **Frontend**: clip length picker, density picker, interpolation toggle, frame thumbnails, live ETA,
  interrupted/resume panel, jobs list (open/resume). Old max-frames slider removed.
- **Stage 1**: mood model from `GROQ_MOOD_MODEL` (default `openai/gpt-oss-20b`), feature-based mood fallback,
  `downbeat_times` (every 4th beat) added to `AudioAnalysisResult`.
- **Stage 4**: MoviePy 2 API (`image_transform`), animated transitions over their duration, safe mood grade when
  the mood has no grade, temp audio inside the job folder.

### Follow-up fixes after the first real 10 s job (c8bb91cc) — commits `d7c8a3d`, `8acc74b`
The user ran a real 10 s, 1 img/s (standard), quality-mode job. Director plan, order, timestamps, holds,
transitions and Stage 4 effects were correct. The images were wrong (3 different characters, only
close-up faces, white round background). Fixes:
- **Keyframe camera and pose were dropped.** Stage 3 built the keyframe prompt from `full_prompt` only;
  `camera_angle` and `subject_pose` from the storyboard never reached ComfyUI. Storyboard asked for wide
  and medium shots; all images were close-up portraits. Now both fields are added first in the prompt
  (`_compact_prompt` in `backend/stages/stage3_images.py`).
- **Keyframe denoise ignored the model settings.** `job.json` had no denoise (UI sends it only when the
  user changes it), so the hard-coded `KEYFRAME_DENOISE_DEFAULT = 0.82` was used. At 0.82 img2img rebuilds
  from noise and loses the face. `_resolve_generation_params()` now uses the model registry values
  (MeinaMix: keyframe 0.55, continuation 0.70) when the UI sends none. Fallback default lowered to 0.65.
- **White round background.** The reference prompt had no background text. Now asks for
  "full body, neutral standing pose, centered, facing forward, plain dark gray studio background"
  (`backend/stages/stage2_storyboard.py`). Negative prompt now bans white/blank background, circular
  frame, border, picture frame.
- **Prompts were at the CLIP limit.** SD1.5/MeinaMix (CLIP) reads at most 75 tokens; the frame 1 prompt
  was 56 words (about 75+ tokens) with repeated style tags ("ghibli style, painterly, soft" twice) and
  conflicting colors ("vibrant colors" + "desaturated blues"). New `_compact_prompt()` in Stage 3:
  - drops duplicate tags,
  - order: shot and pose, character anchor, scene and light, style, palette,
  - hard budget `PROMPT_WORD_BUDGET = 55` words,
  - used by quality keyframes, quality continuations and fast mode,
  - server console prints the word count for each prompt.
  The long storyboard text stays in the JSON.
- Checked with a fake ComfyUI client: keyframe prompt starts with "wide shot, eye level, standing,
  three-quarter view", contains the character anchor, keyframe strength 0.55, continuation strength from
  the storyboard, prompt 55 words or less; `py_compile` passed. Real ComfyUI output is not checked yet.

### Deferred
- Loop mode (not built).
- Better audio analysis with Demucs + All-In-One (not built).
- Character identity: img2img alone still drifts. Next real step is an IP-Adapter or a character LoRA.

### Verified in sandbox (2026-12-23)
- `main.py` imports, all routes registered, `/config` output correct (with librosa/whisper/groq stubbed).
- `job_manager`: persist, reload, orphan `running` → `interrupted`/resumable, `list_jobs` summaries.
- Stage 3 with a fake ComfyUI client: fast and quality, checkpoint after every frame, failure stops with
  `FrameGenerationError` and no placeholder, resume of an interrupted quality job only generates the missing frames.
- Stage 4 with MoviePy 2.1 + bundled FFmpeg: rendered a 10 s 1080×1080 30 fps MP4 with audio, with and without
  FFmpeg interpolation.
- Not verified: real ComfyUI, Gemini, Groq, browser UI, and full 30 s rendering in one process (sandbox memory limit).

---

## ✅ User Test Confirmed Working (2026-10-16)

Real user test: Quality mode, Cyberpunk Anime style, 30 frames, 8s FRAME_DELAY.
Job a57815dc. Full console log and storyboard JSON inspected.

**CONFIRMED WORKING:**
- Task A (prompt order): All three keyframe full_prompts start with environment ✅
  - Scene 1 KF: "Rain-soaked neon alley with flickering holographic signs..."
  - Scene 2 KF: "Rooftop overlooking neon cityscape, rain falling..."
  - Scene 3 KF: "Collapsed cybernetic market street bathed in deep red strobes..."
- Task F (keyframe/continuation logic): Keyframes generated with text_to_image, scenes look distinct ✅
  - Frame 1: Rain alley, teal/green atmosphere, full body shot
  - Frame 11: Rooftop cityscape, pink/magenta neon, medium shot
  - Frame 21: Dark red machinery, intense close-up, red strobes
- Task D (FRAME_DELAY): "GPU cooldown: sleeping 8.0s before next frame..." visible in every frame ✅
- FRAME_DELAY value: 8.0s confirmed correct
- GPU cooldown: confirmed firing between every frame
- Total generation time: 2264s for 30 frames (confirms ~67s/frame including 8s sleep)
- No black frames reported in this run ✅
- character_anchor NOT null in this run — character_anchor object present with all fields ✅
- short_anchor_text: "turquoise-haired cyber rebel" (generated by LLM)

**CONFIRMED NOT WORKING — Task G required:**
- Continuation strengths: 0.17–0.35 (too low, invisible in video)
- Scene count: only 3 scenes for 30 seconds (should be 6–8)
- Frames per scene: 9–10 (should be 3–5)
- Character inconsistency between scenes (different hair/outfit each keyframe)
- short_anchor_text too vague ("turquoise-haired cyber rebel" → 4 words → model ignores it)

---

## ✅ Task G — Continuation strength + scene pacing (DONE)

**Files edited:** `backend/utils/prompt_builder.py`, `backend/stages/stage2_storyboard.py`

### Fix 1 — Continuation strength: 0.15–0.45 → 0.50–0.88

Replaced old strength ranges in `QUALITY_MODE_FRAME_INSTRUCTIONS`:
- Subtle motion: 0.50–0.60 (was 0.15–0.22)
- Moderate motion: 0.65–0.75 (was 0.22–0.35)
- Strong motion: 0.75–0.88 (was 0.35–0.45)
- Added CRITICAL warning: values below 0.50 are INVISIBLE in video
- Schema example updated: `"strength": 0.22` → `"strength": 0.65`

### Fix 2 — Scene pacing: 3 scenes → 6–8 scenes

Added `SCENE PACING RULES — CRITICAL` block to FRAME DISTRIBUTION INSTRUCTIONS:
- Target: 1 keyframe every 3–5 seconds
- For 30s audio: 6–8 scenes (was 3)
- Each scene: 1 keyframe + 2–4 continuations (3–5 frames total)
- Rationale: more scenes with fewer frames = dynamic video vs. slideshow

### Fix 3 — short_anchor_text: 3-5 words → 8-12 words with specific colors

Updated in both `FAST_MODE_JSON_SCHEMA`, `QUALITY_MODE_JSON_SCHEMA`, and `stage2_storyboard.py`:
- Old: `"3-5 word identity tag, e.g. 'green-haired hero, energy powers'"`
- New: `"8-12 word visual description with exact colors and clothing..."`
- Format: `[hair color+style] hair, [eye color] eyes, [main clothing], [key trait]`
- Example: `'teal bob hair, amber eyes, black trench coat, pink circuit patterns'`

### Fix 4 — Frame distribution enforcement (Stage 2)

`_enforce_frame_distribution()` in `stage2_storyboard.py` now:
- Pads **every** scene to `target_per_scene` frames (previously only scenes with < 3 frames)
- Creates specific motion prompts: "character's head turns slightly right, weight shifts to right leg"
- Snaps keyframe timestamps to nearest unique moment (within 1.5s)
- Rebalances timestamps monotonically across scenes

**Verification:**
- `from utils.prompt_builder import build_storyboard_prompt` → OK
- `from stages.stage2_storyboard import generate_character_anchor` → OK

---

## ✅ Task H — Storyboard-driven scene transitions (DONE — committed in 9225f6c)

**Problem resolved:** Stage 2 computed `transition_from_previous` on each Scene, but Stage 4 ignored it — applying generic amplitude-based flash/glitch on every scene boundary.

**Implementation (choice (a) — copy from Scene to GeneratedFrame):**
1. `models/schemas.py` — added `transition_from_previous: Optional[str]` to `GeneratedFrame` (line 135)
2. `stages/stage3_images.py` — carries `scene.transition_from_previous` onto keyframe `GeneratedFrame` objects (both fast and quality paths, 3 insertion points: lines 253, 278, 521)
3. `stages/stage4_video.py` — added `apply_scene_transition()` with four transition types (line 280):
   - `glitch_cut` → chromatic aberration + slice displacement (intensity 0.9), quick fade-out
   - `hard_cut` → instant frame replacement (no crossfade)
   - `flash_cut` → white flash synchronized to onset (0.25s fade)
   - `dissolve` → linear crossfade with previous scene's last frame (tracked via `prev_scene_last_frame`)
4. `build_video()` loop calls `apply_scene_transition()` at scene boundaries (`is_first_of_scene`, line 175)
5. `previous_scene_last_frame` updated after each frame render (line 227) for dissolve crossfade

**Verification:** grep confirms `transition_from_previous` present in schemas.py:135, stage3_images.py:253/278/521, and `apply_scene_transition` defined at stage4_video.py:280 with call at line 176.

**Transition Selection Logic (from prompt_builder.py):**
- Onset at HIGH energy → `glitch_cut`
- Beat change without onset → `hard_cut`
- Low energy scene change → `dissolve`
- Major drop (loudest onset) → `flash_cut`

---

## ✅ Task I — Migrate Stage 2 LLM: Groq → Gemini (DONE)

**Why:** Groq's `openai/gpt-oss-120b` had an 8K TPM hard cap per request. Every storyboard call hit it (8417 tokens > 8000 limit). Even after Bug 17 trims it still risked 413 errors.
Gemini 2.0 Flash: 1M TPM, 32K per request, 1500 req/day — 413 becomes impossible.
Quality is better for structured creative JSON. Native JSON mode eliminates "Unterminated string" truncation failures permanently.

**Model used:** `gemini-3.5-flash-lite` (free tier, no credit card required)
- 1500 req/day (vs 50 req/day on 3.8-flash)
- 8192 max output tokens (vs 32K on 3.8-flash)
- Native JSON mode via `response_mime_type="application/json"`
API key: Added to `.env` as `GEMINI_API_KEY` (from https://aistudio.google.com/apikey)

### Implementation completed:
1. **SDK installed:** `google-generativeai` v0.8.6 in venv
2. **Client replaced:** `from groq import Groq` → `import google.generativeai as genai`
3. **Both API calls replaced:**
   - `generate_character_anchor()` — uses `model.generate_content()` with `response_mime_type="application/json"`
   - `generate_storyboard()` — uses `model.generate_content()` with `response_mime_type="application/json"`
4. **Parameters updated:** `max_tokens=5500` → `max_output_tokens=8192` (removed TPM limit)
5. **Native JSON mode:** `response_mime_type="application/json"` ensures structured output
6. **Prompt size limits removed:** No more `significant_beats[:15]` or `lyrics[:100]` truncation needed

### Verification:
- ✅ `google-generativeai` installed in venv
- ✅ `GEMINI_API_KEY` in `.env`
- ✅ Both Groq calls in `stage2_storyboard.py` replaced (generate_character_anchor + generate_storyboard)
- ✅ `grep -n "groq\|client\."` returns nothing in stage2_storyboard.py
- ✅ Import check passes: `from stages.stage2_storyboard import generate_storyboard` → OK
- ⚠️ Quick API test timed out (network/API key validation needed for full test)
- ✅ Stage 1 STILL uses Groq for Whisper transcription — `GROQ_API_KEY` kept in `.env`

### Note on deprecated package:
The `google.generativeai` package used shows a FutureWarning that it is deprecated in favor of `google.genai`.
This is a low-priority follow-up for future work.

### Files touched
- `backend/stages/stage2_storyboard.py` — both API calls replaced, all docstrings updated
- `.env` — GEMINI_API_KEY added (GROQ_API_KEY retained for Stage 1 Whisper)
- venv — google-generativeai installed

### Files NOT touched
- `pipeline.py`, `main.py`, all other stages, frontend — zero changes needed

---

## ✅ Task J — Quality Mode Overhaul: img2img Inheritance Chain (DONE — uncommitted)

**Root cause (job 1b0db6d8):** Quality mode had silently regressed. Key bugs found:
1. **Reference image had NO character** — LLM's `subject_reference_prompt` contained literal `{{character_anchor}}` token, producing a landscape
2. **Keyframes were fresh text2img** — not img2img from reference, so character identity lost
3. **Continuation prompts ~9 words** — only "modifier + trigger", no character, no scene context
4. **UI globals bulldozed per-frame strengths** — storyboard motion-scaled strengths ignored
5. **`seed or 0` collapse** — `None`/`-1` both mapped to seed 0, every keyframe identical
6. **Brace-count drift** — `{{character_anchor}}` in prompts shipped raw to CLIPTextEncode
7. **Metadata lied** — `strength_used` logged UI override (0.75) not actual storyboard strength

### Fix A — `resolve_prompt_tokens()` robust brace handling (stage3_images.py:105-133)
- Regex matches `{{token}}`, `{token}`, `{ token }`, `{{ token }}` — any brace/whitespace mix
- Prevents raw `{{character_anchor}}` from reaching ComfyUI

### Fix B — `resolve_reference_prompt()` prefers code-built anchor (stage3_images.py:136-158)
- Priority 1: `anchor.reference_prompt` from Stage 2 Call 1 (programmatically built: `"neutral standing pose, {full_anchor_text}, facing forward, {trigger_word} style, illustration"`)
- Priority 2: `storyboard.subject_reference_prompt` (LLM) — only fallback, token-resolved first
- Job 1b0db6d8 proved LLM writes scene-flavored prompts with unresolved tokens

### Fix C — Keyframes = img2img FROM REFERENCE (stage3_images.py:463-517)
- Was fresh `text_to_image` → now `image_to_image(reference_image_data, ...)`
- Strength ~0.82 (`KEYFRAME_DENOISE_DEFAULT`): scene forms while identity persists
- This was the original quality-mode design; code had silently regressed

### Fix D — Continuation strength priority FLIPPED (stage3_images.py:538-546)
- **Storyboard per-frame motion-scaled strength wins** (Gemini emits: subtle head turn → low, big gesture → high)
- UI `denoise_continuation` only applies when storyboard frame has NO strength of its own
- Old chain let UI globals bulldoze them on every frame
- Backend clamps storyboard strength to 0.10–0.60 range for safety

### Fix E — Explicit seed resolution (stage3_images.py:484-494, comfyui_client.py:250-261)
- User override > scene_seed > deterministic per-scene seed from job_id
- `_resolve_seed()` in comfyui_client: `None`/negative → random; `0` stays explicit 0
- Fixes `seed or 0` mapping both `None` and `-1` to seed 0

### Fix F — Accurate metadata recording (stage3_images.py:605-633)
- `prompt_used` records POST-resolution prompt (no raw `{{token}}` in frameset.json)
- `strength_used` records ACTUALLY applied strength per frame
- Previously logged UI keyframe override for every frame type

### Parameter changes:
- `CONTINUATION_DENOISE_DEFAULT = 0.35` (was 0.45) — subtle end of motion scale
- `KEYFRAME_DENOISE_DEFAULT = 0.82` (unchanged)
- Quality mode is now the **primary workflow** with full img2img inheritance chain:
  Reference → Keyframe (img2img from reference) → Continuation 1 (img2img from keyframe) → Continuation 2 (img2img from cont1) ...

---

## ✅ Task K — Smart Param Submission: cfTouched Tracking (DONE — uncommitted)

**Problem:** Frontend sent ALL ComfyUI params on every request, including stale HTML defaults. This bulldozed storyboard-driven per-frame values (motion-scaled continuation strengths, keyframe denoise 0.82) with every API call.

**Solution:** Track which fields user actually edited; only send touched fields.

### Frontend changes (index.html):
- `cfTouched` object tracks: steps, guidance, denoise, denoiseContinuation, width, height, seed, sampler, scheduler
- `markTouched(field)` called on every input `onchange`/`oninput`
- `generateVideo()` only appends to FormData if `cfTouched[field] === true`
- **Exception:** `denoiseContinuation` only sent if user explicitly edits it — storyboard per-frame strengths take priority in quality mode
- **Model selection** marks as touched: steps, guidance, denoise, width, height, sampler, scheduler (NOT denoiseContinuation)
- Default mode changed to **Quality** (`generationMode = 'quality'`)
- Quality defaults updated: `cfDenoiseContinuation` = 0.35 (matches backend)
- Label clarification: "Denoise (continuations — empty = storyboard decides)"
- Lite polling: `/jobs/{id}?lite=1` omits ~130KB JSON artifacts on 2s polls

### Backend changes (main.py):
- `/jobs/{job_id}?lite=1` returns only status, current_stage, logs, result — omits audio_data, storyboard, frameset

---

## ✅ Task L — Tempo Octave Correction (Stage 1) (DONE — uncommitted)

**Problem:** librosa often locks onto double- or half-time tempo. Job 1b0db6d8's audio reported 234.9 BPM (beat spacing 0.255s) where real tempo was ~117 BPM. Inflated number fed Gemini's storyboard prompt ("Tempo: 235 BPM") and mood detection.

**Fix** (stage1_audio.py:179-190):
```python
_orig_tempo = tempo
while tempo > 180:
    tempo /= 2.0
while tempo < 60:
    tempo *= 2.0
if abs(tempo - _orig_tempo) > 0.1:
    print(f"[Stage 1] Tempo octave-folded: {_orig_tempo:.1f} → {tempo:.1f} BPM")
```
Folds tempo into 60–180 BPM range (actual music production range).

---

## ✨ v38 (2026-12-23) — Major Quality Mode Overhaul + Smart Params + Tempo Fix

**What was done this session:**
- **Quality mode completely rewritten** as primary workflow with img2img inheritance chain
- **Smart parameter submission** prevents stale defaults from overriding storyboard intelligence
- **Tempo octave correction** ensures BPM fed to LLM is musically meaningful
- **Job manager log cap** (400 entries) prevents memory bloat
- **Seed resolution** fixes `seed or 0` collapse
- **Prompt token resolution** handles all brace variants robustly
- **Frontend defaults** switched to Quality mode with correct denoiseContinuation (0.35)

---

## Paths & Stack

| Thing | Value |
|-------|-------|
| Project root | `/Users/syedsunny/sound_sizzle_fyp/` |
| Backend cwd | `backend/` |
| Venv python | `/Users/syedsunny/sound_sizzle_fyp/.venv/bin/python3` |
| ComfyUI | `http://192.168.1.10:8188` (Windows PC on LAN, `--listen 0.0.0.0` flag) |
| Start server | `cd backend && FRAME_DELAY=8.0 /Users/syedsunny/.venv/bin/python3 -m uvicorn main:app --reload --port 8001` |
| Frontend URL | `http://localhost:8001/app/` |
| API docs | `http://localhost:8001/docs` |

---

## Key Fixed Bugs (do not re-fix)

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
| Bug 17 | TPM partial fix: `significant_beats[:30]` → `[:15]` and lyrics `[:300]` → `[:100]` in `prompt_builder.py` — reduces prompt size by ~400 tokens but does NOT fully solve 413 errors; Task I (Gemini) is the real fix |
| Bug 18 | **ComfyUI 400 Bad Request on text_to_image**: `stage3_images.py` passed HuggingFace model IDs (`stabilityai/stable-diffusion-3-medium`, `black-forest-labs/FLUX.1-Kontext-dev`) as `model` param to `ComfyUIClient.text_to_image()`. The recent commit (fd9ddb2) made `model` take precedence over `ckpt_name`, causing ComfyUI to receive invalid checkpoint names. Fixed in `comfyui_client.py`: `model` param now ignored if it contains "/" (HuggingFace model ID format), falling back to `ckpt_name` kwarg or `COMFYUI_MODEL` env var. |
| **Bug 19** | **Quality mode reference image characterless** — LLM `subject_reference_prompt` had unresolved `{{character_anchor}}` token. Fixed: `resolve_reference_prompt()` prefers code-built anchor.reference_prompt (Task J, Fix B) |
| **Bug 20** | **Quality keyframes were fresh text2img** — lost character identity. Fixed: keyframes now `image_to_image` from reference at 0.82 (Task J, Fix C) |
| **Bug 21** | **Continuation prompts lacked context** — ~9 words, no character/scene. Fixed: inject `short_anchor_text` + `color_palette` in code (Task J, Fix C) |
| **Bug 22** | **UI globals bulldozed per-frame strengths** — storyboard motion-scaled strengths ignored. Fixed: strength priority flipped, storyboard wins (Task J, Fix D) |
| **Bug 23** | **Seed collapse to 0** — `seed or 0` mapped None/-1 to 0. Fixed: `_resolve_seed()` in comfyui_client (Task J, Fix E) |
| **Bug 24** | **Brace-count drift** — `{{character_anchor}}` shipped raw to CLIPTextEncode. Fixed: regex in `resolve_prompt_tokens()` matches all variants (Task J, Fix A) |
| **Bug 25** | **Tempo double/half detection** — librosa 235 BPM → real 117 BPM. Fixed: octave folding into 60-180 range (Task L) |
| **Bug 26** | **Duplicate frame_ids** — LLM restarts at 1 per scene. Fixed: global renumber 1..N in Stage 2 (stage2_storyboard.py:344-355) |
| **Bug 27** | **Metadata lied** — `strength_used` logged UI override not actual. Fixed: records applied strength per frame (Task J, Fix F) |

---

## Key Files

```
backend/
  main.py                  — FastAPI (/generate, /stream, /models, /styles, /health, /config, /jobs/{id}?lite=1)
  pipeline.py              — orchestrates stages 1–4
  comfyui_client.py        — ComfyUI HTTP client + workflow builder (_resolve_seed, text_to_image, image_to_image)
  job_manager.py           — thread-safe JobState registry + log_progress (MAX_LOG_ENTRIES=400)
  stages/
    stage1_audio.py        — librosa + Whisper (unique_moments, mood detection, tempo octave correction)
    stage2_storyboard.py   — Gemini LLM storyboard (dual-call: anchor + full plan, global frame_id renumber)
    stage3_images.py       — image generation (Fast/Quality; Quality = img2img chain with Fixes A-F)
    stage4_video.py        — MoviePy assembly (6 beat-synced effects + Task H transitions)
    beat_utils.py          — beat-aligned timing (DONE, do not touch)
  models/
    schemas.py             — Pydantic models (AudioAnalysisResult, Storyboard, GeneratedFrame, etc.)
    lora_registry.py       — style + mood defs (STYLE_LORAS, MOOD_GRADES)
    comfyui_registry.py    — checkpoint registry with optimal params
  utils/
    prompt_builder.py      — mode-aware storyboard prompts (Task G: strength 0.50–0.88)
    audio_utils.py         — audio feature interpolation helpers
frontend/
  index.html               — full UI (upload, slicer, style picker, params, cfTouched tracking, lite polling)
```

---

## Actual Visual Styles (from lora_registry.py)

| Style Key | Display Name | LoRA File | Trigger Word | Weight |
|-----------|-------------|-----------|--------------|--------|
| `none` | Default | None | "" | 0 |
| `mha` | My Hero Academia | `AnimeKiss.safetensors` | `anime style, vibrant` | 0.75 |
| `ghibli` | Studio Ghibli | `bluestyle-000005.safetensors` | `ghibli style, painterly, soft` | 0.7 |
| `cyberpunk_anime` | Cyberpunk Anime | `Cyberpunk_Anime-10.safetensors` | `cyberpunk, neon lights, futuristic` | 0.8 |

**⚠️ Use these exact keys** — NOT `mha_anime`, `cyberpunk`, `lofi_pastel`, etc. (those were old/removed)

---

## Actual ComfyUI Models (from comfyui_registry.py)

| Model Key | Display Name | Filename | Steps | Guidance | Denoise (KF) | Denoise (Cont) | Sampler | Scheduler |
|-----------|-------------|----------|-------|----------|--------------|----------------|---------|-----------|
| `meinamix` | MeinaMix V12 | `meinamix_v12Final.safetensors` | 20 | 7.0 | 0.55 | 0.70 | euler | normal |
| `sd15` | Stable Diffusion 1.5 | `v1-5-pruned-emaonly-fp16.safetensors` | 20 | 7.5 | 0.70 | 0.45 | euler | normal |

---

## Actual Mood Grades (from lora_registry.py)

| Mood | Stage 2 Direction | Stage 4 Grade |
|------|-------------------|---------------|
| `neutral` | — | None |
| `neutral_cinematic` | Cinematic pacing, wide shots, deliberate camera angles | None |
| `energetic` | Fast cuts, dynamic poses, high contrast lighting | Sat 1.3, Bri 1.1, Shift [1.05, 1.0, 0.95] |
| `melancholic` | Slow pacing, long holds, muted tones, rain or fog | Sat 0.75, Bri 0.9, Shift [0.9, 0.95, 1.1] |
| `euphoric` | Warm light floods, wide smiles, upward camera angles | Sat 1.4, Bri 1.15, Shift [1.1, 1.05, 0.9] |
| `tense` | Tight close-ups, low angles, harsh shadows | Sat 1.1, Bri 0.85, Shift [1.1, 0.95, 0.9] |
| `dark_intense` | (alias → tense) | Same as tense |

---

## Stage 1 Output — AudioAnalysisResult

```python
AudioAnalysisResult(
    duration: float,
    tempo: float,                    # Octave-folded to 60-180 BPM
    beat_times: List[float],
    onset_times: List[float],
    rms_values: List[float],           # normalized 0-1
    rms_timestamps: List[float],
    spectral_centroid_mean: float,
    spectral_centroid_over_time: List[float],
    chroma_mean: List[float],          # 12 values
    mfcc_mean: List[float],            # 13 values
    zero_crossing_rate: float,
    transcript: Optional[str],
    detected_mood: str,                # one of VALID_MOODS
    energy_sections: List[dict],       # [{start, end, avg_energy, label}]
    spectral_flux: Optional[List[float]],
    novelty_scores: Optional[List[float]],
    unique_moments: Optional[List[dict]]  # [{timestamp, energy, brightness, description}]
)
```

---

## Stage 2 Output — Storyboard

```python
Storyboard(
    generation_mode: GenerationMode,   # FAST | QUALITY
    main_story: str,
    total_scenes: int,
    scenes: List[Scene],
    # Fast mode fields
    character_anchor: Optional[CharacterAnchor],
    style_anchor: Optional[str],
    emotional_arc: Optional[EmotionalArc],
    # Quality mode fields
    subject_description: Optional[str],
    subject_reference_prompt: Optional[str],  # Overwritten with code-built anchor.reference_prompt
)

Scene(
    scene_id: int,
    scene_seed: Optional[int],         # Fast mode: seed for all frames in scene
    start_time: float,
    end_time: float,
    narrative: str,
    setting: str,
    mood: str,
    color_palette: str,
    transition_from_previous: str,     # glitch_cut | hard_cut | flash_cut | dissolve
    frames: List[FrameDirective],      # frame_ids globally unique 1..N
)

FrameDirective(
    frame_id: int,                     # Global 1..N across ALL scenes
    timestamp: float,
    type: FrameType,                   # KEYFRAME | CONTINUATION
    hold_duration: Optional[float],    # beat-aligned
    # KEYFRAME only:
    full_prompt: Optional[str],
    visual_state: Optional[str],
    subject_pose: Optional[str],
    camera_angle: Optional[str],
    lighting: Optional[str],
    # CONTINUATION only:
    modifier_prompt: Optional[str],    # 2-15 words, static end-state
    strength: Optional[float],         # 0.50–0.88 (motion-scaled by Gemini)
    what_changes: Optional[str],
)
```

---

## Stage 3 Output — GeneratedFrameSet

```python
GeneratedFrameSet(
    job_id: str,
    style_name: str,
    reference_image_path: Optional[str],  # Quality mode only
    frames: List[GeneratedFrame],
    total_frames: int,
    generation_mode: str,                 # "fast" | "quality"
)

GeneratedFrame(
    frame_id: int,
    timestamp: float,
    type: FrameType,
    image_path: str,
    duration: float,
    hold_duration: Optional[float],
    scene_id: int,
    prompt_used: str,                    # POST-resolution (no raw {{token}})
    strength_used: Optional[float],      # ACTUALLY applied strength
    transition_from_previous: Optional[str],  # Task H: from Scene for scene-boundary effects
)
```

---

## Stage 4 Output — FinalVideo

```python
FinalVideo(
    job_id: str,
    output_path: str,
    duration: float,
    total_frames_used: int,
    effects_applied: List[str],         # e.g. ["beat_flash", "glitch", "scene_transition:glitch_cut"]
    audio_source: str,
)
```

---

## Quality Mode img2img Inheritance Chain (Task J)

```
Stage 2 Call 1 → anchor.reference_prompt (code-built: "neutral standing pose, {full_anchor_text}, facing forward, {trigger_word} style, illustration")
       ↓
Stage 3: resolve_reference_prompt() → picks code-built over LLM storyboard.subject_reference_prompt
       ↓
REFERENCE IMAGE ← text_to_image(anchor.reference_prompt)  [SD3-Medium]
       ↓
KEYFRAME 1 ← image_to_image(reference, keyframe_prompt, strength=0.82)  [FLUX.1-Kontext]
       ↓
CONT 1 ← image_to_image(keyframe1, modifier_prompt + anchor.short_anchor_text + color_palette, strength=storyboard.strength_clamped)  [FLUX.1-Kontext]
       ↓
CONT 2 ← image_to_image(cont1, modifier_prompt + anchor.short_anchor_text + color_palette, strength=storyboard.strength_clamped)
       ↓
... (chain continues: each frame img2img from PREVIOUS frame)
       ↓
KEYFRAME 2 ← image_to_image(reference, keyframe2_prompt, strength=0.82)  [NEW SCENE from reference]
       ↓
... (continues)
```

**Key principles:**
- Reference image carries locked character pixels (code-built prompt guarantees character presence)
- Keyframes are img2img FROM REFERENCE at ~0.82 — new scene forms, identity persists
- Continuations are chained img2img from PREVIOUS frame — pixel inheritance
- Continuation prompt = `modifier_prompt + ", " + anchor.short_anchor_text + ", " + scene.color_palette + ", " + style_trigger`
- Continuation strength = storyboard per-frame strength (motion-scaled by Gemini), clamped 0.10–0.60; UI default only used if storyboard has none
- Keyframe strength = UI `denoise` override or `KEYFRAME_DENOISE_DEFAULT` (0.82)

---

## Beat-Synced Effects (Stage 4)

All effects driven by Stage 1 audio data via `audio_utils.py` helpers:

| Effect | Trigger | Parameters |
|--------|---------|------------|
| Beat Flash | Keyframe + energy | `strength = min(0.7, energy * 0.9)`, first 3 sub-frames |
| Glitch | Onset (within 80ms) | `intensity = energy * 0.6`, chromatic aberration + slice displacement, first 5 sub-frames |
| Push-in Zoom | Last continuation before keyframe/scene boundary | Progressive 1.05→1.12 over frame duration |
| Color Grade | Every frame | Warm/cool by brightness, saturation boost at high energy |
| Vignette | Energy < 0.35 | `strength = 0.6 - energy`, dark oval |
| Zoom Punch | Onset + energy > 0.8 | Instant zoom 1.06→1.0 over 8 sub-frames |

---

## Scene Transitions (Task H)

| Type | Description | Implementation |
|------|-------------|----------------|
| `glitch_cut` | Chromatic aberration + slice displacement, quick fade-out | `apply_glitch(intensity=0.9)` blended over 0.3s |
| `hard_cut` | Instant frame replacement | No blending, progress < 0.5 → prev, > 0.5 → current |
| `flash_cut` | White flash synchronized to onset | `apply_flash(strength=1.0→0.0)` over 0.25s |
| `dissolve` | Linear crossfade with previous scene's last frame | `cv2.addWeighted(prev, 1-alpha, current, alpha, 0)` |

Carried via: `Scene.transition_from_previous` → `GeneratedFrame.transition_from_previous` (keyframes only) → `apply_scene_transition()` at `is_first_of_scene`.

---

## Frame Distribution Logic

```
max_frames = 30 (default)
num_scenes = 6–8 (determined by determine_scene_count())
target_per_scene = ceil(max_frames / num_scenes)  # min 3

# Enforcement in _enforce_frame_distribution():
1. Fallback keyframe for empty scenes
2. Snap keyframe timestamps to unique moments (within 1.5s)
3. Pad each scene to target_per_scene with continuations:
   - Specific motion: "character's head turns slightly right, weight shifts to right leg"
   - Strength: 0.75 (moderate)
   - Timestamps distributed from keyframe to scene_end
4. Rebalance timestamps monotonically
```

---

## Smart Parameter Submission (Task K)

**Frontend (index.html):**
- `cfTouched` tracks: steps, guidance, denoise, denoiseContinuation, width, height, seed, sampler, scheduler
- Only touched fields sent to `/generate`
- `denoiseContinuation` ONLY sent if user explicitly edits it (storyboard per-frame strengths take priority)
- Model selection marks touched: steps, guidance, denoise, width, height, sampler, scheduler (NOT denoiseContinuation)
- Default mode: **Quality** (img2img inheritance chain)
- Lite polling: `/jobs/{id}?lite=1` — omits ~130KB JSON artifacts on 2s polls

**Backend (main.py):**
- `/jobs/{job_id}?lite=1` returns only status, current_stage, logs, result

---

## How To Update This File
Run `git log --oneline` before declaring anything done.
Do NOT truncate, summarize, or drop any section to save space — completeness beats brevity.
Add new task sections in full. Do not collapse completed tasks into one-liners.
Next session prompt:
"Read CURRENT_STATE.md first. Only read HANDOFF.md for historical context on a specific decision."