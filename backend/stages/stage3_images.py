"""
AudioStory — Stage 3: Image Generation Engine

Walks through the storyboard frame by frame and generates images.

v2 dual-mode: Two independent code paths.
  Fast mode:    EVERY frame → text_to_image (checkpoint ckpt, seed-locked per scene)
                Consistency via Character Anchor tokens + scene seed
  Quality mode: Reference image + img2img chain (pixel inheritance)

Long-job protection:
  - Every finished frame is written to temp/<job>/generation_progress.json
  - Failures stop the job (FrameGenerationError). No grey placeholders are
    saved. The job is marked "interrupted" and can be resumed from the last
    finished frame.
  - resume=True skips frames already in the checkpoint and continues the
    Quality img2img chain from the last finished frame.
"""

import os
import re
import time
import json
import random
from PIL import Image

from comfyui_client import (
    ComfyUIClient, COMFYUI_MODEL,
    IPADAPTER_ENABLED, IPADAPTER_MODEL, IPADAPTER_WEIGHT,
)
from job_manager import log_progress, is_cancelled, report_frame_progress
from models.comfyui_registry import get_model, default_model_key
from models.lora_registry import STYLE_LORAS
from models.schemas import (
    Storyboard, GeneratedFrame, GeneratedFrameSet, FrameType,
)

# ─────────────────────────────────────────────────────────────────────────
# Client selection: ComfyUI (local) is now the default and only supported
# provider. HuggingFace Inference API remains available as a fallback
# if USE_COMFYUI=false and huggingface_hub is installed.
# ─────────────────────────────────────────────────────────────────────────
USE_COMFYUI = os.environ.get("USE_COMFYUI", "true").lower() == "true"

if USE_COMFYUI:
    print("[Stage 3] Using ComfyUI for image generation")
    client = ComfyUIClient()
else:
    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        raise ImportError(
            "huggingface_hub is not installed. Set USE_COMFYUI=true (default) "
            "or install huggingface_hub to use HuggingFace."
        )
    HF_TOKEN = os.environ.get("HF_TOKEN", "")
    PROVIDER = os.environ.get("HF_PROVIDER", "replicate")
    print("[Stage 3] Using HuggingFace Inference API")
    client = InferenceClient(token=HF_TOKEN, provider=PROVIDER)

# HuggingFace-style model IDs. In ComfyUI mode these are ignored by the client
# (IDs with '/') and the registry checkpoint name is used instead.
TEXT_TO_IMAGE_MODEL = os.environ.get(
    "TEXT_TO_IMAGE_MODEL", "stabilityai/stable-diffusion-3-medium"
)
IMAGE_TO_IMAGE_MODEL = os.environ.get(
    "IMAGE_TO_IMAGE_MODEL", "black-forest-labs/FLUX.1-Kontext-dev"
)

# ─────────────────────────────────────────────────────────────────────────
# Generation parameters
# ─────────────────────────────────────────────────────────────────────────
IMAGE_WIDTH = 768
IMAGE_HEIGHT = 768
GEN_STEPS = 20
GUIDANCE_SCALE = 7.5

# Quality-mode denoise defaults (applied when neither the UI nor the model
# registry supplies a value). Keyframes are img2img from the reference image.
# Values above ~0.70 rebuild the image from noise and lose the character
# (job c8bb91cc used 0.82 and got a new face in every scene).
KEYFRAME_DENOISE_DEFAULT = 0.55
CONTINUATION_DENOISE_DEFAULT = 0.50

# Continuation strength rule: 0.40-0.75. Higher values lose the character's
# face and clothes (the frame becomes a new drawing). Stage 4 now adds camera
# motion, so small pixel changes still read as visible motion.
CONTINUATION_STRENGTH_MIN = 0.40
CONTINUATION_STRENGTH_MAX = 0.75

# A keyframe starts a NEW scene. When IP-Adapter is ON it holds the character,
# so a higher keyframe denoise lets the new place, shot and light replace the
# plain studio look of the reference image. When IP-Adapter is OFF the model
# denoise stays, so the face does not change.
KEYFRAME_SCENE_CHANGE_DENOISE = float(
    os.environ.get("KEYFRAME_SCENE_CHANGE_DENOISE", "0.68")
)
# IP-Adapter weight on scene keyframes: slightly lower than on continuations,
# so the character stays the same but the new place can show.
IPADAPTER_KEYFRAME_WEIGHT = float(
    os.environ.get("IPADAPTER_KEYFRAME_WEIGHT", "0.65")
)

# Inter-frame delay for GPU thermal management. Re-read fresh from env each
# frame in both generation loops.
FRAME_DELAY = float(os.environ.get("FRAME_DELAY", "8.0"))
print(f"[Stage 3] FRAME_DELAY = {FRAME_DELAY}s — re-read fresh from env each frame; restart server if you change .env")


class FrameGenerationError(RuntimeError):
    """A frame (or reference image) failed after retries.

    The pipeline marks the job 'interrupted' and saves progress so the user
    can resume. No placeholder image is saved.
    """
    def __init__(self, frame_number: int, message: str):
        self.frame_number = frame_number
        super().__init__(f"Frame {frame_number} failed: {message}")


def build_negative_prompt() -> str:
    """Standard negative prompt for consistent quality."""
    return (
        "bad anatomy, deformed, ugly, blurry, low quality, watermark, "
        "text, signature, extra limbs, mutated, distorted face, "
        "inconsistent character, "
        "white background, blank background, circular frame, border, "
        "picture frame, "
        "photorealistic, photo, photograph, realistic, hyperrealistic, "
        "3d render, cgi, ultra detailed, 8k, 4k, hdr"
    )


NEGATIVE_PROMPT = build_negative_prompt()


# SD1.5 (MeinaMix) uses CLIP, which reads at most 75 prompt tokens. About
# 1.35 tokens = 1 word, so keep prompts at ~55 words. The end of a longer
# prompt is cut off by the model. Long storyboard text stays in the JSON.
PROMPT_WORD_BUDGET = 55


def _split_tags(text: str) -> list:
    """Splits a comma prompt into clean tags and drops repeats (case-insensitive)."""
    tags, seen = [], set()
    for chunk in (text or "").split(","):
        c = " ".join(chunk.split())
        if not c:
            continue
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        tags.append(c)
    return tags


def _trim_to_budget(tags: list, budget: int = PROMPT_WORD_BUDGET) -> list:
    """Keeps tags in order until the word budget is full."""
    kept, total = [], 0
    for tag in tags:
        n = len(tag.split())
        if kept and total + n > budget:
            continue
        kept.append(tag)
        total += n
    return kept


def _compact_prompt(text: str, anchor=None, lead_tags=None, tail_tags=None,
                    budget: int = PROMPT_WORD_BUDGET):
    """Shortens a prompt to the CLIP budget and puts the character early.

    Order: lead tags (shot, pose), character anchor, scene text, tail tags
    (style, palette). The anchor is near the front so it is never cut off.
    Returns (prompt, word_count).
    """
    anchor_tags = []
    if anchor is not None and getattr(anchor, "short_anchor_text", None):
        anchor_tags = _split_tags(anchor.short_anchor_text)
    anchor_pieces = {t.lower() for t in anchor_tags}

    ordered = [t for t in (lead_tags or []) if t and str(t).strip()]
    ordered.extend(anchor_tags)
    for tag in _split_tags(text):
        if tag.lower() in anchor_pieces:
            continue
        ordered.append(tag)
    ordered.extend(t for t in (tail_tags or []) if t and str(t).strip())

    prompt = ", ".join(_trim_to_budget(_split_tags(", ".join(ordered)), budget))
    return prompt, len(prompt.split())


def resolve_prompt_tokens(raw_prompt: str, anchor) -> str:
    """
    Substitutes {character_anchor} and {style_anchor} tokens in frame prompts.
    Robust against brace-count drift: {{token}}, {token}, { token }, {{ token }}.
    """
    if not raw_prompt:
        return raw_prompt
    substitutions = {
        "character_anchor": anchor.short_anchor_text if anchor else "",
        "style_anchor": anchor.style_anchor if anchor else "",
    }
    resolved = raw_prompt
    for token, value in substitutions.items():
        pattern = re.compile(r"\{\{\s*" + token + r"\s*\}\}|\{\s*" + token + r"\s*\}")
        resolved = pattern.sub(value, resolved)
    return resolved


def resolve_reference_prompt(storyboard, anchor) -> str:
    """Builds the reference-image prompt for Quality mode.

    Priority:
    1. The code-built anchor.reference_prompt from Stage 2 Call 1.
    2. storyboard.subject_reference_prompt (LLM) — token-resolved fallback.
    3. full_anchor_text.
    """
    code_built = getattr(anchor, "reference_prompt", None) if anchor else None
    if code_built:
        return resolve_prompt_tokens(code_built, anchor)
    llm_prompt = getattr(storyboard, "subject_reference_prompt", None)
    if llm_prompt:
        return resolve_prompt_tokens(llm_prompt, anchor) if anchor else llm_prompt
    return getattr(anchor, "full_anchor_text", "") if anchor else ""


def calculate_frame_duration(frame_directive, all_scene_frames, scene_end_time: float) -> float:
    """Duration = time until the next frame, or until scene ends."""
    idx = next(
        i for i, f in enumerate(all_scene_frames)
        if f.frame_id == frame_directive.frame_id
    )
    if idx + 1 < len(all_scene_frames):
        return all_scene_frames[idx + 1].timestamp - frame_directive.timestamp
    return scene_end_time - frame_directive.timestamp


# ─────────────────────────────────────────────────────────────────────────
# Checkpoint helpers (long-job protection)
# ─────────────────────────────────────────────────────────────────────────

def _job_dir(output_dir: str, job_id: str) -> str:
    return os.path.join(output_dir, job_id)


def _checkpoint_path(job_dir: str) -> str:
    return os.path.join(job_dir, "generation_progress.json")


def _load_checkpoint(job_dir: str) -> dict:
    path = _checkpoint_path(job_dir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_checkpoint(job_dir: str, mode: str, frames: list, total: int,
                     reference_image_path: str = None, complete: bool = False) -> None:
    path = _checkpoint_path(job_dir)
    data = {
        "generation_mode": mode,
        "reference_image_path": reference_image_path,
        "frames": [f.model_dump() for f in frames],
        "completed_frames": len(frames),
        "total_frames": total,
        "complete": bool(complete),
        "updated_at": time.time(),
    }
    try:
        os.makedirs(job_dir, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception as e:
        print(f"[Stage 3] WARNING: could not save checkpoint: {e}")


def _restore_frames(ckpt: dict):
    """Returns {frame_id: GeneratedFrame} for frames whose file still exists."""
    restored = {}
    for raw in ckpt.get("frames") or []:
        try:
            gf = GeneratedFrame(**raw)
            if gf.image_path and os.path.isfile(gf.image_path):
                restored[int(gf.frame_id)] = gf
        except Exception:
            continue
    return restored


def _is_valid_seed_override(value) -> bool:
    return value is not None and value != -1


def _random_or_user_seed(user_override):
    """Explicit seed 0 stays 0. None and -1 mean random."""
    if _is_valid_seed_override(user_override):
        return int(user_override)
    return random.randint(0, 2 ** 32 - 1)


def _resolve_generation_params(gen_params: dict):
    gen_params = gen_params or {}
    # allow model-level default full path
    params = {
        "steps": gen_params.get("steps", GEN_STEPS),
        "guidance": gen_params.get("guidance_scale", GUIDANCE_SCALE),
        "width": gen_params.get("width", IMAGE_WIDTH),
        "height": gen_params.get("height", IMAGE_HEIGHT),
        "denoise_override": gen_params.get("denoise", None),
        "denoise_continuation": gen_params.get("denoise_continuation", None),
        "user_seed_override": gen_params.get("seed", None),
    }
    model_key = gen_params.get("model", default_model_key)
    model_info = None
    try:
        model_info = get_model(model_key)
        ckpt_name = model_info["filename"]
    except ValueError:
        ckpt_name = model_key
    # UI sends denoise only when the user changed it. Otherwise use the
    # model's tuned value instead of the hard-coded default.
    if params["denoise_override"] is None and model_info:
        params["denoise_override"] = model_info.get("optimal_denoise")
    if params["denoise_continuation"] is None and model_info:
        params["denoise_continuation"] = model_info.get("optimal_denoise_continuation")
    params.update({
        "ckpt_name": ckpt_name,
        "sampler": gen_params.get("sampler", "euler"),
        "scheduler": gen_params.get("scheduler", "normal"),
    })
    return params


def _transition_for(scene, frame_directive):
    return (scene.transition_from_previous
            if frame_directive.type == FrameType.KEYFRAME else None)


# ─────────────────────────────────────────────────────────────────────────
# FAST MODE
# ─────────────────────────────────────────────────────────────────────────

def generate_all_frames_fast(
    storyboard: Storyboard,
    style_name: str,
    style_trigger_word: str,
    job_id: str,
    output_dir: str,
    progress_job_id: str = None,
    gen_params: dict = None,
    style_key: str = "none",
    resume: bool = False,
) -> GeneratedFrameSet:
    """Fast mode: ALL frames use text_to_image."""
    p = _resolve_generation_params(gen_params)
    steps, guidance = p["steps"], p["guidance"]
    width, height = p["width"], p["height"]
    user_seed_override = p["user_seed_override"]
    ckpt_name, sampler, scheduler = p["ckpt_name"], p["sampler"], p["scheduler"]

    style_info = STYLE_LORAS.get(style_key or "none", STYLE_LORAS["none"])
    lora_file = style_info.get("lora_file") if USE_COMFYUI else None
    lora_weight = style_info.get("lora_weight", 0.75)

    job_dir = _job_dir(output_dir, job_id)
    frames_dir = os.path.join(job_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    anchor = storyboard.character_anchor

    total_frames_count = sum(len(s.frames) for s in storyboard.scenes)
    ckpt = _load_checkpoint(job_dir) if resume else {}
    existing = _restore_frames(ckpt) if resume else {}
    if resume and existing:
        log_progress(progress_job_id,
            f"[Stage 3 FAST] Resuming: {len(existing)}/{total_frames_count} frames already done", "info")
    else:
        log_progress(progress_job_id,
            f"[Stage 3 FAST] Starting image generation: {total_frames_count} frames", "info")

    generated_frames = []
    slot_index = 0
    stage_start = time.time()

    for scene in storyboard.scenes:
        if user_seed_override is not None and user_seed_override != -1:
            frame_seed = user_seed_override
        else:
            frame_seed = scene.scene_seed
        log_progress(progress_job_id,
            f"[Stage 3] Scene {scene.scene_id} — seed={frame_seed}, {len(scene.frames)} frames", "info")

        for frame_directive in scene.frames:
            slot_index += 1
            frame_counter = slot_index
            frame_path = os.path.join(frames_dir, f"frame_{slot_index:03d}.png")

            if is_cancelled(progress_job_id):
                log_progress(progress_job_id, "[Stage 3] Generation cancelled by user", "warn")
                _save_checkpoint(job_dir, "fast", generated_frames, total_frames_count)
                return GeneratedFrameSet(
                    job_id=job_id, style_name=style_name, reference_image_path=None,
                    frames=generated_frames, total_frames=len(generated_frames),
                    generation_mode="fast",
                )

            done_frame = existing.get(int(frame_directive.frame_id))
            if done_frame is not None:
                generated_frames.append(done_frame)
                report_frame_progress(progress_job_id, len(generated_frames),
                                      total_frames_count, elapsed_seconds=time.time() - stage_start)
                continue

            no_character_fast = (getattr(scene, "character_in_scene", None) is False)
            resolved_prompt = resolve_prompt_tokens(
                frame_directive.full_prompt, None if no_character_fast else anchor
            )
            if not resolved_prompt:
                raise FrameGenerationError(
                    frame_counter,
                    "empty prompt for Fast frame (director/storyboard content missing)",
                )

            log_progress(progress_job_id,
                f"[Stage 3] Generating frame {frame_counter}/{total_frames_count} "
                f"({frame_directive.type}) @ seed={frame_seed}", "info")

            try:
                full_prompt, _ = _compact_prompt(
                    resolved_prompt,
                    None if no_character_fast else anchor,
                    lead_tags=[style_info.get("trigger_word")],
                )
                generated_image = client.text_to_image(
                    prompt=full_prompt,
                    model=TEXT_TO_IMAGE_MODEL,
                    negative_prompt=(NEGATIVE_PROMPT + ", character, person, people, crowd"
                                     if no_character_fast else NEGATIVE_PROMPT),
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    seed=frame_seed,
                    ckpt_name=ckpt_name,
                    sampler_name=sampler,
                    scheduler=scheduler,
                    lora_file=lora_file,
                    lora_weight=lora_weight,
                )
                generated_image.save(frame_path)
            except Exception as e:
                log_progress(progress_job_id,
                    f"[Stage 3] ERROR: frame {frame_counter} failed: {e}. Stopping (no placeholder saved).", "error")
                _save_checkpoint(job_dir, "fast", generated_frames, total_frames_count)
                raise FrameGenerationError(frame_counter, str(e))

            duration = max(0.01, calculate_frame_duration(frame_directive, scene.frames, scene.end_time))
            generated_frames.append(GeneratedFrame(
                frame_id=frame_directive.frame_id,
                timestamp=frame_directive.timestamp,
                type=frame_directive.type,
                image_path=frame_path,
                duration=duration,
                hold_duration=frame_directive.hold_duration,
                scene_id=scene.scene_id,
                prompt_used=resolved_prompt,
                strength_used=None,
                transition_from_previous=_transition_for(scene, frame_directive),
                camera_move=getattr(scene, "camera_move", None),
                emotion=(getattr(scene, "emotion", None)
                         or getattr(scene, "mood", None)),
            ))
            _save_checkpoint(job_dir, "fast", generated_frames, total_frames_count)
            report_frame_progress(progress_job_id, len(generated_frames),
                                  total_frames_count, elapsed_seconds=time.time() - stage_start)
            log_progress(progress_job_id,
                f"[Stage 3] Frame {frame_counter}/{total_frames_count} saved ✓ ({frame_directive.type})", "success")

            frame_delay = float(os.environ.get("FRAME_DELAY", str(FRAME_DELAY)))
            log_progress(progress_job_id,
                f"[Stage 3] GPU cooldown: sleeping {frame_delay}s before next frame...", "info")
            time.sleep(frame_delay)

    _save_checkpoint(job_dir, "fast", generated_frames, total_frames_count, complete=True)
    report_frame_progress(progress_job_id, len(generated_frames), total_frames_count,
                          elapsed_seconds=time.time() - stage_start)
    log_progress(progress_job_id,
        f"[Stage 3 FAST] Complete: {len(generated_frames)}/{total_frames_count} frames generated", "success")

    return GeneratedFrameSet(
        job_id=job_id,
        style_name=style_name,
        reference_image_path=None,
        frames=generated_frames,
        total_frames=len(generated_frames),
        generation_mode="fast",
    )


# ─────────────────────────────────────────────────────────────────────────
# QUALITY MODE
# ─────────────────────────────────────────────────────────────────────────

def generate_all_frames_quality(
    storyboard: Storyboard,
    style_name: str,
    style_trigger_word: str,
    job_id: str,
    output_dir: str,
    progress_job_id: str = None,
    gen_params: dict = None,
    style_key: str = "none",
    resume: bool = False,
) -> GeneratedFrameSet:
    """Quality mode: Reference image + chained img2img (pixel inheritance)."""
    p = _resolve_generation_params(gen_params)
    steps, guidance = p["steps"], p["guidance"]
    width, height = p["width"], p["height"]
    denoise_override = p["denoise_override"]
    denoise_continuation = p["denoise_continuation"]
    user_seed_override = p["user_seed_override"]
    ckpt_name, sampler, scheduler = p["ckpt_name"], p["sampler"], p["scheduler"]

    style_info = STYLE_LORAS.get(style_key or "none", STYLE_LORAS["none"])
    lora_file = style_info.get("lora_file") if USE_COMFYUI else None
    lora_weight = style_info.get("lora_weight", 0.75)
    style_trigger = (style_info.get("trigger_word", style_trigger_word)
                     if style_info.get("trigger_word") else style_trigger_word)

    job_dir = _job_dir(output_dir, job_id)
    frames_dir = os.path.join(job_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    anchor = storyboard.character_anchor
    reference_path = os.path.join(frames_dir, "reference.png")

    total_frame_count = sum(len(s.frames) for s in storyboard.scenes)
    ckpt = _load_checkpoint(job_dir) if resume else {}
    existing = _restore_frames(ckpt) if resume else {}
    if resume and existing:
        log_progress(progress_job_id,
            f"[Stage 3 QUALITY] Resuming: {len(existing)}/{total_frame_count} frames already done", "info")

    # Show IP-Adapter state in the job log so it is easy to see if it is off.
    if USE_COMFYUI:
        if IPADAPTER_ENABLED and getattr(client, "ipadapter_ok", True):
            log_progress(progress_job_id,
                f"[Stage 3] IP-Adapter: ON ({IPADAPTER_MODEL}, weight {IPADAPTER_WEIGHT}) — "
                f"every Quality image gets the reference picture", "info")
        else:
            log_progress(progress_job_id,
                f"[Stage 3] WARNING: IP-Adapter is OFF ({'ComfyUI rejected it earlier' if not getattr(client, 'ipadapter_ok', True) else 'IPADAPTER_ENABLED=false'}) — "
                f"character look relies on img2img only", "warn")
    ipa_reject_warned = False

    # ── Reference image (visual DNA for every Quality frame) ───────────────
    if resume and os.path.isfile(reference_path):
        reference_image_data = Image.open(reference_path).convert("RGB")
        log_progress(progress_job_id, f"[Stage 3] Using existing reference image: {reference_path}", "info")
    else:
        log_progress(progress_job_id, "[Stage 3 QUALITY] Generating reference image...", "info")
        reference_prompt = resolve_reference_prompt(storyboard, anchor)
        log_progress(progress_job_id, f"[Stage 3] Reference prompt: {reference_prompt[:120]}...", "info")
        try:
            reference_image_data = client.text_to_image(
                prompt=f"{reference_prompt}, {style_trigger}, illustration, stylized",
                model=TEXT_TO_IMAGE_MODEL,
                negative_prompt=NEGATIVE_PROMPT,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                seed=_random_or_user_seed(user_seed_override),
                ckpt_name=ckpt_name,
                sampler_name=sampler,
                scheduler=scheduler,
                lora_file=lora_file,
                lora_weight=lora_weight,
            )
        except Exception as e:
            log_progress(progress_job_id,
                f"[Stage 3] ERROR: reference image failed: {e}. Stopping (no placeholder saved).", "error")
            raise FrameGenerationError(0, f"reference image generation failed: {e}")
        reference_image_data.save(reference_path)
        log_progress(progress_job_id, f"[Stage 3] Reference image saved: {reference_path}", "success")

    previous_image = reference_image_data

    # Resume: continue the chain from the last finished frame of this job
    if existing:
        last_done = sorted(existing.values(), key=lambda g: g.frame_id)
        if last_done:
            try:
                previous_image = Image.open(last_done[-1].image_path).convert("RGB")
            except Exception:
                previous_image = reference_image_data

    log_progress(progress_job_id,
        f"[Stage 3 QUALITY] Starting image generation: {total_frame_count} frames", "info")
    _save_checkpoint(job_dir, "quality", list(existing.values()) if existing else [],
                     total_frame_count, reference_image_path=reference_path)

    generated_frames = []
    slot_index = 0
    stage_start = time.time()

    for scene in storyboard.scenes:
        no_character = (getattr(scene, "character_in_scene", None) is False)
        scene_note = " (insert shot, no character)" if no_character else ""
        scene_camera = getattr(scene, "camera_move", None)
        if scene_camera and scene_camera != "still":
            scene_note += f" (camera: {scene_camera})"
        log_progress(progress_job_id,
            f"[Stage 3] Scene {scene.scene_id} — {len(scene.frames)} frames{scene_note}", "info")

        for frame_directive in scene.frames:
            slot_index += 1
            frame_counter = slot_index
            frame_path = os.path.join(frames_dir, f"frame_{slot_index:03d}.png")

            if is_cancelled(progress_job_id):
                log_progress(progress_job_id, "[Stage 3] Generation cancelled by user", "warn")
                _save_checkpoint(job_dir, "quality", generated_frames, total_frame_count,
                                 reference_image_path=reference_path)
                return GeneratedFrameSet(
                    job_id=job_id, style_name=style_name,
                    reference_image_path=reference_path,
                    frames=generated_frames, total_frames=len(generated_frames),
                    generation_mode="quality",
                )

            done_frame = existing.get(int(frame_directive.frame_id))
            if done_frame is not None:
                generated_frames.append(done_frame)
                try:
                    previous_image = Image.open(done_frame.image_path).convert("RGB")
                except Exception:
                    pass
                report_frame_progress(progress_job_id, len(generated_frames),
                                      total_frame_count, elapsed_seconds=time.time() - stage_start)
                continue

            log_progress(progress_job_id,
                f"[Stage 3] [{frame_counter}/{total_frame_count}] "
                f"Generating {frame_directive.type} frame at t={frame_directive.timestamp:.2f}s...", "info")

            applied_strength = None
            recorded_prompt = ""
            try:
                if frame_directive.type == FrameType.KEYFRAME:
                    resolved_prompt = resolve_prompt_tokens(
                        frame_directive.full_prompt or "",
                        None if no_character else anchor,
                    )
                    # The storyboard's camera and pose fields were never sent to
                    # the model, so every keyframe came out as a close-up
                    # portrait. Add them when the prompt does not have them.
                    full_prompt, prompt_words = _compact_prompt(
                        resolved_prompt,
                        None if no_character else anchor,
                        lead_tags=([frame_directive.camera_angle,
                                    frame_directive.subject_pose]
                                   if not no_character else []),
                        tail_tags=[style_trigger, scene.color_palette, "illustration"],
                    )
                    recorded_prompt = full_prompt
                    print(f"[Stage 3] Keyframe prompt ({prompt_words} words): {full_prompt}")
                    if _is_valid_seed_override(user_seed_override):
                        keyframe_seed = int(user_seed_override)
                    elif scene.scene_seed is not None:
                        keyframe_seed = scene.scene_seed
                    else:
                        keyframe_seed = random.Random(
                            f"{job_id}:scene{scene.scene_id}"
                        ).randint(0, 2 ** 32 - 1)
                        log_progress(progress_job_id,
                            f"[Stage 3] Scene {scene.scene_id} had no scene_seed — "
                            f"derived deterministic seed {keyframe_seed}", "warn")

                    if no_character:
                        # Insert shot: no character, no reference image and no
                        # IP-Adapter. Text-to-image lets a real new place appear.
                        keyframe_strength = None
                        applied_strength = None
                        current_image = client.text_to_image(
                            prompt=full_prompt,
                            model=TEXT_TO_IMAGE_MODEL,
                            negative_prompt=(NEGATIVE_PROMPT
                                             + ", character, person, people, crowd, silhouette"),
                            width=width,
                            height=height,
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                            seed=keyframe_seed,
                            ckpt_name=ckpt_name,
                            sampler_name=sampler,
                            scheduler=scheduler,
                            lora_file=lora_file,
                            lora_weight=lora_weight,
                        )
                    else:
                        ipa_active = bool(
                            USE_COMFYUI and IPADAPTER_ENABLED
                            and getattr(client, "ipadapter_ok", True)
                        )
                        keyframe_strength = (denoise_override if denoise_override is not None
                                             else KEYFRAME_DENOISE_DEFAULT)
                        # With IP-Adapter ON the character is held by the
                        # reference picture, so a higher denoise lets the new
                        # place, shot and light replace the studio look.
                        if ipa_active and keyframe_strength < KEYFRAME_SCENE_CHANGE_DENOISE:
                            keyframe_strength = KEYFRAME_SCENE_CHANGE_DENOISE
                        applied_strength = keyframe_strength

                        current_image = client.image_to_image(
                            image=reference_image_data,
                            model=IMAGE_TO_IMAGE_MODEL,
                            prompt=full_prompt,
                            negative_prompt=NEGATIVE_PROMPT,
                            strength=keyframe_strength,
                            width=width,
                            height=height,
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                            seed=keyframe_seed,
                            ckpt_name=ckpt_name,
                            sampler_name=sampler,
                            scheduler=scheduler,
                            lora_file=lora_file,
                            lora_weight=lora_weight,
                            # Character reference picture for IP-Adapter (optional;
                            # the client falls back if the add-on/files are missing).
                            ipadapter_image=reference_image_data,
                            ipadapter_weight=(IPADAPTER_KEYFRAME_WEIGHT if ipa_active
                                              else IPADAPTER_WEIGHT),
                        )

                elif frame_directive.type == FrameType.CONTINUATION:
                    cont_text = frame_directive.modifier_prompt or "subtle motion"
                    cont_prompt, prompt_words = _compact_prompt(
                        cont_text,
                        None if no_character else anchor,
                        tail_tags=[scene.color_palette, style_trigger],
                    )
                    recorded_prompt = cont_prompt
                    print(f"[Stage 3] Continuation prompt ({prompt_words} words): {cont_prompt}")

                    # Storyboard motion-scaled strength wins, clamped to 0.50-0.88
                    if frame_directive.strength is not None:
                        strength = min(max(frame_directive.strength,
                                           CONTINUATION_STRENGTH_MIN),
                                       CONTINUATION_STRENGTH_MAX)
                    elif denoise_continuation is not None:
                        strength = min(max(denoise_continuation,
                                           CONTINUATION_STRENGTH_MIN),
                                       CONTINUATION_STRENGTH_MAX)
                    elif denoise_override is not None:
                        strength = min(max(denoise_override,
                                           CONTINUATION_STRENGTH_MIN),
                                       CONTINUATION_STRENGTH_MAX)
                    else:
                        strength = CONTINUATION_DENOISE_DEFAULT
                    applied_strength = strength

                    current_image = client.image_to_image(
                        image=previous_image,
                        model=IMAGE_TO_IMAGE_MODEL,
                        prompt=cont_prompt,
                        negative_prompt=NEGATIVE_PROMPT,
                        strength=strength,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        seed=_random_or_user_seed(user_seed_override),
                        ckpt_name=ckpt_name,
                        sampler_name=sampler,
                        scheduler=scheduler,
                        lora_file=lora_file,
                        lora_weight=lora_weight,
                        # Same character reference picture on every continuation
                        # (insert shots have no character, so no IP-Adapter).
                        ipadapter_image=(None if no_character else reference_image_data),
                    )

                else:
                    applied_strength = None
                    prompt = f"{frame_directive.full_prompt or frame_directive.modifier_prompt}, {style_trigger}"
                    recorded_prompt = prompt
                    current_image = client.text_to_image(
                        prompt=prompt,
                        model=TEXT_TO_IMAGE_MODEL,
                        negative_prompt=NEGATIVE_PROMPT,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        seed=_random_or_user_seed(user_seed_override),
                        ckpt_name=ckpt_name,
                        sampler_name=sampler,
                        scheduler=scheduler,
                        lora_file=lora_file,
                        lora_weight=lora_weight,
                    )

                current_image.save(frame_path)
                previous_image = current_image.copy()

                # Tell the user once per run if ComfyUI rejected IP-Adapter.
                if (USE_COMFYUI and not ipa_reject_warned
                        and not getattr(client, "ipadapter_ok", True)):
                    ipa_reject_warned = True
                    log_progress(progress_job_id,
                        "[Stage 3] WARNING: ComfyUI rejected IP-Adapter — frames from here use img2img only. "
                        f"Reason: {str(getattr(client, 'ipadapter_last_error', 'unknown'))[:300]}", "warn")

            except Exception as e:
                log_progress(progress_job_id,
                    f"[Stage 3] ERROR: frame {frame_counter} failed: {e}. Stopping (no placeholder saved).", "error")
                _save_checkpoint(job_dir, "quality", generated_frames, total_frame_count,
                                 reference_image_path=reference_path)
                raise FrameGenerationError(frame_counter, str(e))

            duration = max(0.01, calculate_frame_duration(
                frame_directive, scene.frames, scene.end_time
            ))
            generated_frames.append(GeneratedFrame(
                frame_id=frame_directive.frame_id,
                timestamp=frame_directive.timestamp,
                type=frame_directive.type,
                image_path=frame_path,
                duration=duration,
                hold_duration=frame_directive.hold_duration,
                scene_id=scene.scene_id,
                prompt_used=recorded_prompt,
                strength_used=applied_strength,
                transition_from_previous=_transition_for(scene, frame_directive),
                camera_move=getattr(scene, "camera_move", None),
                emotion=(getattr(scene, "emotion", None)
                         or getattr(scene, "mood", None)),
            ))
            _save_checkpoint(job_dir, "quality", generated_frames, total_frame_count,
                             reference_image_path=reference_path)
            report_frame_progress(progress_job_id, len(generated_frames),
                                  total_frame_count, elapsed_seconds=time.time() - stage_start)
            log_progress(progress_job_id,
                f"[Stage 3] Frame {frame_counter}/{total_frame_count} saved ✓ ({frame_directive.type})", "success")

            frame_delay = float(os.environ.get("FRAME_DELAY", str(FRAME_DELAY)))
            log_progress(progress_job_id,
                f"[Stage 3] GPU cooldown: sleeping {frame_delay}s before next frame...", "info")
            time.sleep(frame_delay)

    _save_checkpoint(job_dir, "quality", generated_frames, total_frame_count,
                     reference_image_path=reference_path, complete=True)
    report_frame_progress(progress_job_id, len(generated_frames), total_frame_count,
                          elapsed_seconds=time.time() - stage_start)
    log_progress(progress_job_id,
        f"[Stage 3 QUALITY] Complete: {len(generated_frames)}/{total_frame_count} frames generated", "success")

    return GeneratedFrameSet(
        job_id=job_id,
        style_name=style_name,
        reference_image_path=reference_path,
        frames=generated_frames,
        total_frames=len(generated_frames),
        generation_mode="quality",
    )


def generate_all_frames(
    storyboard: Storyboard,
    style_name: str,
    style_trigger_word: str,
    job_id: str,
    output_dir: str,
    progress_job_id: str = None,
    gen_params: dict = None,
    style_key: str = "none",
    resume: bool = False,
) -> GeneratedFrameSet:
    """Public entry point. Reads generation_mode from storyboard and dispatches."""
    mode = getattr(storyboard, "generation_mode", None)
    if mode is None:
        mode = "fast"
    else:
        mode = mode.value if hasattr(mode, "value") else mode

    if mode == "quality":
        return generate_all_frames_quality(
            storyboard, style_name, style_trigger_word, job_id, output_dir,
            progress_job_id, gen_params, style_key=style_key, resume=resume
        )
    return generate_all_frames_fast(
        storyboard, style_name, style_trigger_word, job_id, output_dir,
        progress_job_id, gen_params, style_key=style_key, resume=resume
    )


def save_frameset_metadata(frame_set: GeneratedFrameSet, save_path: str) -> None:
    """Saves the frame set metadata as JSON for inspection/debugging."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(frame_set.model_dump(), f, indent=2)


if __name__ == "__main__":
    import sys
    from stages.stage1_audio import analyze_audio
    from stages.stage2_storyboard import generate_storyboard
    from models.lora_registry import get_style

    if len(sys.argv) < 3:
        print("Usage: python -m backend.stages.stage3_images <audio_path> <style_key>")
        sys.exit(1)

    audio_file = sys.argv[1]
    style_key = sys.argv[2]
    style = get_style(style_key)

    analysis = analyze_audio(audio_file, save_path=f"./temp/{os.path.basename(audio_file)}_analysis.json")
    storyboard = generate_storyboard(
        audio_data=analysis,
        style_name=style["display_name"],
        style_description=style["description"],
        style_trigger_word=style["trigger_word"],
        save_path=f"./temp/{os.path.basename(audio_file)}_storyboard.json"
    )

    import uuid
    job_id = str(uuid.uuid4())[:8]
    frame_set = generate_all_frames(
        storyboard=storyboard,
        style_name=style["display_name"],
        style_trigger_word=style["trigger_word"],
        job_id=job_id,
        output_dir="./temp"
    )

    save_frameset_metadata(frame_set, f"./temp/{job_id}_frameset.json")
    print(f"\n[Stage 3] Job {job_id} complete.")
    print(f"  Frames: {frame_set.total_frames}")
    print(f"  Generation mode: {frame_set.generation_mode}")
    print(f"  Reference: {frame_set.reference_image_path}")
    for f in frame_set.frames[:5]:
        print(f"  Frame {f.frame_id}: {f.type} @ {f.timestamp:.2f}s → {f.image_path}")
