"""
AudioStory — Stage 2: Storyboard Generation

Sends the audio analysis result to Gemini and receives a structured
JSON storyboard that dictates the full visual plan for the video.

Model: gemini-3.5-flash-lite
  - Text-out model with high daily quota — ideal for the 2 sequential calls
    (character anchor + full storyboard) made per pipeline run, plus retries.
  - Eliminates the 32K TPM truncation failures of gemini-3.8-flash.

v2 dual-mode: Two sequential Gemini calls.
  Call 1 — generate_character_anchor: locked character + style descriptor
  Call 2 — generate_storyboard: full scene + frame plan, mode-aware

The output is a machine-readable plan, not a prose paragraph.
"""
# Note: Previously used gemini-3.8-flash (Task I, committed fd9ddb2). Migrated
# to gemini-3.5-flash-lite for higher daily request quota (1500 req/day vs
# 50 req/day on free tier) at the cost of slightly lower per-token quality.
# The tradeoff is acceptable for structured JSON output where correctness >
# creativity.

import json
import re
import os
import time
import math

# Load .env from project root so module-level env vars are available
# when running this stage directly (e.g. `python -m stages.stage2_storyboard`)
for _candidate in [os.path.join(os.getcwd(), ".env"),
                   os.path.join(os.getcwd(), "..", ".env"),
                   "../.env"]:
    if os.path.exists(_candidate):
        from dotenv import load_dotenv
        load_dotenv(_candidate)
        break

import google.generativeai as genai
from models.schemas import AudioAnalysisResult, Storyboard, CharacterAnchor, GenerationMode
from utils.prompt_builder import build_storyboard_prompt


# Initialize Gemini client (API key from .env)
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))

# Model selection rationale:
# - gemini-3.8-flash (used initially in Task I): higher quality but only 50 req/day
#   on free tier, 32K TPM per request — could hit rate limits during retries
# - gemini-3.5-flash-lite (current): lower quality but 1500 req/day — far more
#   resilient for the 2 sequential calls + retries per pipeline run
# Both use native JSON mode (response_mime_type="application/json")
# which eliminated the "Unterminated string" failures permanently.
STORYBOARD_MODEL = "gemini-3.5-flash-lite"
model = genai.GenerativeModel(STORYBOARD_MODEL)

# Default system prompt
SYSTEM_PROMPT = (
    "You are a professional music video storyboarder and creative director. "
    "You generate precise structured JSON storyboards for beat-synced video edits. "
    "ONLY respond with valid JSON. No markdown, no explanation, no preamble. "
    "Raw JSON object only."
)

VALID_TRANSITIONS = {"glitch_cut", "hard_cut", "flash_cut", "dissolve", "fade_black"}
VALID_CAMERA_MOVES = {"zoom_in", "zoom_out", "pan_left", "pan_right", "still"}

# When the image budget gives a scene more frames than the LLM wrote action
# states for, these short states fill the rest so the motion still makes sense.
_FALLBACK_STATES = {
    "small": ["eyes half closed", "eyes closed"],
    "medium": ["arm lowered", "arm halfway up", "arm raised high"],
    "large": ["mid step", "right foot forward", "left foot forward", "body half turned"],
}

# Feeling groups: a change from one group to another is a real emotional turn.
_EMOTION_GROUPS = {
    "happy": "warm", "joyful": "warm", "hopeful": "warm", "romantic": "warm",
    "energetic": "warm", "sad": "cool", "lonely": "cool", "nostalgic": "cool",
    "peaceful": "cool", "dark": "cool", "angry": "intense", "tense": "intense",
}
_CAMERA_CYCLE = ["zoom_in", "pan_right", "zoom_out", "pan_left"]


def _emotion_group(emotion: str) -> str:
    key = str(emotion or "").strip().lower()
    for word, group in _EMOTION_GROUPS.items():
        if word in key:
            return group
    return ""


def _diversify_camera_moves(moves):
    """Keeps camera work varied: no two scenes in a row use the same move,
    and the video never stays still twice in a row."""
    out = []
    used = 0
    for i, move in enumerate(moves):
        m = str(move or "still").strip().lower()
        if m not in VALID_CAMERA_MOVES:
            m = "still"
        if i > 0 and (m == out[-1] or (m == "still" and out[-1] == "still")):
            picked = m
            for k in range(len(_CAMERA_CYCLE)):
                cand = _CAMERA_CYCLE[(used + k) % len(_CAMERA_CYCLE)]
                if cand != out[-1]:
                    picked = cand
                    used += k + 1
                    break
            m = picked
        elif m != "still":
            used += 1
        out.append(m)
    return out


def generate_character_anchor(
    audio_data: AudioAnalysisResult,
    style_name: str,
    style_trigger_word: str,
    max_retries: int = 3
) -> dict:
    """
    Call 1: Dedicated Gemini call that generates the locked character + style anchor.
    Short, focused, fast. Result is frozen for the entire pipeline run.

    Returns a dict with: hair, eyes, clothing, body, distinguishing,
    full_anchor_text, short_anchor_text, style_anchor, reference_prompt.

    Approach: Ask the LLM for only the short individual fields (hair, eyes, etc.),
    then construct full_anchor_text and reference_prompt programmatically.
    This avoids LLM truncation on the longer derived fields.
    """
    prompt = f"""
You are designing the visual identity for a {style_name} music video.

Audio mood: {audio_data.detected_mood}
Lyrics excerpt: {(audio_data.transcript or "instrumental")[:200]}

Generate a character for this video. Return ONLY this JSON (keep all field values short, 5-15 words each):

{{
  "hair": "precise hair description",
  "eyes": "eye description with emotional quality",
  "clothing": "specific clothing with color and detail",
  "body": "body type and build",
  "distinguishing": "one unique visual trait (energy aura, weapon, accessory, etc.)",
  "short_anchor_text": "8-12 word description with exact colors, e.g. 'teal bob hair, amber eyes, black trench coat, pink circuit patterns'"
}}
"""
    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                f"Return only valid JSON. No explanation. No markdown.\n\n{prompt}",
                generation_config=genai.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=1024,
                    response_mime_type="application/json",
                )
            )

            raw = response.text.strip()
            if not raw:
                raise json.JSONDecodeError("Empty response from LLM", "", 0)

            raw = strip_json_fences(raw)
            try:
                anchor = json.loads(raw)
            except json.JSONDecodeError:
                fixed = fix_json(raw)
                anchor = json.loads(fixed)

            # Validate required keys are present
            required_keys = {"hair", "eyes", "clothing", "body", "distinguishing", "short_anchor_text"}
            missing = required_keys - set(anchor.keys())
            if missing:
                raise ValueError(f"Missing keys in anchor: {missing}")

            # Build derived fields programmatically
            full_anchor_text = (
                f"{anchor['hair']}, {anchor['eyes']}, {anchor['clothing']}, "
                f"{anchor['body']}, {anchor['distinguishing']}"
            )
            style_anchor = f"{style_trigger_word}, {style_name} style, vibrant colors, illustration"
            reference_prompt = (
                f"full body, neutral standing pose, centered, facing forward, "
                f"plain dark gray studio background, {full_anchor_text}, "
                f"{style_trigger_word} style, illustration"
            )

            anchor["full_anchor_text"] = full_anchor_text
            anchor["short_anchor_text"] = anchor.get("short_anchor_text", full_anchor_text[:60])
            anchor["style_anchor"] = style_anchor
            anchor["reference_prompt"] = reference_prompt

            print(f"[Stage 2] Character anchor generated: {full_anchor_text[:80]}...")
            return anchor

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[Stage 2] Anchor attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                prompt += (
                    "\n\nIMPORTANT: You must respond with ONLY valid JSON. "
                    "Do not use markdown code fences. Do not add any text before or after the JSON. "
                    "Keep all string values short and properly terminated."
                )
                time.sleep(1)
            else:
                raise RuntimeError(f"Failed to generate character anchor after {max_retries} attempts: {e}")

    raise RuntimeError("Unexpected exit from anchor retry loop")


def generate_storyboard(
    audio_data: AudioAnalysisResult,
    style_name: str,
    style_description: str,
    style_trigger_word: str = "",
    max_retries: int = 3,
    save_path: str = None,
    max_frames: int = None,
    generation_mode: str = "fast",
    style_key: str = "none",
    detected_mood: str = "neutral",
    clip_length: float = None,
    density: str = None,
) -> Storyboard:
    """
    Main entry point: sends audio analysis to Gemini and returns a
    structured Storyboard.

    v2 dual-mode: Two sequential calls:
      1. generate_character_anchor() — locked anchor
      2. Gemini main call — full storyboard, mode-aware

    Parameters
    ----------
    audio_data : AudioAnalysisResult
        The complete audio fingerprint from Stage 1.
    style_name : str
        Human-readable style name (e.g. "MHA Anime").
    style_description : str
        Style description from the LoRA registry.
    style_trigger_word : str, optional
        Additional trigger words to append to the prompt for style guidance.
    max_retries : int
        Number of times to retry if Gemini returns malformed JSON.
    save_path : str, optional
        If provided, saves the storyboard JSON to this path.
    max_frames : int, optional
        Target total frame count. When provided, the LLM will aim for this
        many frames (keyframes + continuations) distributed across scenes.
    generation_mode : str
        "fast" (default) or "quality" — selects the output schema and frame instructions.

    Returns
    -------
    Storyboard
        Structured visual plan with scenes and frame-by-frame directives.
    """
    # ── Director: decide WHERE every frame goes (code, not the LLM) ──────────
    from director import (
        build_frame_plan, normalize_clip_length, normalize_density,
        default_transition, DENSITY_IMAGES_PER_SECOND,
    )
    clip_length = normalize_clip_length(clip_length, audio_data.duration)
    density = normalize_density(density)

    # ── Dynamic frame allocation ("alloc" density) ───────────────────────────
    # The LLM writes a scene outline first; then code decides how many images
    # each scene gets and drops weak scenes when the budget is too small.
    if density == "alloc":
        return _generate_storyboard_alloc(
            audio_data=audio_data,
            style_name=style_name,
            style_description=style_description,
            style_trigger_word=style_trigger_word,
            max_retries=max_retries,
            save_path=save_path,
            generation_mode=generation_mode,
            style_key=style_key,
            detected_mood=detected_mood,
            clip_length=clip_length,
        )

    frame_plan = build_frame_plan(audio_data, clip_length=clip_length, density=density)
    num_scenes = len(frame_plan.scenes)
    print(f"[Stage 2] Director plan: {clip_length:.1f}s, density={density} "
          f"({DENSITY_IMAGES_PER_SECOND[density]} img/s), "
          f"{frame_plan.total_images} images, {num_scenes} scenes")

    unique_moments = audio_data.unique_moments if audio_data.unique_moments else []

    # ── CALL 1: Generate Character + Style Anchor ──────────────────────────
    # This is a small focused call (~200 tokens). It extracts a locked
    # character description from the audio mood + chosen style BEFORE
    # any scenes are designed. This anchor is then frozen for the entire video.
    anchor = generate_character_anchor(audio_data, style_name, style_trigger_word)

    # ── Task C: Guard against null / failed character anchor ────────────────
    if anchor is None or not anchor.get("short_anchor_text"):
        raise ValueError(
            "Character anchor generation failed — storyboard aborted. "
            "Check Gemini API key."
        )

    # ── CALL 2: Generate Full Scene + Frame Plan ───────────────────────────
    from models.lora_registry import STYLE_LORAS, MOOD_GRADES

    style_info = STYLE_LORAS.get(style_key, STYLE_LORAS["none"])
    mood_info = MOOD_GRADES.get(detected_mood, MOOD_GRADES["neutral"])

    # Inject style and mood direction into system prompt
    style_block = f"\n\nART STYLE: {style_info['stage2_direction']}" if style_info.get("stage2_direction") else ""
    mood_block = (
        f"\nMOOD DIRECTION: {mood_info['stage2_direction']}"
        f"\nAVOID IN ALL SCENES: {mood_info['stage2_negative']}"
    ) if mood_info.get("stage2_direction") else ""

    enhanced_system_prompt = SYSTEM_PROMPT + style_block + mood_block

    # Extend the shared negative prompt with mood + style specifics
    extended_negative = mood_info.get("stage2_negative", "")
    style_neg = style_info.get("negative_add", "")
    if extended_negative or style_neg:
        # Prepend negatives to the anchor's style_anchor (already used in stage2 prompt) — they'll be
        # incorporated via build_storyboard_prompt's existing negative handling
        pass  # mood/style negatives are injected via system prompt blocks above

    prompt = build_storyboard_prompt(
        audio_data=audio_data,
        anchor=anchor,
        style_name=style_name,
        style_description=style_description,
        style_trigger_word=style_trigger_word,
        generation_mode=generation_mode,
        num_scenes=num_scenes,
        max_frames=frame_plan.total_images,
        unique_moments=unique_moments,
        frame_plan=frame_plan,
    )

    print(f"[Stage 2] Generating storyboard for {num_scenes} scenes in {generation_mode} mode...")
    print(f"[Stage 2] Sending to Gemini model: {STORYBOARD_MODEL}")

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                f"{enhanced_system_prompt}\n\n{prompt}",
                generation_config=genai.GenerationConfig(
                    temperature=0.75,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                )
            )

            raw_json = response.text.strip()
            raw_json = strip_json_fences(raw_json)

            storyboard = parse_storyboard_json(raw_json)

            # Inject anchor into parsed result for downstream use
            storyboard.character_anchor = CharacterAnchor(**anchor)
            if generation_mode == "fast":
                storyboard.style_anchor = anchor["style_anchor"]
            else:
                # Quality mode: code-built anchor reference_prompt is the source
                # of truth for the reference image (Stage 3 uses it via
                # resolve_reference_prompt). The LLM field is kept for inspection
                # only and always overwritten with the code-built one.
                storyboard.subject_reference_prompt = anchor.get("reference_prompt", "")

            # ── Force the LLM content onto the director's slots ──────────────
            # The LLM writes WHAT each frame shows. The director owns WHERE:
            # scene ids, frame ids, types, timestamps, bounds and hold durations.
            storyboard = _apply_frame_plan(
                storyboard, frame_plan, generation_mode, audio_data, anchor
            )
            storyboard.generation_mode = GenerationMode(generation_mode)
            storyboard.total_scenes = len(storyboard.scenes)

            print(f"[Stage 2] Storyboard parsed successfully.")
            print(f"[Stage 2] Main story: {storyboard.main_story[:100]}...")
            total_frames = sum(len(s.frames) for s in storyboard.scenes)
            kf_count = sum(1 for s in storyboard.scenes for f in s.frames if f.type.value == "KEYFRAME")
            print(f"[Stage 2] Director plan applied: {storyboard.total_scenes} scenes, "
                  f"{total_frames} frames ({kf_count} keyframes, {total_frames - kf_count} continuations)")

            warnings = validate_storyboard(storyboard, generation_mode=generation_mode)
            for w in warnings:
                print(f"[Stage 2] WARNING: {w}")

            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "w") as f:
                    json.dump(storyboard.model_dump(), f, indent=2)
                print(f"[Stage 2] Storyboard saved to: {save_path}")

            return storyboard

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[Stage 2] Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                # Retry with a stricter prompt to force JSON-only output
                prompt += (
                    "\n\nIMPORTANT: You must respond with ONLY valid JSON. "
                    "Do not use markdown code fences. Do not add any text before or after the JSON."
                )
                time.sleep(1)
            else:
                raise RuntimeError(f"Failed to parse storyboard JSON after {max_retries} attempts: {e}")

    raise RuntimeError("Unexpected exit from retry loop")


def _generate_storyboard_alloc(
    audio_data,
    style_name,
    style_description,
    style_trigger_word,
    max_retries,
    save_path,
    generation_mode,
    style_key,
    detected_mood,
    clip_length,
):
    """Stage 2 for the "alloc" density (dynamic frame allocation).

    Call 1: character anchor (same as the normal path).
    Call 2: scene OUTLINE — one action, action states and an importance score
            per scene (no frame slots).
    Then code allocates the image budget and drops weak scenes if needed.
    """
    from director import target_image_count, alloc_scene_count, _choose_keyframe_times
    from utils.prompt_builder import build_alloc_outline_prompt

    budget = target_image_count(clip_length, "alloc")
    n_candidates = alloc_scene_count(clip_length, budget)
    keyframes = _choose_keyframe_times(audio_data, clip_length, n_candidates)
    candidates = []
    for i, kf in enumerate(keyframes):
        start = kf
        end = keyframes[i + 1] if i + 1 < len(keyframes) else clip_length
        candidates.append({
            "scene_id": i + 1,
            "start_time": round(float(start), 3),
            "end_time": round(float(end), 3),
        })
    print(f"[Stage 2] Alloc mode: {clip_length:.1f}s, budget {budget} images, "
          f"{n_candidates} candidate scenes (director drops weak ones if needed)")

    # ── CALL 1: Character anchor ────────────────────────────────────────────
    anchor = generate_character_anchor(audio_data, style_name, style_trigger_word)
    if anchor is None or not anchor.get("short_anchor_text"):
        raise ValueError(
            "Character anchor generation failed — storyboard aborted. "
            "Check Gemini API key."
        )

    from models.lora_registry import STYLE_LORAS, MOOD_GRADES
    style_info = STYLE_LORAS.get(style_key, STYLE_LORAS["none"])
    mood_info = MOOD_GRADES.get(detected_mood, MOOD_GRADES["neutral"])
    style_block = f"\n\nART STYLE: {style_info['stage2_direction']}" if style_info.get("stage2_direction") else ""
    mood_block = (
        f"\nMOOD DIRECTION: {mood_info['stage2_direction']}"
        f"\nAVOID IN ALL SCENES: {mood_info['stage2_negative']}"
    ) if mood_info.get("stage2_direction") else ""
    enhanced_system_prompt = SYSTEM_PROMPT + style_block + mood_block

    prompt = build_alloc_outline_prompt(
        audio_data=audio_data,
        anchor=anchor,
        style_name=style_name,
        style_description=style_description,
        style_trigger_word=style_trigger_word,
        generation_mode=generation_mode,
        candidates=candidates,
        budget=budget,
    )
    print(f"[Stage 2] Generating alloc scene outline for {n_candidates} candidate scenes...")
    print(f"[Stage 2] Sending to Gemini model: {STORYBOARD_MODEL}")

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                f"{enhanced_system_prompt}\n\n{prompt}",
                generation_config=genai.GenerationConfig(
                    temperature=0.75,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                )
            )
            raw_json = strip_json_fences(response.text.strip())
            try:
                outline = json.loads(raw_json)
            except json.JSONDecodeError:
                outline = json.loads(fix_json(raw_json))
            if not isinstance(outline, dict):
                raise ValueError("Alloc outline is not a JSON object")

            storyboard = _build_alloc_storyboard(
                outline=outline,
                audio_data=audio_data,
                anchor=anchor,
                candidates=candidates,
                budget=budget,
                clip_length=clip_length,
                generation_mode=generation_mode,
            )
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                with open(save_path, "w") as f:
                    json.dump(storyboard.model_dump(), f, indent=2)
                print(f"[Stage 2] Storyboard saved to: {save_path}")
            return storyboard
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[Stage 2] Alloc attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                prompt += (
                    "\n\nIMPORTANT: You must respond with ONLY valid JSON. "
                    "Do not use markdown code fences. Do not add any text before or after the JSON."
                )
                time.sleep(1)
            else:
                raise RuntimeError(
                    f"Failed to parse alloc storyboard JSON after {max_retries} attempts: {e}"
                )

    raise RuntimeError("Unexpected exit from alloc retry loop")


def _build_alloc_storyboard(outline, audio_data, anchor, candidates, budget,
                            clip_length, generation_mode):
    """Allocates the image budget, drops weak scenes, and turns the outline
    into a normal Storyboard (same schema as the normal path)."""
    from director import allocate_dynamic_frames, build_alloc_plan, default_transition
    from models.schemas import FrameDirective, FrameType, Scene, GenerationMode
    from utils.prompt_builder import emotion_visual_hint, lyric_emotion_for_window

    valid_transitions = VALID_TRANSITIONS
    llm_scenes = outline.get("scenes") or []
    if not isinstance(llm_scenes, list):
        llm_scenes = []
    by_id = {}
    for sc in llm_scenes:
        if not isinstance(sc, dict):
            continue
        try:
            by_id[int(sc.get("scene_id"))] = sc
        except (TypeError, ValueError):
            pass

    content_by_id = {}
    for i, cand in enumerate(candidates):
        sc = by_id.get(cand["scene_id"])
        if sc is None and i < len(llm_scenes) and isinstance(llm_scenes[i], dict):
            sc = llm_scenes[i]
        sc = sc or {}
        states = sc.get("action_states") or []
        if not isinstance(states, list):
            states = []
        states = [str(x).strip() for x in states if str(x).strip()][:7]
        action_type = str(sc.get("action_type") or "still").strip().lower()
        if action_type in ("still", "static", "hold", "none"):
            action_type = "still"
            states = []   # a still scene spends 1 image
        try:
            importance = int(sc.get("importance") or 3)
        except (TypeError, ValueError):
            importance = 3
        emotion = str(sc.get("emotion") or sc.get("mood") or "").strip()
        if not emotion:
            # Follow the words of the song when the LLM gave no feeling.
            emotion = lyric_emotion_for_window(
                audio_data, cand["start_time"], cand["end_time"]
            )
        camera_move = str(sc.get("camera_move") or "still").strip().lower()
        if camera_move not in VALID_CAMERA_MOVES:
            camera_move = "still"
        char_flag = str(sc.get("character_in_scene") or "yes").strip().lower()
        no_char = char_flag in ("no", "false", "none", "0")
        if no_char:
            action_type = "still"
            states = []   # an insert shot spends 1 image
        content_by_id[cand["scene_id"]] = {
            "scene": sc,
            "states": states,
            "action_type": action_type,
            "importance": max(1, min(5, importance)),
            "emotion": emotion,
            "camera_move": camera_move,
            "no_char": no_char,
        }

    # Guarantee one middle insert shot (no character) when the clip has 3+
    # candidate scenes and the LLM did not write one.
    if len(candidates) >= 3 and not any(content_by_id[c["scene_id"]]["no_char"]
                                        for c in candidates):
        mid_sid = candidates[len(candidates) // 2]["scene_id"]
        info = content_by_id[mid_sid]
        sc = info["scene"]
        setting = str(sc.get("setting") or "empty landscape").strip()
        hint = (emotion_visual_hint(info.get("emotion"))
                or str(sc.get("color_palette") or "").strip()
                or "soft cinematic light")
        info["no_char"] = True
        info["cutaway_prompt"] = _limit_words(f"{setting}, no people, {hint}", 20)
        info["action_type"] = "still"
        info["states"] = []

    specs = []
    for cand in candidates:
        info = content_by_id[cand["scene_id"]]
        specs.append({
            "scene_id": cand["scene_id"],
            "start_time": cand["start_time"],
            "end_time": cand["end_time"],
            "action_type": info["action_type"],
            "importance": info["importance"],
            "n_states": len(info["states"]),
        })

    allocation = allocate_dynamic_frames(specs, budget)
    kept_ids = {a["scene_id"] for a in allocation}
    dropped = [s["scene_id"] for s in specs if s["scene_id"] not in kept_ids]

    # Insert shots (no character) must not be first, last or next to each other.
    kept_seq = [a["scene_id"] for a in allocation]
    prev_cutaway = False
    for idx, sid in enumerate(kept_seq):
        info = content_by_id.get(sid, {})
        is_cut = bool(info.get("no_char"))
        if is_cut and (idx == 0 or idx == len(kept_seq) - 1 or prev_cutaway):
            info["no_char"] = False
            is_cut = False
        prev_cutaway = is_cut

    plan = build_alloc_plan(audio_data, clip_length, allocation)

    # Keep the camera work varied across the kept scenes.
    kept_moves = _diversify_camera_moves(
        [content_by_id.get(sid, {}).get("camera_move") for sid in kept_seq]
    )
    for sid, mv in zip(kept_seq, kept_moves):
        if sid in content_by_id:
            content_by_id[sid]["camera_move"] = mv

    print(f"[Stage 2] Alloc decision: budget {budget} images -> {plan.total_images} images, "
          f"{len(plan.scenes)} scene(s) kept, dropped {dropped if dropped else 'none'}")
    cutaways = [sid for sid in kept_seq if content_by_id.get(sid, {}).get("no_char")]
    print(f"[Stage 2] Insert shots (no character): {cutaways if cutaways else 'none'}")
    for a in allocation:
        print(f"[Stage 2]   scene {a['scene_id']}: {a['action_type']} ({a['profile']}) -> "
              f"{a['frames']} image(s), strength={a['strength']}, "
              f"time {a['start_time']:.2f}-{a['end_time']:.2f}s")

    new_scenes = []
    prev_emotion = ""
    for s_idx, p_scene in enumerate(plan.scenes):
        src = content_by_id.get(p_scene.scene_id, {})
        sc = src.get("scene", {})
        states = src.get("states", [])
        info = content_by_id.get(p_scene.scene_id, {})
        no_char = bool(info.get("no_char"))
        emotion = str(info.get("emotion") or "").strip()
        setting = str(sc.get("setting") or "a vivid cinematic environment").strip()
        narrative = str(sc.get("narrative") or f"Scene {s_idx + 1}").strip()
        mood = (emotion or str(sc.get("mood") or "").strip()
                or audio_data.detected_mood or "neutral").strip()
        palette = (str(sc.get("color_palette") or "").strip()
                   or emotion_visual_hint(emotion)
                   or "rich cinematic colors").strip()
        llm_transition = sc.get("transition_from_previous")
        if s_idx == 0:
            transition = llm_transition if llm_transition in valid_transitions else "dissolve"
        elif llm_transition in valid_transitions:
            transition = llm_transition
        else:
            transition = default_transition(audio_data, p_scene.start_time)
        # A real turn in feeling (for example sad -> happy) gets a fade through
        # black, so the viewer feels the scene change.
        if (s_idx > 0 and transition in ("dissolve", "hard_cut")
                and _emotion_group(prev_emotion) and _emotion_group(emotion)
                and _emotion_group(prev_emotion) != _emotion_group(emotion)):
            transition = "fade_black"
        prev_emotion = emotion
        scene_seed = (p_scene.scene_id * 7919 + 104729) % 2147483647
        camera_angle = str(sc.get("shot") or sc.get("camera_angle") or "").strip() or None
        subject_pose = str(sc.get("subject_pose") or "").strip() or None
        lighting = str(sc.get("lighting") or "").strip() or None
        kf_prompt = (str(sc.get("keyframe_prompt") or sc.get("full_prompt") or "").strip()
                     or f"{setting}, {camera_angle or 'medium shot'}, "
                        f"{subject_pose or 'standing'}, {lighting or 'soft light'}")
        kf_prompt = _limit_words(kf_prompt, 22)
        if no_char:
            # Insert shot: no character anchor, no pose/framing lead tags.
            cut_prompt = str(info.get("cutaway_prompt") or "").strip()
            if not cut_prompt:
                cut_prompt = re.sub(r"\{+\s*character_anchor\s*\}+[, ]*", "", kf_prompt).strip()
                cut_prompt = _limit_words(cut_prompt, 22)
            kf_prompt = cut_prompt or _limit_words(f"{setting}, no people, {palette}", 20)
            subject_pose = None
            camera_angle = None

        frames = []
        for j, slot in enumerate(plan.frames_for_scene(p_scene.scene_id)):
            ftype = FrameType.KEYFRAME if slot.type == "KEYFRAME" else FrameType.CONTINUATION
            if ftype == FrameType.KEYFRAME:
                frames.append(FrameDirective(
                    frame_id=slot.frame_id,
                    timestamp=slot.timestamp,
                    type=ftype,
                    hold_duration=slot.hold_duration,
                    full_prompt=kf_prompt,
                    subject_pose=subject_pose,
                    camera_angle=camera_angle,
                    lighting=lighting,
                    what_changes="keyframe",
                ))
            else:
                if (j - 1) < len(states):
                    state = states[j - 1]
                else:
                    fb = _FALLBACK_STATES.get(p_scene.profile or "small",
                                              ["small pose change"])
                    state = fb[(j - 1 - len(states)) % len(fb)]
                if generation_mode == "fast":
                    frames.append(FrameDirective(
                        frame_id=slot.frame_id,
                        timestamp=slot.timestamp,
                        type=ftype,
                        hold_duration=slot.hold_duration,
                        full_prompt=_limit_words(f"same scene, {state}", 22),
                        what_changes=state,
                    ))
                else:
                    frames.append(FrameDirective(
                        frame_id=slot.frame_id,
                        timestamp=slot.timestamp,
                        type=ftype,
                        hold_duration=slot.hold_duration,
                        modifier_prompt=_limit_words(f"same shot, same light — {state}", 18),
                        strength=p_scene.strength,
                        what_changes=state,
                    ))

        new_scenes.append(Scene(
            scene_id=s_idx + 1,
            scene_seed=scene_seed,
            start_time=p_scene.start_time,
            end_time=p_scene.end_time,
            narrative=narrative,
            setting=setting,
            mood=mood,
            color_palette=palette,
            transition_from_previous=transition,
            emotion=emotion or mood,
            character_in_scene=not no_char,
            camera_move=info.get("camera_move") or "still",
            frames=frames,
        ))
        print(f"[Stage 2]   scene {s_idx + 1}: {p_scene.start_time:.1f}-{p_scene.end_time:.1f}s "
              f"| feeling={emotion or mood or '?'} | camera={info.get('camera_move') or 'still'} "
              f"| in={transition} | {'insert shot' if no_char else 'character'} "
              f"| place: {setting[:70]}")

    main_story = str(outline.get("main_story") or "A short visual story.").strip()
    storyboard = Storyboard(
        generation_mode=GenerationMode(generation_mode),
        main_story=main_story,
        total_scenes=len(new_scenes),
        scenes=new_scenes,
        character_anchor=CharacterAnchor(**anchor),
        subject_reference_prompt=anchor.get("reference_prompt", ""),
    )
    if generation_mode == "fast":
        storyboard.style_anchor = anchor["style_anchor"]

    warnings = validate_storyboard(storyboard, generation_mode=generation_mode)
    for w in warnings:
        print(f"[Stage 2] WARNING: {w}")
    print(f"[Stage 2] Alloc storyboard ready: {storyboard.total_scenes} scene(s), "
          f"{plan.total_images} image(s)")
    return storyboard


def _limit_words(text: str, max_words: int) -> str:
    """Trims LLM prose to a short prompt the small image model can follow."""
    if not text:
        return ""
    words = " ".join(str(text).split()).split(" ")
    if len(words) <= max_words:
        return " ".join(words).strip()
    return " ".join(words[:max_words]).rstrip(",;:-–— ")


def _apply_frame_plan(storyboard, frame_plan, generation_mode, audio_data, anchor):
    """Forces the LLM-written content onto the director's timeline slots.

    The LLM returns scenes and frames with content only. This function:
      - keeps exactly the planned number of scenes and frames
      - assigns scene ids 1..N, frame ids 1..M, types, timestamps, bounds, holds
      - reuses LLM content by scene_id/frame_id, then by order
      - fills missing content with safe defaults (never empty prompts)
      - picks a valid transition per scene boundary
    """
    from models.schemas import FrameDirective, FrameType, Scene, GenerationMode
    from director import default_transition
    from utils.prompt_builder import emotion_visual_hint

    valid_transitions = VALID_TRANSITIONS
    clip_length = frame_plan.clip_length
    prev_emotion = ""

    # Index LLM content
    llm_scenes = list(storyboard.scenes or [])
    llm_scene_by_id = {}
    for sc in llm_scenes:
        try:
            llm_scene_by_id[int(sc.scene_id)] = sc
        except Exception:
            pass
    llm_frame_by_id = {}
    llm_frames_flat = []
    for sc in llm_scenes:
        for fr in sc.frames:
            llm_frames_flat.append(fr)
            try:
                llm_frame_by_id[int(fr.frame_id)] = fr
            except Exception:
                pass

    flat_index = 0
    new_scenes = []
    for s_idx, p_scene in enumerate(frame_plan.scenes):
        llm_scene = llm_scene_by_id.get(p_scene.scene_id)
        if llm_scene is None and s_idx < len(llm_scenes):
            llm_scene = llm_scenes[s_idx]

        setting = (getattr(llm_scene, "setting", None) or "a vivid cinematic environment").strip()
        narrative = (getattr(llm_scene, "narrative", None) or "").strip()
        mood = (getattr(llm_scene, "mood", None) or audio_data.detected_mood or "neutral").strip()
        emotion = (getattr(llm_scene, "emotion", None) or mood).strip()
        palette = (getattr(llm_scene, "color_palette", None)
                   or emotion_visual_hint(mood)
                   or "rich cinematic colors").strip()
        char_flag = getattr(llm_scene, "character_in_scene", None) if llm_scene else None
        if isinstance(char_flag, str):
            char_flag = char_flag.strip().lower() not in ("no", "false", "none", "0")
        camera_move = getattr(llm_scene, "camera_move", None) if llm_scene else None
        camera_move = str(camera_move).strip().lower() if camera_move else "still"
        if camera_move not in VALID_CAMERA_MOVES:
            camera_move = "still"

        # Transition: LLM value if valid, else audio-driven fallback
        llm_transition = getattr(llm_scene, "transition_from_previous", None) if llm_scene else None
        if s_idx == 0:
            transition = llm_transition if llm_transition in valid_transitions else "dissolve"
        elif llm_transition in valid_transitions:
            transition = llm_transition
        else:
            transition = default_transition(audio_data, p_scene.start_time)
        if (s_idx > 0 and transition in ("dissolve", "hard_cut")
                and _emotion_group(prev_emotion) and _emotion_group(emotion)
                and _emotion_group(prev_emotion) != _emotion_group(emotion)):
            transition = "fade_black"
        prev_emotion = emotion

        # Scene seed: keep LLM seed, else a stable deterministic value for Fast mode
        scene_seed = getattr(llm_scene, "scene_seed", None) if llm_scene else None
        if not isinstance(scene_seed, int) or scene_seed <= 0:
            scene_seed = (p_scene.scene_id * 7919 + 104729) % 2147483647

        new_frames = []
        for slot in frame_plan.frames_for_scene(p_scene.scene_id):
            fr = llm_frame_by_id.get(slot.frame_id)
            if fr is None and flat_index < len(llm_frames_flat):
                fr = llm_frames_flat[flat_index]
            flat_index += 1

            ftype = FrameType.KEYFRAME if slot.type == "KEYFRAME" else FrameType.CONTINUATION
            full_prompt = (getattr(fr, "full_prompt", None) or "").strip() or None
            modifier_prompt = (getattr(fr, "modifier_prompt", None) or "").strip() or None
            what_changes = (getattr(fr, "what_changes", None) or None)
            subject_pose = getattr(fr, "subject_pose", None) if fr else None
            camera_angle = getattr(fr, "camera_angle", None) if fr else None
            lighting = getattr(fr, "lighting", None) if fr else None
            visual_state = getattr(fr, "visual_state", None) if fr else None
            strength = getattr(fr, "strength", None) if fr else None

            if ftype == FrameType.KEYFRAME:
                if not full_prompt:
                    full_prompt = (f"{setting}, {lighting or 'soft cinema lighting'}, "
                                   f"illustration, {{{{character_anchor}}}}")
                # Keep the keyframe prompt simple: the small image model ignores
                # long, complex prompts and draws only the first few ideas.
                full_prompt = _limit_words(full_prompt, 22)
                modifier_prompt = None
                strength = None
            else:
                if generation_mode == "fast":
                    if not full_prompt:
                        if modifier_prompt:
                            full_prompt = f"same scene, {modifier_prompt}"
                        else:
                            full_prompt = (f"same {setting}, same lighting, character's head is "
                                           f"turned slightly")
                    full_prompt = _limit_words(full_prompt, 22)
                    modifier_prompt = None
                    strength = None
                else:
                    if not modifier_prompt:
                        modifier_prompt = "same shot, same light — head turned slightly left"
                    else:
                        modifier_prompt = _limit_words(modifier_prompt, 18)
                    full_prompt = None
                    if not isinstance(strength, (int, float)):
                        strength = 0.50
                    strength = float(min(max(strength, 0.40), 0.75))

            new_frames.append(FrameDirective(
                frame_id=slot.frame_id,
                timestamp=slot.timestamp,
                type=ftype,
                hold_duration=slot.hold_duration,
                full_prompt=full_prompt,
                visual_state=visual_state if ftype == FrameType.KEYFRAME else None,
                subject_pose=subject_pose if ftype == FrameType.KEYFRAME else None,
                camera_angle=camera_angle if ftype == FrameType.KEYFRAME else None,
                lighting=lighting if ftype == FrameType.KEYFRAME else None,
                modifier_prompt=modifier_prompt,
                strength=strength,
                what_changes=what_changes,
            ))

        new_scenes.append(Scene(
            scene_id=p_scene.scene_id,
            scene_seed=scene_seed,
            start_time=p_scene.start_time,
            end_time=p_scene.end_time,
            narrative=narrative or f"Scene {p_scene.scene_id}",
            setting=setting,
            mood=mood,
            color_palette=palette,
            transition_from_previous=transition,
            emotion=emotion,
            character_in_scene=char_flag,
            camera_move=camera_move,
            frames=new_frames,
        ))

    moves = _diversify_camera_moves([s.camera_move for s in new_scenes])
    for sc, mv in zip(new_scenes, moves):
        sc.camera_move = mv

    storyboard.scenes = new_scenes
    storyboard.total_scenes = len(new_scenes)
    return storyboard


def parse_storyboard_json(raw_json: str) -> Storyboard:
    """
    Parses the JSON string from Gemini into a Storyboard object.
    Handles common formatting issues.
    """
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        # Try fixing common JSON issues
        fixed = fix_json(raw_json)
        parsed = json.loads(fixed)

    # The character_anchor is always re-injected from the dedicated Call 1
    # anchor (see generate_storyboard), so strip any LLM-generated version to
    # avoid Pydantic validation failures when the LLM omits required fields.
    parsed.pop("character_anchor", None)
    storyboard = Storyboard(**parsed)
    return storyboard


def fix_json(text: str) -> str:
    """
    Attempts to fix common JSON formatting issues from LLM output.
    """
    text = text.strip()
    first_brace = text.find('{')
    if first_brace > 0:
        text = text[first_brace:]

    last_brace = text.rfind('}')
    if last_brace > 0 and last_brace < len(text) - 1:
        text = text[:last_brace + 1]

    # Fix trailing commas
    text = re.sub(r',\s*([}\]])', r'\1', text)

    # Fix missing quotes around keys (common LLM mistake)
    text = re.sub(r'([{,])\s*(\w+):', r'\1"\2":', text)

    return text


def strip_json_fences(text: str) -> str:
    """
    Strips markdown code fences from LLM response if present.
    Handles ```json, ```python, ```, etc.
    """
    text = re.sub(r'^```\w*\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)
    return text.strip()


def validate_storyboard(
    storyboard: Storyboard,
    generation_mode: str = None,
    max_frames: int = None
) -> list:
    """
    Validates the storyboard for common issues.
    Mode-aware: checks different things depending on generation_mode.

    Returns a list of warning messages (empty if all checks pass).
    """
    warnings = []
    mode = generation_mode or getattr(storyboard, 'generation_mode', None)
    if mode is None:
        mode = "quality"  # Default for backward compatibility

    if not storyboard.scenes:
        warnings.append("Storyboard has no scenes")
        return warnings

    for scene in storyboard.scenes:
        if not scene.frames:
            warnings.append(f"Scene {scene.scene_id} has no frames")
            continue

        # Check that first frame is a keyframe
        first_frame = scene.frames[0]
        if first_frame.type.value != "KEYFRAME":
            warnings.append(
                f"Scene {scene.scene_id} first frame is {first_frame.type}, expected KEYFRAME"
            )

        # Mode-specific validation
        if mode == "fast":
            # Fast mode: every frame should have full_prompt
            # CONT frames should NOT have modifier_prompt/strength
            if scene.scene_seed is None:
                warnings.append(f"Scene {scene.scene_id} has no scene_seed (required for Fast mode)")
            for frame in scene.frames:
                if not frame.full_prompt:
                    warnings.append(
                        f"Scene {scene.scene_id} frame {frame.frame_id}: no full_prompt"
                    )
                if frame.type.value == "CONTINUATION" and frame.modifier_prompt:
                    warnings.append(
                        f"Scene {scene.scene_id} frame {frame.frame_id}: CONTINUATION has modifier_prompt "
                        f"(should only have full_prompt in Fast mode)"
                    )
        else:
            # Quality mode: CONT frames should have modifier_prompt
            for frame in scene.frames:
                if frame.type.value == "CONTINUATION":
                    if not frame.modifier_prompt:
                        warnings.append(
                            f"Scene {scene.scene_id} frame {frame.frame_id}: CONTINUATION has no modifier_prompt"
                        )
                    if frame.strength is None:
                        warnings.append(
                            f"Scene {scene.scene_id} frame {frame.frame_id}: CONTINUATION has no strength"
                        )

        # Check frame timestamps are monotonic
        timestamps = [f.timestamp for f in scene.frames]
        for i in range(1, len(timestamps)):
            if timestamps[i] < timestamps[i - 1]:
                warnings.append(
                    f"Scene {scene.scene_id}: frame timestamps not monotonic "
                    f"at frame {scene.frames[i].frame_id}"
                )

        # Check scene end time
        last_ts = scene.frames[-1].timestamp
        if last_ts > scene.end_time:
            warnings.append(
                f"Scene {scene.scene_id}: last frame timestamp ({last_ts}) "
                f"exceeds end_time ({scene.end_time})"
            )

    return warnings


def _enforce_frame_distribution(storyboard, max_frames: int, unique_moments: list = None, audio_data = None):
    """
    Ensures each scene has enough continuation frames for a video-like feel.

    The LLM may not always produce 30 frames. If it produces fewer, we duplicate
    continuation frames around keyframes (within the scene) to reach the target.
    This avoids slideshow pacing by ensuring each keyframe has 2-3 followers.

    Keyframes timestamps snap to nearest unique moment when available.

    Edge cases handled:
    - Scenes with 0 frames (empty scenes from LLM errors): create a fallback keyframe
    - Scenes with only 1 frame (keyframe only, no continuations): add continuations
    - max_frames=0 or negative: no-op, leave storyboard as-is
    """
    from models.schemas import FrameDirective, FrameType

    num_scenes = len(storyboard.scenes)
    if num_scenes == 0 or max_frames is None or max_frames <= 0:
        return

    target_per_scene = max(math.ceil(max_frames / num_scenes), 3) if num_scenes > 0 else 3

    total_frames = sum(len(s.frames) for s in storyboard.scenes)

    # ── Handle empty scenes: create a fallback keyframe ───────────────────
    # If the LLM returned a scene with no frames, synthesize a minimal keyframe
    # so downstream stages don't crash on empty frame lists.
    next_frame_id = max(
        (f.frame_id for s in storyboard.scenes for f in s.frames),
        default=0
    ) + 1

    for scene in storyboard.scenes:
        if not scene.frames:
            log_msg = (f"[Stage 2] WARNING: Scene {scene.scene_id} has 0 frames — "
                       f"creating fallback keyframe")
            print(log_msg)
            fallback = FrameDirective(
                frame_id=next_frame_id,
                timestamp=scene.start_time,
                type=FrameType.KEYFRAME,
                full_prompt=f"scene at {scene.setting}, {scene.mood}, illustration, {{character_anchor}}",
                subject_pose="standing, facing camera",
                camera_angle="medium shot",
                lighting="soft diffused light",
                what_changes="fallback keyframe",
            )
            scene.frames.append(fallback)
            next_frame_id += 1

    # Recompute total after fallback creation
    total_frames = sum(len(s.frames) for s in storyboard.scenes)

    # Snap keyframe timestamps to nearest unique moment
    if unique_moments:
        um_times = [m["timestamp"] for m in unique_moments]
        for scene in storyboard.scenes:
            if scene.frames and scene.frames[0].type == FrameType.KEYFRAME:
                kf_ts = scene.frames[0].timestamp
                nearest_um = min(um_times, key=lambda u: abs(u - kf_ts))
                if abs(nearest_um - kf_ts) < 1.5:
                    scene.frames[0].timestamp = nearest_um

    # ── If we have enough frames, rebalance timestamps and return ─────────
    if total_frames >= max_frames:
        _rebalance_frame_timestamps(storyboard, audio_data)
        return

    # ── Pad scenes up to target_per_scene ──────────────────────────────────
    # Add continuation frames to bring each scene up to target_per_scene.
    for scene in storyboard.scenes:
        frames_needed = target_per_scene - len(scene.frames)
        if frames_needed <= 0:
            continue  # Scene already has enough frames

        kf = scene.frames[0]  # keyframe (guaranteed to exist after fallback logic)
        scene_end = scene.end_time
        kf_ts = kf.timestamp

        for i in range(1, frames_needed + 1):
            fractional = i / (frames_needed + 1)
            ct = kf_ts + fractional * (scene_end - kf_ts)
            if ct > scene_end:
                ct = scene_end - 0.01 * i

            # Build a specific motion prompt for the continuation.
            motion_prompt = (
                f"same scene, same pose — character's head turns slightly right, "
                f"weight shifts to right leg"
            )

            new_frame = FrameDirective(
                frame_id=next_frame_id,
                timestamp=round(ct, 2),
                type=FrameType.CONTINUATION,
                hold_duration=None,
                modifier_prompt=motion_prompt,
                strength=0.75,
                what_changes="character subtle animation: head turn and weight shift",
            )
            scene.frames.append(new_frame)
            next_frame_id += 1

    _rebalance_frame_timestamps(storyboard, audio_data)

    new_total = sum(len(s.frames) for s in storyboard.scenes)
    print(f"[Stage 2] Frame distribution enforced: {total_frames} → {new_total} frames (target: {max_frames})")


def _rebalance_frame_timestamps(storyboard, audio_data = None):
    """
    Ensures frame timestamps are monotonically increasing within each scene
    and span from scene.start_time to scene.end_time.
    """
    for scene in storyboard.scenes:
        n_frames = len(scene.frames)
        if n_frames == 0:
            continue
        if n_frames == 1:
            scene.frames[0].timestamp = scene.start_time
            continue

        # Evenly distribute timestamps from start_time to end_time,
        # but snap to beat-aligned times when possible
        if audio_data and audio_data.beat_times:
            for idx, frame in enumerate(scene.frames):
                ideal_t = scene.start_time + (scene.end_time - scene.start_time) * idx / (n_frames - 1)
                # Snap to nearest beat
                nearest_beat = min(audio_data.beat_times, key=lambda b: abs(b - ideal_t))
                if abs(nearest_beat - ideal_t) < 0.5:
                    frame.timestamp = round(nearest_beat, 2)
                else:
                    frame.timestamp = round(ideal_t, 2)
        else:
            for idx, frame in enumerate(scene.frames):
                if n_frames > 1:
                    frame.timestamp = round(
                        scene.start_time + (scene.end_time - scene.start_time) * idx / (n_frames - 1),
                        2
                    )
                else:
                    frame.timestamp = round(scene.start_time, 2)


if __name__ == "__main__":
    import argparse
    from stages.stage1_audio import analyze_audio
    from models.lora_registry import get_style, LORA_STYLES

    parser = argparse.ArgumentParser(description="Test Stage 2 storyboard generation")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("style_key", nargs="?", default="none",
                        help="Style key (default: none)")
    parser.add_argument("--mode", choices=["fast", "quality"], default="quality",
                        help="Generation mode (default: quality)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Legacy target frame count (density is preferred)")
    parser.add_argument("--clip-length", type=int, choices=[10, 20, 30], default=30,
                        help="Clip length in seconds (default 30)")
    parser.add_argument("--density", choices=["light", "standard", "dense", "max"],
                        default="standard", help="Frame density (default standard)")
    args = parser.parse_args()

    style_key = args.style_key if args.style_key in LORA_STYLES else "none"
    style = get_style(style_key)

    audio_file = args.audio_path
    analysis_path = f"./temp/{os.path.basename(audio_file)}_analysis.json"

    if os.path.exists(analysis_path):
        print(f"[Stage 2] Loading existing analysis: {analysis_path}")
        with open(analysis_path) as f:
            audio_data = AudioAnalysisResult(**json.load(f))
    else:
        print("[Stage 2] No cached analysis found, running Stage 1...")
        audio_data = analyze_audio(audio_file, save_path=analysis_path,
                                   clip_length=args.clip_length)

    storyboard = generate_storyboard(
        audio_data=audio_data,
        style_name=style["display_name"],
        style_description=style["description"],
        style_trigger_word=style["trigger_word"],
        save_path=f"./temp/{os.path.basename(audio_file)}_storyboard.json",
        generation_mode=args.mode,
        max_frames=args.max_frames,
        style_key=style_key,
        detected_mood=audio_data.detected_mood,
        clip_length=args.clip_length,
        density=args.density,
    )

    warnings = validate_storyboard(storyboard, generation_mode=args.mode, max_frames=args.max_frames)
    if warnings:
        print(f"\n[Stage 2] Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  ⚠ {w}")

    print(f"\n[Stage 2] Main story: {storyboard.main_story}")
    print(f"[Stage 2] Generation mode: {storyboard.generation_mode}")
    if storyboard.subject_description:
        print(f"[Stage 2] Subject: {storyboard.subject_description}")
    if storyboard.character_anchor:
        print(f"[Stage 2] Character anchor: {storyboard.character_anchor.full_anchor_text}")

    for scene in storyboard.scenes:
        seed_str = f", seed={scene.scene_seed}" if scene.scene_seed else ""
        print(f"\n  Scene {scene.scene_id}{seed_str}: {scene.start_time:.1f}-{scene.end_time:.1f}s")
        print(f"    Mood: {scene.mood}, Setting: {scene.setting}")
        for frame in scene.frames:
            t = "KEY" if frame.type.value == "KEYFRAME" else "CONT"
            print(f"    {t} frame {frame.frame_id} @ {frame.timestamp:.2f}s")
            if frame.full_prompt:
                print(f"      Prompt: {frame.full_prompt[:80]}...")
            elif frame.modifier_prompt:
                print(f"      Modifier: {frame.modifier_prompt[:80]}... (strength={frame.strength})")
