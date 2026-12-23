"""
AudioStory — Prompt Builder

Builds image generation prompts from audio analysis data and storyboard directives.
For v2 dual-mode: build_storyboard_prompt() is mode-aware, generating different
frame instructions depending on whether Fast or Quality mode is selected.
"""

import math

from models.schemas import AudioAnalysisResult
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────
# Mode-specific frame instruction blocks
# ─────────────────────────────────────────────────────────────────────────

FAST_MODE_FRAME_INSTRUCTIONS = """
GENERATION MODE: FAST (text2img only)

The image model is small (SD 1.5). It can draw ONE character, ONE place and
ONE simple pose per image. Keep every prompt short and concrete.

SIMPLE PROMPT RULES — CRITICAL:
- Every full_prompt: 8-20 words maximum. One simple idea per image.
- One character only. No crowds, no second character, no background people.
- One location per scene. Do not change place, time of day or outfit inside a scene.
- Use only concrete visual words: place, pose, light, style. No story words,
  no metaphors, no emotions like "freedom" or "despair".
- Do NOT write hair, eyes or clothing description — the character anchor is
  injected by the system. You may write {{character_anchor}} at the start.
- Do NOT add text, logos, borders or frames.

VISUAL TERMS — use only these:
- Shot: "wide shot", "medium shot", "close-up"
- Angle: "low angle", "high angle", "eye level"
- Pose: "standing, facing camera", "walking forward", "arm raised", "looking left"
- Light: "soft light", "warm sunset light", "neon light from the right", "harsh rim light"

Rules for KEYFRAME prompts:
- full_prompt example: "{{character_anchor}}, rain-soaked neon street at night, medium shot, standing, facing camera, neon light from the right"
- Set visual_state: the place, shot, angle and light that stay the same in this scene

Rules for CONTINUATION prompts:
- A continuation changes ONE small thing in the same frame. Describe the final
  still pose, not an action in progress.
  Good: "same street, same medium shot, head turned left, arm lowered"
  Good: "same scene, same shot, eyes closed, small smile"
  Bad: "character runs and jumps", "dramatic change", "energy shift"
- Keep the same place, shot, angle and light. Only the pose changes.
- NO modifier_prompt field — only full_prompt
- NO strength field — not applicable

The locked character anchor text is:
{character_anchor_text}

The locked style anchor is:
{style_anchor}
"""

QUALITY_MODE_FRAME_INSTRUCTIONS = """
GENERATION MODE: QUALITY (img2img)

The image model is small (SD 1.5). It can draw ONE character, ONE place and
ONE simple pose per image. Keep every prompt short and concrete.

SIMPLE PROMPT RULES — CRITICAL:
- Every frame prompt: 8-20 words maximum. One simple idea per image.
- One character only. No crowds, no second character, no background people.
- One location per scene. Do not change place, time of day or outfit inside a scene.
- Use only concrete visual words: place, pose, light, style. No story words,
  no metaphors, no emotions like "freedom" or "despair".
- Do NOT write hair, eyes or clothing description. The system adds the locked
  character anchor to every prompt automatically.

Rules for KEYFRAME prompts:
- full_prompt: a short, simple description of the new scene.
  Example: "rain-soaked neon street at night, medium shot, standing, facing camera, neon light from the right"
- subject_pose: 2-5 words, e.g. "standing, facing camera"
- camera_angle: "wide shot", "medium shot or close-up" (pick one)
- lighting: 2-5 words, e.g. "soft light", "neon light from the right"
- The keyframe is img2img from the locked reference image. The character stays
  the same person; only the place and pose change.

Rules for CONTINUATION prompts:
- modifier_prompt: 3-12 words. ONE small change in the same frame.
  Describe the final still pose, not an action in progress.
  Good: "same shot, same light — head turned left"
  Good: "same shot, same light — left arm lowered, eyes closed"
  Bad: "character blinks slowly", "character runs and jumps",
       "more dynamic", "intense motion", "energy shift"
- Start with "same shot, same light —" so the model keeps the frame.
- Change only the pose. Keep the same place, shot, angle and light.
- strength: 0.40-0.50 for a small change (head turn, eyes, small arm move),
  0.50-0.60 for a medium change (full arm raise, step forward),
  0.60-0.75 for a big change (turn around, kneel, sit down).
  Never use strength above 0.75 — the face and clothes change.
- what_changes: short note for the log
- NO full_prompt on CONTINUATION frames
"""


# ─────────────────────────────────────────────────────────────────────────
# Mode-specific JSON schema templates (embedded in prompt for LLM guidance)
# ─────────────────────────────────────────────────────────────────────────

FAST_MODE_JSON_SCHEMA = '''
{
  "generation_mode": "fast",
  "main_story": "2-3 sentence overall narrative summary",
  "total_scenes": 6,
  "character_anchor": {
    "hair": "...",
    "eyes": "...",
    "clothing": "...",
    "body": "...",
    "distinguishing": "...",
    "full_anchor_text": "...",
    "short_anchor_text": "8-12 word description with exact colors, e.g. 'teal bob hair, amber eyes, black trench coat, pink circuit patterns'",
    "style_anchor": "...",
    "reference_prompt": "..."
  },
  "style_anchor": "style anchor text from above",
  "emotional_arc": {
    "intro": "visual/emotional description of intro section",
    "buildup": "visual/emotional description of buildup section",
    "climax": "visual/emotional description of climax section",
    "outro": "visual/emotional description of outro section"
  },
  "scenes": [
    {
      "scene_id": 1,
      "scene_seed": 42,
      "start_time": 0.0,
      "end_time": 8.5,
      "narrative": "what happens in this scene",
      "setting": "physical location / environment",
      "mood": "emotional tone",
      "color_palette": "color description",
      "transition_from_previous": "cut or fade or glitch_cut",
      "frames": [
        {
          "frame_id": 1,
          "timestamp": 0.0,
          "type": "KEYFRAME",
          "full_prompt": "{{character_anchor}}, rain-soaked neon street at night, medium shot, standing, facing camera, neon light from the right",
          "visual_state": "same neon street, same medium shot, same neon light from the right",
          "subject_pose": "standing, facing camera",
          "camera_angle": "medium shot, eye level",
          "lighting": "neon light from the right",
          "what_changes": "optional"
        },
        {
          "frame_id": 2,
          "timestamp": 0.5,
          "type": "CONTINUATION",
          "full_prompt": "same street, same medium shot, same light, head turned left",
          "what_changes": "head turned left"
        }
      ]
    }
  ]
}
'''

QUALITY_MODE_JSON_SCHEMA = '''
{
  "generation_mode": "quality",
  "main_story": "2-3 sentence overall narrative summary",
  "total_scenes": 6,
  "subject_description": "overall character description",
  "subject_reference_prompt": "full prompt for generating a neutral standing pose reference image",
  "scenes": [
    {
      "scene_id": 1,
      "start_time": 0.0,
      "end_time": 8.5,
      "narrative": "what happens in this scene",
      "setting": "physical location / environment",
      "mood": "emotional tone",
      "color_palette": "color description",
      "transition_from_previous": "cut or fade or glitch_cut",
      "frames": [
        {
          "frame_id": 1,
          "timestamp": 0.0,
          "type": "KEYFRAME",
          "full_prompt": "rain-soaked neon street at night, medium shot, standing, facing camera, neon light from the right",
          "subject_pose": "standing, facing camera",
          "camera_angle": "medium shot, eye level",
          "lighting": "neon light from the right",
          "what_changes": "optional"
        },
        {
          "frame_id": 2,
          "timestamp": 0.5,
          "type": "CONTINUATION",
          "modifier_prompt": "same shot, same light — head turned left",
          "strength": 0.45,
          "what_changes": "head turned left"
        }
      ]
    }
  ]
}
'''


# ─────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────

def build_storyboard_prompt(
    audio_data: AudioAnalysisResult,
    anchor: dict,
    style_name: str,
    style_description: str,
    style_trigger_word: str,
    generation_mode: str,
    num_scenes: int,
    max_frames: int = None,
    unique_moments: list = None,
    frame_plan=None,
) -> str:
    """
    Builds the full prompt sent to Gemini for storyboard generation (Call 2).
    Mode-aware: generates different JSON schema expectations for Fast vs Quality.

    When frame_plan (director.FramePlan) is provided, the LLM is told the exact
    scene and frame slots. It only writes the content; the plan owns all
    timestamps, frame ids, types and hold durations.
    """
    significant_beats = filter_significant_beats(
        audio_data.beat_times,
        audio_data.rms_values,
        audio_data.rms_timestamps,
        audio_data.onset_times
    )

    # Limit beats to reduce prompt size (avoid TPM limits)
    beat_info = _format_beats(significant_beats[:15])
    energy_sections = _format_energy_sections(audio_data.energy_sections)

    # ── Visual direction derived from audio features ─────────────────────
    energy_hint = derive_energy_visual_hint(audio_data)
    arc_hints = derive_arc_hints(audio_data)
    lyric_symbols = extract_lyric_symbols(audio_data.transcript)
    frames_per_scene = max(2, math.ceil(max_frames / num_scenes)) if max_frames else 3

    # ── Mode-specific frame instructions ─────────────────────────────────
    if generation_mode == "fast":
        frame_instructions = FAST_MODE_FRAME_INSTRUCTIONS.format(
            character_anchor_text=anchor["full_anchor_text"],
            style_anchor=anchor["style_anchor"]
        )
        json_schema = FAST_MODE_JSON_SCHEMA
    else:
        frame_instructions = QUALITY_MODE_FRAME_INSTRUCTIONS
        json_schema = QUALITY_MODE_JSON_SCHEMA

    unique_moments_text = _format_unique_moments(unique_moments) if unique_moments else ""

    clip_seconds = getattr(frame_plan, "clip_length", None) or audio_data.duration

    if frame_plan is not None:
        plan_section = f"""
══════════════════════════════════════════════
DIRECTOR FRAME PLAN — FIXED, DO NOT CHANGE
══════════════════════════════════════════════
The system already decided WHERE every frame goes. You only write WHAT each
frame shows. Use exactly these scene ids, frame ids, frame types, counts,
timestamps and scene bounds. Do not add, remove, reorder or retime frames.

{frame_plan.summary_for_prompt()}

Rules for the plan:
- Copy scene_id, start_time, end_time, frame_id, timestamp and type from the plan exactly
- Each scene has exactly 1 KEYFRAME (first frame) and the listed CONTINUATION frames
- Scene content must fit the scene's time range and the clip length ({clip_seconds:.1f}s)
- Keyframes mark scene changes: make each scene visually distinct
- Continuations continue the SAME scene and character as their scene keyframe
"""
        distribution_section = """
══════════════════════════════════════════════
FRAME CONTENT RULES
══════════════════════════════════════════════
- Fill every planned slot. Do NOT invent new timestamps or frame counts.
- KEYFRAME prompts establish the scene in 8-20 words: place, shot, pose, light
- CONTINUATION frames describe one small static pose change in the same scene
- One single locked character only — no crowds, no second character
"""
    else:
        plan_section = ""
        distribution_section = ""

    return f"""
You are creating a storyboard for a {clip_seconds:.0f}-second {style_name} music video.

══════════════════════════════════════════════
LOCKED CHARACTER ANCHOR (use verbatim in prompts)
══════════════════════════════════════════════
Character: {anchor["full_anchor_text"]}
Style anchor: {anchor["style_anchor"]}

For Fast mode prompts, use the literal token {{character_anchor}} where
the character anchor text goes, and {{style_anchor}} where the style anchor goes.
These tokens will be substituted programmatically.

══════════════════════════════════════════════
SIMPLICITY RULES — MOST IMPORTANT
══════════════════════════════════════════════
The image model is small (SD 1.5). It can draw ONE character, ONE place and
ONE simple pose per image. A complex or vague prompt produces a bad image.

1. Every frame prompt is SHORT: 8-20 words. One idea per image.
2. ONE location per scene. Every frame in a scene stays in the same place,
   with the same light and the same outfit.
3. ONE small change per continuation frame. Example: head turned left, arm
   lowered, eyes closed, step forward. Not two changes, not a new action.
4. Use only concrete visual words (place, shot, pose, light). Do not use
   story words, metaphors or abstract emotions in prompts.
5. ONE character only. No crowds, no second person, no background people.
6. Do not write hair, eyes or clothing in frame prompts. The locked anchor
   is added to every prompt by the system.
7. Narrative and what_changes are notes for the log. They are not sent to the
   image model, so do not pack extra story detail into them.

══════════════════════════════════════════════
AUDIO ANALYSIS
══════════════════════════════════════════════
Duration: {audio_data.duration:.1f}s
Tempo: {audio_data.tempo:.1f} BPM
Overall mood: {audio_data.detected_mood}
Tonal brightness: {"bright and energetic" if audio_data.spectral_centroid_mean > 0.5 else "dark and heavy"}
Lyrics: {(audio_data.transcript or "instrumental")[:100]}

Energy sections:
{energy_sections}

Major onsets (drops/hits) at: {[round(t, 2) for t in audio_data.onset_times[:8]]}

══════════════════════════════════════════════
UNIQUE MOMENTS (keyframe candidates — most distinctive audio points)
══════════════════════════════════════════════
These timestamps have the highest combined novelty score (timbral change +
energy deviation + beat onset). Place your most visually dynamic scene at the
highest-scoring moment. Each scene boundary should snap to a nearby unique moment.

{unique_moments_text}

══════════════════════════════════════════════
AUDIO → VISUAL TRANSLATION RULES
══════════════════════════════════════════════
Apply these rules when designing scenes and frames.

{energy_hint}

CAMERA & FRAMING — Use concrete, specific terms:
- Camera angle: "low angle" (looking up at subject from below), "high angle" (looking down from above), "eye level" (viewer at subject height)
- Shot distance: "wide shot" (full body + environment), "medium shot" (waist up), "close-up" (face fills frame), "extreme close-up" (single feature like eyes)
- Character orientation: "facing camera", "profile left", "three-quarter view", "over-the-shoulder"
- Movement: "character turning left", "raising arm", "stepping forward", "nodding head", "hand to heart"

LIGHTING — Use specific descriptions:
- "single key light from upper left" (one bright light source)
- "soft diffused light" (even, shadowless, like overcast)
- "harsh rim light from behind" (backlight creates outline)
- "dappled sunlight through leaves" (patchy natural light)
- "neon glow from right side" (colored artificial light)

TRANSITION triggers:
- Onset at HIGH energy → transition_from_previous = "glitch_cut"
- Beat change without onset → transition_from_previous = "hard_cut"
- Low energy scene change → transition_from_previous = "dissolve"
- Major drop (loudest onset) → transition_from_previous = "flash_cut"
- If character changes pose → describe the pose change in what_changes

Color rules by mood:
- intense_aggressive / dark_powerful → deep reds, blacks, harsh contrasts, single harsh light source
- energetic_euphoric / uplifting_heroic → bright warm golds, whites, saturated colors, multiple light sources
- melancholic_lonely / peaceful_dreamy → desaturated blues, purples, soft gradients, fog/mist
- chaotic_anxious → mixed complementary colors, harsh shadows, broken light
- neutral_cinematic → cool neutrals, single key light, film-style contrast

Lyric symbolism to encode visually:
{lyric_symbols}

══════════════════════════════════════════════
EMOTIONAL ARC (map scenes to this)
══════════════════════════════════════════════
{arc_hints}

{plan_section}
{distribution_section}
══════════════════════════════════════════════
FRAME GENERATION INSTRUCTIONS ({generation_mode.upper()} MODE)
══════════════════════════════════════════════
{frame_instructions}

══════════════════════════════════════════════
REQUIRED JSON OUTPUT SCHEMA (CRITICAL — follow EXACTLY)
══════════════════════════════════════════════
Return ONLY valid JSON. Every field listed below MUST be present. Use exact field names and types.

{json_schema}

══════════════════════════════════════════════
STRUCTURE REQUIREMENTS
══════════════════════════════════════════════
- Exactly {len(frame_plan.scenes) if frame_plan is not None else num_scenes} scenes
- Total frames: exactly {frame_plan.total_images if frame_plan is not None else (max_frames if max_frames else 'all as planned')}
- Use the exact scene ids, frame ids, frame types, timestamps and scene start/end from the plan above
- Generation mode in output: "{generation_mode}" (lowercase)
- The "type" field for each frame MUST be exactly "KEYFRAME" or "CONTINUATION" (uppercase)
- The scenes array MUST be a top-level required field; frames are nested inside each scene
- For CONTINUATION frames in Quality mode include modifier_prompt and strength (0.40-0.75)
- For all frames in Fast mode include full_prompt (short: "same place, same shot, one small change")

Return ONLY valid JSON. Do not include any text before or after the JSON.
"""


# ─────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────

def _format_unique_moments(moments: list) -> str:
    """Formats unique moments list as readable text for the LLM prompt."""
    if not moments:
        return "No unique moments detected."
    lines = []
    for m in moments:
        lines.append(
            f"  t={m['timestamp']:.2f}s | energy={m['energy']:.2f} | "
            f"brightness={m['brightness']:.2f} | {m['description']}"
        )
    return "\n".join(lines)


def derive_energy_visual_hint(audio_data: AudioAnalysisResult) -> str:
    """Translates RMS energy profile into visual direction text for the LLM."""
    avg_e = sum(audio_data.rms_values) / len(audio_data.rms_values)
    peak_e = max(audio_data.rms_values)
    hints = []
    if peak_e > 0.85:
        hints.append("This audio has VERY high peak energy — at least one scene should use extreme close-ups, heavy saturation, and maximum visual intensity.")
    if avg_e > 0.6:
        hints.append("Overall high energy — prefer dynamic compositions, movement, diagonal lines over static balanced frames.")
    elif avg_e < 0.3:
        hints.append("Overall low energy — prefer static wide shots, muted palettes, minimal movement between continuation frames.")
    num_onsets = len(audio_data.onset_times)
    if num_onsets > 8:
        hints.append(f"High onset density ({num_onsets} hits detected) — expect frequent glitch transitions and high-impact scene cuts.")
    return "\n".join(hints) if hints else "Energy is moderate — balance dynamic and static elements."


def derive_arc_hints(audio_data: AudioAnalysisResult) -> str:
    """Maps audio energy sections to narrative arc guidance."""
    lines = []
    for s in audio_data.energy_sections:
        label = s["label"]
        energy = s["energy_label"]
        start = s["start"]
        end = s["end"]
        if label == "intro":
            visual = "Establishing shot, subdued palette, character introduced at rest or in motion toward something."
        elif label == "buildup":
            visual = "Tension rising, camera moves closer, color saturation increasing, character's emotion intensifying."
        elif label == "climax":
            visual = "Peak visual intensity, most saturated colors, most dynamic composition, character's defining moment."
        else:
            visual = "Resolution or reflection. Energy fading, wide shot, character at rest or moving away."
        lines.append(f"  [{label.upper()} | {start:.1f}s–{end:.1f}s | energy: {energy}]: {visual}")
    return "\n".join(lines)


def extract_lyric_symbols(transcript: Optional[str]) -> str:
    """Provides lyric symbolism instructions to the LLM storyboarder."""
    if not transcript or len(transcript.strip()) < 10:
        return "No lyrics detected. Drive visual symbolism entirely from audio mood and energy."
    return (
        f'Lyrics present: "{transcript[:300]}..."\n'
        "Instructions: Identify 2-3 key emotional images or metaphors from the lyrics and encode them as visual elements. "
        "Example: 'running from the dark' → scene lit from behind with character silhouette moving forward. "
        "'fire inside' → warm light source emanating from character. "
        "Do not illustrate lyrics literally — translate them into visual mood and composition."
    )


# ─────────────────────────────────────────────────────────────────────────
# Existing utilities (preserved)
# ─────────────────────────────────────────────────────────────────────────

def filter_significant_beats(
    beat_times: list, rms_values: list, rms_timestamps: list, onset_times: list
) -> list:
    """
    From all beat timestamps, extract only the most meaningful ones.
    Keeps onset beats + every regular beat with its energy value.
    """
    from utils.audio_utils import get_energy_at_time

    result = []
    for i, t in enumerate(beat_times):
        energy = get_energy_at_time(rms_values, rms_timestamps, t)
        is_onset = any(abs(t - o) < 0.1 for o in onset_times)
        result.append({
            "timestamp": round(t, 2),
            "energy": round(energy, 2),
            "is_onset": is_onset,
            "beat_index": i
        })
    return result


def _format_beats(beats: list) -> str:
    """Formats beat data as readable text for the prompt."""
    if not beats:
        return "No significant beats detected"
    lines = []
    for b in beats:
        onset_marker = " <<< ONSET" if b["is_onset"] else ""
        lines.append(f"  t={b['timestamp']:.2f}s, energy={b['energy']:.2f}{onset_marker}")
    return "\n".join(lines)


def _format_energy_sections(sections: list) -> str:
    """Formats energy sections as readable text for the prompt."""
    if not sections:
        return "No sections detected"
    lines = []
    for s in sections:
        lines.append(
            f"  {s['label']}: {s['start']:.1f}s-{s['end']:.1f}s, "
            f"energy={s['avg_energy']:.2f}, {s['energy_label']}"
        )
    return "\n".join(lines)
