"""
AudioStory — Director

Decides WHERE frames go. The LLM only writes WHAT each frame shows.

The director reads the Stage 1 audio analysis and builds a frame plan:
  - scene boundaries and keyframe timestamps (drops, downbeats, big energy
    changes, unique moments, beats)
  - continuation timestamps spread inside each scene (snapped to beats/onsets
    when one is close)
  - hold durations so timestamps are strictly increasing and the total equals
    the selected clip length

The plan is deterministic for a given (audio_data, clip_length, density).
Stage 2 sends the plan to the LLM and then forces every returned frame onto
the planned slot (id, type, timestamp, scene, hold duration).
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


# Density → generated images per second of clip.
# Output video stays at the Stage 4 frame rate; frame interpolation fills the
# gaps between generated images when it is enabled.
DENSITY_IMAGES_PER_SECOND: Dict[str, float] = {
    "light": 0.5,
    "standard": 1.0,
    "dense": 2.0,
    "max": 5.0,
}
DEFAULT_DENSITY = "standard"

VALID_CLIP_LENGTHS = (10, 20, 30)
DEFAULT_CLIP_LENGTH = 30

# Scene pacing: roughly one keyframe every 5 seconds. Longer scenes mean fewer
# character/style resets and simpler, easier-to-draw storyboards.
SECONDS_PER_SCENE = 5.0
MIN_SCENE_SECONDS = 1.5


@dataclass
class PlannedFrame:
    frame_id: int
    scene_id: int
    timestamp: float
    type: str                 # "KEYFRAME" | "CONTINUATION"
    hold_duration: float


@dataclass
class PlannedScene:
    scene_id: int
    start_time: float
    end_time: float
    keyframe_timestamp: float
    frame_ids: List[int] = field(default_factory=list)


@dataclass
class FramePlan:
    clip_length: float
    density: str
    images_per_second: float
    total_images: int
    frames: List[PlannedFrame]
    scenes: List[PlannedScene]

    def frames_for_scene(self, scene_id: int) -> List[PlannedFrame]:
        return [f for f in self.frames if f.scene_id == scene_id]

    def summary_for_prompt(self) -> str:
        """Human-readable plan sent to the LLM. The LLM must fill every slot."""
        lines = []
        for scene in self.scenes:
            lines.append(
                f"Scene {scene.scene_id} | {scene.start_time:.2f}s-{scene.end_time:.2f}s "
                f"| KEYFRAME at {scene.keyframe_timestamp:.2f}s"
            )
            for pf in self.frames_for_scene(scene.scene_id):
                lines.append(
                    f"  frame {pf.frame_id}: {pf.type} @ {pf.timestamp:.2f}s "
                    f"(holds {pf.hold_duration:.2f}s)"
                )
        return "\n".join(lines)


def normalize_density(density: Optional[str]) -> str:
    if not density:
        return DEFAULT_DENSITY
    d = str(density).strip().lower()
    return d if d in DENSITY_IMAGES_PER_SECOND else DEFAULT_DENSITY


def normalize_clip_length(clip_length: Any, audio_duration: Optional[float] = None) -> float:
    """Returns a clip length in seconds. Falls back to 30 (or the audio length)."""
    try:
        value = float(clip_length) if clip_length is not None else float(DEFAULT_CLIP_LENGTH)
    except (TypeError, ValueError):
        value = float(DEFAULT_CLIP_LENGTH)
    if value <= 0:
        value = float(DEFAULT_CLIP_LENGTH)
    max_len = float(DEFAULT_CLIP_LENGTH)
    if audio_duration is not None and audio_duration > 0:
        max_len = min(max_len, float(audio_duration))
    return min(value, max_len)


def target_image_count(clip_length: float, density: str) -> int:
    ips = DENSITY_IMAGES_PER_SECOND[normalize_density(density)]
    return max(2, int(round(clip_length * ips)))


# ─────────────────────────────────────────────────────────────────────────
# Audio lookup helpers (deliberately dependency-free: usable in tests)
# ─────────────────────────────────────────────────────────────────────────

def _nearest_value(times: List[float], values: List[float], t: float) -> float:
    if not times or not values or len(times) != len(values):
        return 0.0
    lo, hi = 0, len(times) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    idx = lo
    if idx > 0 and abs(times[idx - 1] - t) <= abs(times[idx] - t):
        idx -= 1
    return float(values[idx])


def _energy_at(audio_data, t: float) -> float:
    return _nearest_value(
        list(getattr(audio_data, "rms_timestamps", None) or []),
        list(getattr(audio_data, "rms_values", None) or []),
        t,
    )


def _novelty_at(audio_data, t: float) -> float:
    novelty = getattr(audio_data, "novelty_scores", None)
    times = getattr(audio_data, "rms_timestamps", None)
    if not novelty or not times:
        return 0.0
    n = min(len(novelty), len(times))
    return _nearest_value(list(times[:n]), list(novelty[:n]), t)


def _event_times(audio_data) -> Dict[str, List[float]]:
    beats = [float(x) for x in (getattr(audio_data, "beat_times", None) or [])]
    onsets = [float(x) for x in (getattr(audio_data, "onset_times", None) or [])]
    downbeats = [float(x) for x in (getattr(audio_data, "downbeat_times", None) or [])]
    moments = []
    for m in (getattr(audio_data, "unique_moments", None) or []):
        ts = m.get("timestamp") if isinstance(m, dict) else None
        if ts is not None:
            moments.append(float(ts))
    return {"beats": beats, "onsets": onsets, "downbeats": downbeats, "moments": moments}


def _min_dist(times: List[float], t: float) -> Optional[float]:
    if not times:
        return None
    return min(abs(x - t) for x in times)


def _moment_score(audio_data, events: Dict[str, List[float]], t: float) -> float:
    """Higher = better place for a scene keyframe."""
    energy = _energy_at(audio_data, t)
    # Energy change across a 0.5s window: rises (drops) score higher than falls
    before = 0.0
    after = 0.0
    rms_ts = list(getattr(audio_data, "rms_timestamps", None) or [])
    rms_vals = list(getattr(audio_data, "rms_values", None) or [])
    if rms_ts and rms_vals:
        before = _energy_at(audio_data, max(0.0, t - 0.4))
        after = _energy_at(audio_data, t + 0.4)
    energy_rise = max(0.0, after - before)
    energy_jump = max(energy_rise, abs(after - before) * 0.5)

    onset_d = _min_dist(events["onsets"], t)
    downbeat_d = _min_dist(events["downbeats"], t)
    beat_d = _min_dist(events["beats"], t)
    moment_d = _min_dist(events["moments"], t)

    onset_bonus = 1.0 if (onset_d is not None and onset_d <= 0.12) else (
        0.5 if (onset_d is not None and onset_d <= 0.30) else 0.0)
    downbeat_bonus = 1.0 if (downbeat_d is not None and downbeat_d <= 0.12) else (
        0.5 if (downbeat_d is not None and downbeat_d <= 0.30) else 0.0)
    beat_bonus = 1.0 if (beat_d is not None and beat_d <= 0.12) else 0.0
    moment_bonus = 1.0 if (moment_d is not None and moment_d <= 0.25) else 0.0

    novelty = _novelty_at(audio_data, t)
    return (
        0.22 * energy
        + 0.28 * min(1.0, energy_jump * 2.0)
        + 0.18 * onset_bonus
        + 0.14 * downbeat_bonus
        + 0.10 * moment_bonus
        + 0.05 * beat_bonus
        + 0.03 * novelty
    )


def _scene_count_for(clip_length: float, total_images: int) -> int:
    if clip_length <= SECONDS_PER_SCENE:
        target = 1
    else:
        target = int(math.ceil(clip_length / SECONDS_PER_SCENE))
    # Each scene needs at least 1 keyframe + 1 continuation
    max_by_images = max(1, total_images // 2)
    max_by_gap = max(1, int(clip_length // MIN_SCENE_SECONDS))
    return max(1, min(target, max_by_images, max_by_gap, 8))


def _choose_keyframe_times(audio_data, clip_length: float, scene_count: int) -> List[float]:
    if scene_count <= 1:
        return [0.0]

    events = _event_times(audio_data)
    feature_times = (
        events["onsets"] + events["downbeats"] + events["moments"] + events["beats"]
    )
    segment = clip_length / scene_count
    min_gap = max(0.8, min(MIN_SCENE_SECONDS, segment * 0.6))

    keyframes = [0.0]
    for i in range(1, scene_count):
        target = clip_length * i / scene_count
        half_window = max(0.7, segment * 0.32)
        lo = max(keyframes[-1] + min_gap, target - half_window)
        hi = min(clip_length - 0.25, target + half_window)
        if hi <= lo:
            chosen = min(clip_length - 0.25, max(keyframes[-1] + 0.1, target))
            keyframes.append(round(chosen, 3))
            continue

        candidates = [target]
        # Dense grid so energy changes are found even without beat events
        step = 0.2
        g = math.ceil(lo / step) * step
        while g <= hi + 1e-6:
            candidates.append(g)
            g += step
        for ft in feature_times:
            if lo <= ft <= hi:
                candidates.append(ft)
        # Nudge event candidates slightly so the chosen timestamp lands on them
        nudged = []
        for c in candidates:
            for ev in feature_times:
                if abs(ev - c) <= 0.06:
                    nudged.append(ev)
        candidates.extend(nudged)

        best_t = target
        best_score = -1.0
        for c in candidates:
            if not (lo <= c <= hi):
                continue
            if c <= keyframes[-1] + min_gap - 0.05:
                continue
            # Small penalty for drifting far from the even-pacing target
            pace_penalty = 0.05 * (abs(c - target) / max(half_window, 0.01))
            s = _moment_score(audio_data, events, c) - pace_penalty
            if s > best_score:
                best_score = s
                best_t = c
        # Snap to nearest beat/onset if very close
        if events["onsets"] or events["beats"] or events["downbeats"]:
            nearest = None
            for ev in feature_times:
                if lo <= ev <= hi and ev > keyframes[-1] + min_gap - 0.05:
                    if nearest is None or abs(ev - best_t) < abs(nearest - best_t):
                        nearest = ev
            if nearest is not None and abs(nearest - best_t) <= 0.18:
                best_t = nearest
        keyframes.append(round(best_t, 3))

    return keyframes


def _allocate_images(total_images: int, scene_durations: List[float]) -> List[int]:
    """Every scene gets at least 2 images (keyframe + continuation)."""
    n_scenes = len(scene_durations)
    total_images = max(total_images, 2 * n_scenes)
    alloc = [2] * n_scenes
    remaining = total_images - 2 * n_scenes
    if remaining <= 0:
        return alloc
    duration_sum = sum(scene_durations) or 1.0
    exact = [remaining * (d / duration_sum) for d in scene_durations]
    floors = [int(math.floor(x)) for x in exact]
    for i in range(n_scenes):
        alloc[i] += floors[i]
    left = remaining - sum(floors)
    order = sorted(range(n_scenes), key=lambda i: exact[i] - floors[i], reverse=True)
    for i in order[:left]:
        alloc[i] += 1
    return alloc


def _snap_continuation(t: float, prev_t: float, end: float,
                       events: List[float], snap_window: float) -> float:
    if not events:
        return t
    nearest = min(events, key=lambda e: abs(e - t))
    if abs(nearest - t) <= snap_window and nearest > prev_t + 0.05 and nearest < end - 0.02:
        return nearest
    return t


def build_frame_plan(
    audio_data,
    clip_length: Any = DEFAULT_CLIP_LENGTH,
    density: Optional[str] = DEFAULT_DENSITY,
) -> FramePlan:
    """Builds the complete frame/timestamp plan for a job."""
    density = normalize_density(density)
    ips = DENSITY_IMAGES_PER_SECOND[density]
    duration = normalize_clip_length(clip_length, getattr(audio_data, "duration", None))
    total_images = target_image_count(duration, density)

    scene_count = _scene_count_for(duration, total_images)
    total_images = max(total_images, 2 * scene_count)
    keyframes = _choose_keyframe_times(audio_data, duration, scene_count)

    # Scene bounds: scene i runs from keyframe i to keyframe i+1 (last → clip end)
    bounds = []
    for i, kf in enumerate(keyframes):
        start = kf
        end = keyframes[i + 1] if i + 1 < len(keyframes) else duration
        bounds.append((start, end))

    alloc = _allocate_images(total_images, [e - s for s, e in bounds])
    events = _event_times(audio_data)
    snap_events = sorted(set(events["beats"] + events["onsets"] + events["downbeats"]))

    plan_frames: List[PlannedFrame] = []
    plan_scenes: List[PlannedScene] = []
    frame_id = 0

    for s_idx, ((start, end), n_frames) in enumerate(zip(bounds, alloc)):
        scene_id = s_idx + 1
        spacing = (end - start) / n_frames
        snap_window = min(0.16, spacing * 0.30)
        scene_frame_ids = []
        times = [start]
        prev_t = start
        for j in range(1, n_frames):
            t = start + spacing * j
            t = _snap_continuation(t, prev_t, end, snap_events, snap_window)
            t = max(prev_t + 0.05, min(t, end - 0.02))
            times.append(round(t, 3))
            prev_t = times[-1]

        for j, t in enumerate(times):
            frame_id += 1
            hold = (times[j + 1] if j + 1 < len(times) else end) - t
            hold = max(0.01, round(hold, 3))
            plan_frames.append(PlannedFrame(
                frame_id=frame_id,
                scene_id=scene_id,
                timestamp=round(t, 3),
                type="KEYFRAME" if j == 0 else "CONTINUATION",
                hold_duration=hold,
            ))
            scene_frame_ids.append(frame_id)

        plan_scenes.append(PlannedScene(
            scene_id=scene_id,
            start_time=round(start, 3),
            end_time=round(end, 3),
            keyframe_timestamp=round(start, 3),
            frame_ids=scene_frame_ids,
        ))

    return FramePlan(
        clip_length=duration,
        density=density,
        images_per_second=ips,
        total_images=frame_id,
        frames=plan_frames,
        scenes=plan_scenes,
    )


def default_transition(audio_data, boundary_time: float) -> str:
    """Fallback transition when the LLM does not supply a valid one."""
    events = _event_times(audio_data)
    energy = _energy_at(audio_data, max(0.0, boundary_time - 0.1))
    onset_near = _min_dist(events["onsets"], boundary_time)
    if onset_near is not None and onset_near <= 0.15:
        return "flash_cut" if energy >= 0.75 else "glitch_cut"
    if energy < 0.35:
        return "dissolve"
    return "hard_cut"
