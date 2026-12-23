"""
AudioStory — Job Manager

Thread-safe registry for long-running pipeline jobs, persisted to disk.

Every job is saved at temp/<job_id>/job.json after each state change, log line
and frame checkpoint. A server restart or a ComfyUI drop therefore does not
lose the job: the job is marked "interrupted" (resumable) and the user can
resume from the last finished frame.

Each job tracks:
  - status: pending → running → completed | failed | cancelled | interrupted
  - current stage (1-4), stage progress message
  - console-style log entries (timestamped, capped at MAX_LOG_ENTRIES)
  - request params (audio path, style, mode, clip length, density, gen params)
  - frame progress (completed/total, measured seconds per frame, ETA)
  - error details (if failed/interrupted)
  - final result dict (if completed)
"""

import os
import json
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class LogEntry:
    """A single console log line from the pipeline."""
    timestamp: str
    message: str
    msg_type: str  # "info", "success", "warn", "error"

    def to_dict(self) -> Dict[str, str]:
        return {"timestamp": self.timestamp, "message": self.message, "type": self.msg_type}


@dataclass
class JobState:
    """In-memory state for a single pipeline job (also saved to disk)."""
    job_id: str
    status: str = "pending"  # pending → running → completed | failed | cancelled | interrupted
    current_stage: int = 0   # 0 = not started, 1-4 = stage number
    stage_progress_msg: str = ""
    logs: List[LogEntry] = field(default_factory=list)
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    cancelled: bool = False
    resumable: bool = False
    params: Dict[str, Any] = field(default_factory=dict)
    progress: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_logs: bool = True) -> Dict[str, Any]:
        d = {
            "job_id": self.job_id,
            "status": self.status,
            "current_stage": self.current_stage,
            "stage_progress_msg": self.stage_progress_msg,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "error": self.error,
            "cancelled": self.cancelled,
            "resumable": self.resumable,
            "params": self.params,
            "progress": self.progress,
        }
        if include_logs:
            d["logs"] = [e.to_dict() for e in self.logs]
        if self.result is not None:
            d["result"] = self.result
        return d


# ── Thread-safe job registry ────────────────────────────────────────────────────

_jobs: Dict[str, JobState] = {}
_lock = threading.Lock()


def _jobs_root() -> str:
    return os.environ.get("OUTPUT_DIR", "./temp")


def _job_state_path(job_id: str) -> str:
    return os.path.join(_jobs_root(), job_id, "job.json")


def _flag_after_frame(frame_path: Optional[str]) -> None:
    if frame_path:
        os.environ["LAST_FRAME"] = frame_path


def _persist_unlocked(job: JobState) -> None:
    """Writes the job state to temp/<job_id>/job.json (atomic replace).

    Caller must hold _lock.
    """
    try:
        path = _job_state_path(job.job_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = job.to_dict(include_logs=True)
        data["saved_at"] = time.time()
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception:
        # Persistence must never crash the pipeline (e.g. read-only disk)
        pass


def create_job(job_id: str, params: Optional[Dict[str, Any]] = None) -> JobState:
    """Create a new job entry and return it."""
    job = JobState(job_id=job_id, params=params or {})
    with _lock:
        _jobs[job_id] = job
        _persist_unlocked(job)
    return job


def get_job(job_id: str) -> Optional[JobState]:
    """Retrieve a job by ID. Returns None if not found."""
    with _lock:
        return _jobs.get(job_id)


def update_job(
    job_id: str,
    *,
    status: str = None,
    current_stage: int = None,
    stage_progress_msg: str = None,
    error: str = None,
    result: Dict[str, Any] = None,
    cancelled: bool = None,
    end_time: Optional[float] = None,
    resumable: bool = None,
    params: Dict[str, Any] = None,
    progress: Dict[str, Any] = None,
) -> JobState:
    """Update a job's state. Only non-None fields are changed."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        if status is not None:
            job.status = status
        if current_stage is not None:
            job.current_stage = current_stage
        if stage_progress_msg is not None:
            job.stage_progress_msg = stage_progress_msg
        if error is not None:
            job.error = error
        if result is not None:
            job.result = result
        if cancelled is not None:
            job.cancelled = cancelled
        if resumable is not None:
            job.resumable = resumable
        if params is not None:
            job.params.update(params)
        if progress is not None:
            job.progress.update(progress)
        if status == "running" and job.start_time is None:
            job.start_time = time.time()
        if status in ("completed", "failed", "cancelled", "interrupted") and job.end_time is None:
            job.end_time = time.time()
        if status == "running":
            # A resumed or restarted job is active again
            job.end_time = None
            job.error = None
        if end_time is not None:
            job.end_time = end_time
        _persist_unlocked(job)
        return job


# Maximum log entries kept in memory per job (also persisted).
MAX_LOG_ENTRIES = 400


def log_progress(job_id: Optional[str], msg: str, msg_type: str = "info") -> None:
    """
    Log a progress message for a job. Prints to stdout AND appends to the job's
    logs list (persisted), so the frontend and resumed jobs keep the history.
    """
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [{msg_type.upper()}] {msg}")

    if job_id:
        with _lock:
            job = _jobs.get(job_id)
            if job:
                job.logs.append(LogEntry(
                    timestamp=timestamp,
                    message=msg,
                    msg_type=msg_type,
                ))
                if len(job.logs) > MAX_LOG_ENTRIES:
                    del job.logs[:len(job.logs) - MAX_LOG_ENTRIES]
                _persist_unlocked(job)


def report_frame_progress(
    job_id: Optional[str],
    completed_frames: int,
    total_frames: int,
    avg_seconds_per_frame: Optional[float] = None,
    elapsed_seconds: Optional[float] = None,
) -> None:
    """Stores frame progress + measured speed so the UI can show thumbnails,
    a progress bar and a time estimate based on real speed."""
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return
        prog = job.progress or {}
        prog["completed_frames"] = int(completed_frames)
        prog["total_frames"] = int(total_frames)
        if elapsed_seconds is not None and completed_frames > 0:
            measured = elapsed_seconds / completed_frames
            prog["avg_seconds_per_frame"] = round(measured, 2)
            avg_seconds_per_frame = measured
        elif avg_seconds_per_frame is not None:
            prog["avg_seconds_per_frame"] = round(avg_seconds_per_frame, 2)
        avg = prog.get("avg_seconds_per_frame")
        if avg is not None:
            remaining = max(0, int(total_frames) - int(completed_frames))
            prog["eta_seconds"] = round(float(avg) * remaining, 1)
        job.progress = prog
        _persist_unlocked(job)


def cancel_job(job_id: str) -> bool:
    """Request cancellation of a running job."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return False
        job.cancelled = True
        job.status = "cancelled"
        job.end_time = job.end_time or time.time()
        _persist_unlocked(job)
        return True


def is_cancelled(job_id: Optional[str]) -> bool:
    """Check if a job has been cancelled. Call this at stage/frame boundaries."""
    if not job_id:
        return False
    with _lock:
        job = _jobs.get(job_id)
        return job.cancelled if job else False


def mark_interrupted(job_id: Optional[str], error: str) -> None:
    """Marks a job as interrupted/resumable (ComfyUI drop, server stop, etc.)."""
    if not job_id:
        return
    update_job(
        job_id,
        status="interrupted",
        error=str(error),
        resumable=True,
        end_time=time.time(),
        stage_progress_msg="Interrupted — resume from the last finished frame",
    )


def load_jobs_from_disk(mark_orphans: bool = True) -> int:
    """Restores persisted jobs from temp/*/job.json at server startup.

    Jobs that were running/pending when the process stopped are marked
    'interrupted' and resumable, so the UI can offer a Resume button.
    """
    root = _jobs_root()
    loaded = 0
    if not os.path.isdir(root):
        return 0
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return 0
    for name in entries:
        path = os.path.join(root, name, "job.json")
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            job_id = data.get("job_id") or name
            logs = [
                LogEntry(
                    timestamp=e.get("timestamp", ""),
                    message=e.get("message", ""),
                    msg_type=e.get("type", "info"),
                )
                for e in (data.get("logs") or [])
            ]
            job = JobState(
                job_id=job_id,
                status=data.get("status", "pending"),
                current_stage=data.get("current_stage", 0) or 0,
                stage_progress_msg=data.get("stage_progress_msg", ""),
                logs=logs,
                start_time=data.get("start_time"),
                end_time=data.get("end_time"),
                error=data.get("error"),
                result=data.get("result"),
                cancelled=bool(data.get("cancelled")),
                resumable=bool(data.get("resumable")),
                params=data.get("params") or {},
                progress=data.get("progress") or {},
            )
            if mark_orphans and job.status in ("running", "pending"):
                job.status = "interrupted"
                job.resumable = True
                job.end_time = job.end_time or time.time()
                job.stage_progress_msg = "Interrupted by server restart — resume available"
            with _lock:
                _jobs[job_id] = job
                if mark_orphans and job.status == "interrupted":
                    _persist_unlocked(job)
            loaded += 1
        except Exception:
            continue
    return loaded


def list_jobs(limit: int = 100) -> List[Dict[str, Any]]:
    """Summaries for the frontend jobs list (newest first)."""
    load_jobs_from_disk(mark_orphans=False)
    with _lock:
        jobs = list(_jobs.values())
    jobs.sort(key=lambda j: (j.start_time or 0), reverse=True)
    out = []
    for j in jobs[:limit]:
        params = j.params or {}
        prog = j.progress or {}
        out.append({
            "job_id": j.job_id,
            "status": j.status,
            "resumable": j.resumable,
            "current_stage": j.current_stage,
            "style": params.get("style_key") or params.get("style"),
            "mode": params.get("generation_mode"),
            "clip_length": params.get("clip_length"),
            "density": params.get("density"),
            "total_frames": prog.get("total_frames"),
            "completed_frames": prog.get("completed_frames"),
            "eta_seconds": prog.get("eta_seconds"),
            "start_time": j.start_time,
            "end_time": j.end_time,
            "error": j.error,
            "video_available": bool(j.result and j.result.get("output_path")),
        })
    return out
