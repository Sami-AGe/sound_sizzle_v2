"""
Recovery script — thin CLI wrapper around the built-in resume support.

Usage:
    cd backend && python3 recover_job.py <job_id> [audio_path]

Jobs are checkpointed to temp/<job_id>/job.json and
temp/<job_id>/generation_progress.json after every finished frame. If the
server restarts or ComfyUI drops, resume from the last finished frame with:

  - the frontend "Resume job" button, or POST /jobs/{job_id}/resume
  - this script (optional audio_path only needed for old jobs without saved params)

The old custom recovery code (which re-generated frames as text-to-image and
could create grey placeholders) has been removed.
"""
import os
import sys

from dotenv import load_dotenv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from job_manager import load_jobs_from_disk, get_job, update_job, log_progress
from pipeline import resume_pipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 recover_job.py <job_id> [audio_path]")
        print("  e.g. python3 recover_job.py 3d2b50fe")
        sys.exit(1)

    job_id = sys.argv[1]
    audio_arg = sys.argv[2] if len(sys.argv) > 2 else None

    load_jobs_from_disk(mark_orphans=True)
    job = get_job(job_id)
    if job is None:
        print(f"[Recovery] Job {job_id} not found in {os.environ.get('OUTPUT_DIR', './temp')}")
        sys.exit(1)

    if audio_arg and os.path.isfile(audio_arg):
        update_job(job_id, params={"audio_path": os.path.abspath(audio_arg)})

    if job.status == "completed":
        print(f"[Recovery] Job {job_id} is already completed.")
        return

    print(f"[Recovery] Resuming job {job_id} (status was {job.status})...")
    log_progress(job_id, f"[Recovery] CLI resume requested for job {job_id}", "info")
    try:
        result = resume_pipeline(job_id)
    except Exception as e:
        print(f"[Recovery] Resume failed: {e}")
        sys.exit(1)

    print(f"[Recovery] Finished with status: {result.get('status')}")
    if result.get("output_path"):
        print(f"[Recovery] Video: {result['output_path']}")
    elif result.get("error"):
        print(f"[Recovery] {result['error']}")


if __name__ == "__main__":
    main()
