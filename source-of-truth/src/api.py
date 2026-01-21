import sys
import os
from fastapi import APIRouter, HTTPException
from .manager import job_manager

router = APIRouter()

@router.post("/jobs/setup")
def setup_job():
    """
    Download the dataset: python -m nanochat.dataset -n 8
    (Note: speedrun.sh does a background download of 240 shards too, we'll keep it simple for now and just do the foreground one or both)
    """
    # Just the foreground one for now to ensure it works
    cmd = [sys.executable, "-m", "src.dataset", "-n", "8"]
    job_id = job_manager.submit_job(cmd, "dataset_setup")
    return {"job_id": job_id, "status": "submitted"}

@router.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    info = job_manager.get_job(job_id)
    if not info:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Read last few lines of log?
    log_content = ""
    if os.path.exists(info['log_file']):
        try:
            with open(info['log_file'], "r") as f:
                # Read last 1000 chars roughly
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(size - 2000, 0))
                log_content = f.read()
        except:
            log_content = "Could not read log file."
            
    return {**info, "recent_logs": log_content}

@router.get("/jobs")
def list_jobs():
    return job_manager.list_jobs()
