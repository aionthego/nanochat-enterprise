import sys
import os
from fastapi import APIRouter, HTTPException
from .manager import job_manager

router = APIRouter()

@router.post("/jobs/tokenizer")
def train_tokenizer():
    """
    Train tokenizer: python -m src.tok_train ...
    """
    cmd = [
        sys.executable, "-m", "src.tok_train", 
        "--max_chars=2000000000", 
        "--vocab_size=65536"
    ]
    job_id = job_manager.submit_job(cmd, "tokenizer_train")
    return {"job_id": job_id, "status": "submitted"}
