import sys
import os
import shutil
from fastapi import APIRouter, HTTPException
from .manager import job_manager
from .config import settings
import torch
import random
from pydantic import BaseModel
from ..nanochat.checkpoint_manager import load_model, load_model_from_dir
from ..nanochat.tokenizer import get_tokenizer
from ..nanochat.common import get_base_dir

router = APIRouter()


@router.post("/jobs/setup")
def setup_job():
    """
    Copy source data (e.g., tinyshakespeare/input.txt) to data/base_data/input.txt
    Runs as a background job via job_manager.
    """
    source_of_truth = os.environ.get("SOURCE_OF_TRUTH", "")
    cmd = [
        sys.executable, "-m", "src.nanochat.copy_local",
        f"--source_dir={source_of_truth}",
        "--filename=input.txt"
    ]
    job_id = job_manager.submit_job(cmd, "copy_local")
    return {"job_id": job_id, "status": "submitted"}

@router.post("/jobs/tokenizer")
def train_tokenizer():
    """
    Train tokenizer: python -m .tok_train ...
    """
    cmd = [
        sys.executable, "-m", "src.nanochat.tok_train", 
        "--max_chars=2000000000", 
        "--vocab_size=4096",
        "--input_file=base_data/input.txt"
    ]
    job_id = job_manager.submit_job(cmd, "tokenizer_train")
    return {"job_id": job_id, "status": "submitted"}


@router.post("/jobs/tokenizereval")
def evaluate_tokenizer():
    """
    Train tokenizer: python -m src.nanochat.tok_eval ...
    """
    cmd = [
        sys.executable, "-m", "src.nanochat.tok_eval",
        "--input_file=base_data/input.txt"
    ]
    job_id = job_manager.submit_job(cmd, "tokenizer_eval")
    return {"job_id": job_id, "status": "submitted"}

@router.post("/jobs/pretrain")
def run_pretrain(wandb_run: str = "dummy"):
    """
    Base model pretraining: torchrun ...
    """
    # Check if torchrun is in path or use [sys.executable, "-m", "torch.distributed.run"] ?
    # speedrun.sh uses `torchrun`. We'll try to find it or standard python -m torch.distributed.launch
    # But let's assume `torchrun` is on path since speedrun.sh assumes it.
    # To be safer we can use sys.executable -m torch.distributed.run
    cmd = [
        "torchrun", 
        "--standalone", 
        f"--nproc_per_node={settings.NPROC_PER_NODE}",
        "-m", "src.nanochat.cpu_train", 
        "--", 
        "--depth=1", 
        "--target_param_data_ratio=20", 
        f"--run={wandb_run}",
        "--no-compile",
        "--dataloader_workers=1",
        "--input_file=base_data/input.txt"
    ]
    job_id = job_manager.submit_job(cmd, "cpu_train")
    return {"job_id": job_id, "status": "submitted"}

@router.post("/jobs/midtrain")
def run_midtrain(wandb_run: str = "dummy"):
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={settings.NPROC_PER_NODE}",
        "-m", "scripts.mid_train",
        "--",
        f"--run={wandb_run}"
    ]
    job_id = job_manager.submit_job(cmd, "mid_train")
    return {"job_id": job_id, "status": "submitted"}

@router.post("/jobs/sft")
def run_sft(wandb_run: str = "dummy"):
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={settings.NPROC_PER_NODE}",
        "-m", "scripts.chat_sft",
        "--",
        f"--run={wandb_run}"
    ]
    job_id = job_manager.submit_job(cmd, "sft_train")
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


# -----------------------------------------------------------------------------
# Inference Endpoint

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 0.8
    top_k: int = 200
    seed: int = None # None = random seed
    model_tag: str = None # optional specific model

# Global cache for the loaded model
inference_model = None
inference_tokenizer = None

@router.post("/inference/generate")
def generate_text(req: GenerateRequest):
    global inference_model, inference_tokenizer
    
    # 1. Lazy load the model
    if inference_model is None:
        print("Lazy loading model for inference...")
        # Ensure base dir is correct for local dev if not set
        if "NANOCHAT_BASE_DIR" not in os.environ:
             os.environ["NANOCHAT_BASE_DIR"] = os.path.join(os.getcwd(), "data")
             
        device = torch.device("cpu")
        # Load the latest base model
        inference_model, inference_tokenizer, _ = load_model("base", device, phase="eval", model_tag=req.model_tag)
        inference_model.eval()
        print("Model loaded.")

    # 2. Encode
    start_ids = inference_tokenizer.encode(req.prompt, prepend="<|bos|>")
    
    # 3. Generate
    # We use the generate() validation logic from cpu_sample.py / gpt.py
    # But gpt.py generate() yields tokens. We want to collect them.
    
    output_ids = []
    # Use random seed if not specified
    actual_seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
    
    gen = inference_model.generate(
        start_ids, 
        max_tokens=req.max_new_tokens, 
        temperature=req.temperature, 
        top_k=req.top_k, 
        seed=actual_seed
    )
    
    for token in gen:
        output_ids.append(token)
        
    # 4. Decode
    generated_text = inference_tokenizer.decode(output_ids)
    
    return {
        "prompt": req.prompt,
        "generated_text": generated_text,
        "full_text": req.prompt + generated_text # simplified (might be slightly off if BOS included)
    }

