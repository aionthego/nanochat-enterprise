from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import os
import rustbpe

app = FastAPI(title="RustBPE Tokenizer Service")

# Initialize tokenizer (global state)
# In a real scenario, we might want to load a pre-trained model on startup
tokenizer = rustbpe.Tokenizer()

class TrainRequest(BaseModel):
    text: str
    vocab_size: int = 256 + 20 # Minimal default

class EncodeRequest(BaseModel):
    text: str

class DecodeRequest(BaseModel):
    ids: List[int]

@app.get("/health")
async def health():
    return {"status": "ok", "vocab_size": tokenizer.vocab_size}

@app.post("/train")
async def train(request: TrainRequest):
    try:
        # For simplicity, we train on the provided text string.
        # In a real app, this might read from a file path or stream.
        tokenizer.train_from_iterator([request.text], request.vocab_size)
        return {"message": "Training complete", "vocab_size": tokenizer.vocab_size}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/encode")
async def encode(request: EncodeRequest):
    try:
        ids = tokenizer.encode(request.text)
        return {"ids": ids}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/decode")
async def decode(request: DecodeRequest):
    try:
        text = tokenizer.decode(request.ids)
        return {"text": text}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Use 0.0.0.0 because this is running inside Docker
    uvicorn.run(app, host="0.0.0.0", port=8005)
