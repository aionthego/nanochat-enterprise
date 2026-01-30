"""
Sample from the CPU-trained model.

Run as:
python -m model.src.nanochat.cpu_sample --prompt "Hello world"
"""

import os
import sys
import torch
import argparse

# Ensure we look in the local data directory for checkpoints
# This must be set before importing common/checkpoint_manager if they lazily init
os.environ["NANOCHAT_BASE_DIR"] = os.path.join(os.getcwd(), "data")

from .common import compute_init, print0
from .checkpoint_manager import load_model
from .tokenizer import get_tokenizer

def main():
    parser = argparse.ArgumentParser(description="Sample from trained model (CPU)")
    parser.add_argument("--prompt", type=str, default="The future of convertibles is", help="input prompt")
    parser.add_argument("--num_samples", type=int, default=1, help="number of samples to generate")
    parser.add_argument("--max_new_tokens", type=int, default=50, help="number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    parser.add_argument("--top_k", type=int, default=200, help="top-k sampling")
    parser.add_argument("--seed", type=int, default=1337, help="random seed")
    parser.add_argument("--model_tag", type=str, default=None, help="specific model tag (e.g. d1) or None for latest/largest")
    parser.add_argument("--step", type=int, default=None, help="specific step or None for latest")
    parser.add_argument("--device", type=str, default="cpu", help="device to run on")
    args = parser.parse_args()

    # Setup device
    device = torch.device(args.device)
    print0(f"Using device: {device}")

    # Load model
    print0("Loading model...")
    # "base" maps to base_checkpoints
    model, tokenizer, meta_data = load_model("base", device, phase="eval", model_tag=args.model_tag, step=args.step)
    print0("Model loaded.")

    # Encode prompt
    start_ids = tokenizer.encode(args.prompt, prepend="<|bos|>")
    
    # Generate
    model.eval()
    print0(f"\nPrompt: {args.prompt}")
    print0("-" * 40)
    
    for k in range(args.num_samples):
        # We need a fresh seed for each sample if we want diversity?
        # Actually gpt.py generate takes a seed. Let's increment it.
        this_seed = args.seed + k
        
        # Generator returns a generator object that yields tokens
        gen = model.generate(
            start_ids, 
            max_tokens=args.max_new_tokens, 
            temperature=args.temperature, 
            top_k=args.top_k, 
            seed=this_seed
        )
        
        print(f"Sample {k+1}: ", end="", flush=True)
        # Print the prompt first? No, generate usually yields *new* tokens.
        # But for clarity let's just print the raw text as it comes.
        # print(args.prompt, end="", flush=True) 
        
        # We need to decode incrementally or batch?
        # The generator yields integer tokens.
        # A simple approach is to collect them and decode at the end, 
        # or decode nicely if the tokenizer supports it.
        # Our tokenizer.decode expects a list of ints.
        
        output_ids = []
        for token in gen:
            output_ids.append(token)
            # Optional: print incremental decoding here if tokenizer supports it efficiently
            # For now, just print a dot or wait.
            # actually let's just collect all and decode at the end to be safe with utf-8 boundaries
            
        text = tokenizer.decode(output_ids)
        print(text)
        print("-" * 20)

if __name__ == "__main__":
    main()
