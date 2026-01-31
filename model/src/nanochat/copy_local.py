"""
Copy source data to local base_data directory.

Usage:
    python -m src.nanochat.copy_local --source_dir=/app/tinyshakespeare --filename=input.txt
"""

import os
import shutil
import argparse
from .common import get_base_dir


def main():
    parser = argparse.ArgumentParser(description="Copy source data to base_data directory")
    parser.add_argument("--source_dir", type=str, default=os.environ.get("SOURCE_OF_TRUTH", ""),
                        help="Source directory containing the file to copy")
    parser.add_argument("--filename", type=str, default="input.txt",
                        help="Name of the file to copy")
    args = parser.parse_args()

    base_dir = get_base_dir()
    source_path = os.path.join(args.source_dir, args.filename)
    target_dir = os.path.join(base_dir, "base_data")
    target_path = os.path.join(target_dir, args.filename)

    print(f"Source: {source_path}")
    print(f"Target: {target_path}")

    # Validate source exists
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source file not found: {source_path}")

    # Create target directory if it doesn't exist
    os.makedirs(target_dir, exist_ok=True)

    # Copy the file
    shutil.copy2(source_path, target_path)
    print(f"Successfully copied {args.filename} to {target_path}")


if __name__ == "__main__":
    main()
