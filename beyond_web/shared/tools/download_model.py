"""Explicit model download at its recorded revision; no GPU required."""
import argparse,json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='Qwen/Qwen3.5-4B')
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    lock=json.loads((root/'configs/models.lock.json').read_text())
    if args.model not in lock:parser.error('Model is not in configs/models.lock.json')
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=args.model,revision=lock[args.model]['revision'],local_dir=args.destination,max_workers=2)


if __name__=='__main__':main()
