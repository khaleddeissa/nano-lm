"""Download a stage from the Hub:  python -m scripts.hub_sync download --repo user/nano-lm --stage pretrain --state"""
from __future__ import annotations

import argparse

from nano_lm.training import download_stage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--repo", required=True)
    d.add_argument("--stage", required=True, choices=["pretrain", "sft"])
    d.add_argument("--out", default="artifacts")
    d.add_argument("--state", action="store_true", help="also fetch optimizer state (to resume training)")
    d.add_argument("--fp16", action="store_true", help="fetch the fp16 export instead (finished stages only)")
    a = ap.parse_args()
    path = download_stage(a.repo, a.stage, a.out, training_state=a.state, fp16=a.fp16)
    print(f"downloaded -> {path}")


if __name__ == "__main__":
    main()
