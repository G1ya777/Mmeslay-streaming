#!/usr/bin/env python3
"""Download MUSAN (noise, music, speech; ~11 GB) and compute its features once.

  python prepare_musan.py --musan-dir musan --out-dir data_musan

Training mixes these into the clips on the fly, so clips are not modified.
Same steps as icefall's local/compute_fbank_musan.py.
"""

import argparse
import logging
from pathlib import Path

import torch
from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter, combine
from lhotse.recipes.musan import download_musan, prepare_musan


def longer_than_5s(cut):
    return cut.duration > 5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--musan-dir", type=Path, required=True,
                   help="has the music, noise and speech folders; downloaded if missing")  # fmt: skip
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-jobs", type=int, default=8)
    args = p.parse_args()

    out = args.out_dir / "musan_cuts.jsonl.gz"
    if out.is_file():
        logging.info(f"{out} already exists, nothing to do")
        return
    if not (args.musan_dir / "noise").is_dir():
        args.musan_dir = download_musan(args.musan_dir)
    parts = prepare_musan(args.musan_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cuts = (
        CutSet.from_manifests(recordings=combine(x["recordings"] for x in parts.values()))
        .cut_into_windows(10.0)
        .filter(longer_than_5s)
        .to_eager()
        .compute_and_store_features(
            extractor=Fbank(FbankConfig(num_mel_bins=80)),
            storage_path=str(args.out_dir / "musan_feats"),
            num_jobs=args.num_jobs,
            storage_type=LilcomChunkyWriter,
        )
    )
    cuts.to_file(out)
    logging.info(f"{len(cuts)} noise clips in {out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    main()
