#!/usr/bin/env python3
"""Measure WER/CER of the exported int8 model with sherpa-onnx, streaming the
audio in small pieces the way the Android app does.

  python evaluate_int8.py --model-dir android_model --cuts data/fbank/kab_cuts_test.jsonl.gz
"""

import argparse
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
from lhotse import load_manifest_lazy


def edits(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cuts", type=Path, default=Path("data/fbank/kab_cuts_test.jsonl.gz"))
    p.add_argument("--method", default="greedy_search",
                   choices=["greedy_search", "modified_beam_search"])  # fmt: skip
    p.add_argument("--limit", type=int, default=0, help="only the first N clips")
    p.add_argument("--show", type=int, default=10, help="print the first N results")
    p.add_argument("--lm", type=Path, help="lm.int8.onnx from train_lm.py")
    p.add_argument("--lm-scale", type=float, default=0.2, help="weight of the LM")
    p.add_argument("--tail-seconds", type=float, default=1.0,
                   help="silence added at the end; use 2 for a chunk size of 64")  # fmt: skip
    args = p.parse_args()
    lm = {}
    if args.lm:
        if args.method != "modified_beam_search":
            p.error("--lm needs --method modified_beam_search")
        if not args.lm.is_file():
            p.error(f"{args.lm} not found (use a full path)")
        lm = {"lm": str(args.lm), "lm_scale": args.lm_scale}

    d = args.model_dir
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.onnx"),
        joiner=str(d / "joiner.int8.onnx"),
        num_threads=2,
        decoding_method=args.method,
        **lm,
    )

    word_err = words = char_err = chars = soft_err = soft_words = 0
    audio_s = 0.0
    start = time.time()
    for n, cut in enumerate(load_manifest_lazy(args.cuts)):
        if args.limit and n >= args.limit:
            break
        samples = cut.load_audio()[0].astype(np.float32)
        audio_s += cut.duration
        samples = np.concatenate([samples, np.zeros(int(16000 * args.tail_seconds), np.float32)])  # flush the end
        stream = recognizer.create_stream()
        for i in range(0, len(samples), 1600):  # 100 ms at a time
            stream.accept_waveform(16000, samples[i : i + 1600])
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)

        ref = cut.supervisions[0].text
        hyp = " ".join(recognizer.get_result(stream).split())
        if n < args.show:
            print(f"REF {ref}\nHYP {hyp}\n")
        word_err += edits(ref.split(), hyp.split())
        words += len(ref.split())
        char_err += edits(ref, hyp)
        chars += len(ref)
        r, h = ref.replace("-", " ").split(), hyp.replace("-", " ").split()
        soft_err += edits(r, h)
        soft_words += len(r)

    if not words:
        raise SystemExit("No clips were evaluated")
    print(f"WER                      {100 * word_err / words:.2f}%")
    print(f"WER, hyphens as spaces   {100 * soft_err / soft_words:.2f}%")
    print(f"CER                      {100 * char_err / chars:.2f}%")
    print(f"Real-time factor here    {(time.time() - start) / audio_s:.3f}")


if __name__ == "__main__":
    main()
