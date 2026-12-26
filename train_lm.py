#!/usr/bin/env python3
"""Train a small LSTM language model for the Kabyle recognizer and export it for
sherpa-onnx (online recognizer, modified_beam_search, shallow fusion).

  D=work/icefall/egs/librispeech/ASR/data_huge
  python train_lm.py --train data_tatoeba/sentences.txt \
    --dev $D/fbank/kab_cuts_dev.jsonl.gz \
    --bpe-model $D/lang_bpe_250/bpe.model --out-dir lm_kab

--bpe-model must be the one the speech model was trained with. After each epoch
the model is scored on the dev sentences; the best epoch is kept, and training
stops when dev no longer improves.

Writes to --out-dir:
  lm.int8.onnx, lm.onnx   for sherpa-onnx (int8 is the one for the phone)
  best.pt                 PyTorch weights of the best epoch
  log.csv, report.json    scores per epoch; settings, versions and checksums
"""

import argparse
import copy
import csv
import gzip
import hashlib
import json
import logging
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn

from prepare_kabyle import normalize, sentence_key

PAD = -100


class LM(nn.Module):
    def __init__(self, vocab, dim, layers, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.rnn = nn.LSTM(dim, dim, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)  # fmt: skip
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dim, vocab)
        self.out.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, std=dim**-0.5)

    def forward(self, x, h0=None, c0=None):
        state = None if h0 is None else (h0, c0)
        y, (h, c) = self.rnn(self.drop(self.embed(x)), state)
        return self.out(self.drop(y)), h, c


class Step(nn.Module):
    """What sherpa-onnx calls: scores of the next token, and the new state."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, x, h0, c0):
        logits, h, c = self.lm(x, h0, c0)
        return logits[:, -1].log_softmax(-1), h, c


def read_sentences(path):
    opener = gzip.open if path.suffix == ".gz" else open
    texts = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if ".jsonl" in path.name:
                texts += [s["text"] for s in json.loads(line)["supervisions"]]
            else:
                texts.append(line)
    return [t for t in map(normalize, texts) if t]


def batches(sentences, size, rng=None):
    """Sentences of similar length together; order is random when rng is given."""
    order = list(range(len(sentences)))
    if rng:
        rng.shuffle(order)
    chunk = size * 50 if rng else max(len(order), 1)
    groups = []
    for i in range(0, len(order), chunk):
        part = sorted(order[i : i + chunk], key=lambda j: len(sentences[j]))
        groups += [part[k : k + size] for k in range(0, len(part), size)]
    if rng:
        rng.shuffle(groups)
    return groups


def collate(sentences, group, edge, device):
    longest = max(len(sentences[j]) for j in group) + 1
    x = np.zeros((len(group), longest), np.int64)
    y = np.full((len(group), longest), PAD, np.int64)
    for row, j in enumerate(group):
        ids = sentences[j]
        x[row, : len(ids) + 1] = [edge, *ids]
        y[row, : len(ids) + 1] = [*ids, edge]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def loss_sum(model, x, y):
    logits, _, _ = model(x)
    return nn.functional.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=PAD, reduction="sum"
    )


@torch.no_grad()
def evaluate(model, sentences, edge, device):
    """Average loss per token, end of sentence included."""
    model.eval()
    total = tokens = 0
    for group in batches(sentences, 256):
        x, y = collate(sentences, group, edge, device)
        total += loss_sum(model, x, y).item()
        tokens += (y != PAD).sum().item()
    return total / tokens


def export(model, out_dir, edge):
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    step = Step(copy.deepcopy(model).cpu().eval())
    layers, dim = step.lm.rnn.num_layers, step.lm.rnn.hidden_size
    zeros = torch.zeros(layers, 1, dim)
    path = out_dir / "lm.onnx"
    torch.onnx.export(
        step, (torch.tensor([[edge]]), zeros, zeros), str(path), opset_version=13,
        input_names=["x", "h0", "c0"], output_names=["log_softmax", "next_h0", "next_c0"],
        dynamic_axes={"x": {0: "N", 1: "L"}, "h0": {1: "N"}, "c0": {1: "N"},
                      "log_softmax": {0: "N"}, "next_h0": {1: "N"}, "next_c0": {1: "N"}},
    )  # fmt: skip
    m = onnx.load(str(path))
    for k, v in {
        "model_type": "rnnlm", "version": "1", "comment": "kabyle rnnlm with state",
        "sos_id": edge, "eos_id": edge, "vocab_size": step.lm.embed.num_embeddings,
        "num_layers": layers, "hidden_size": dim,
    }.items():  # fmt: skip
        item = m.metadata_props.add()
        item.key, item.value = k, str(v)
    onnx.save(m, str(path))
    quantize_dynamic(str(path), str(out_dir / "lm.int8.onnx"), weight_type=QuantType.QInt8)


def onnx_loss(path, sentences, edge):
    """Score sentences one token at a time, the way sherpa-onnx does."""
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = s.get_modelmeta().custom_metadata_map
    shape = (int(meta["num_layers"]), 1, int(meta["hidden_size"]))
    total = tokens = 0
    for ids in sentences:
        h = c = np.zeros(shape, np.float32)
        for cur, nxt in zip([edge, *ids], [*ids, edge]):
            p, h, c = s.run(None, {"x": np.array([[cur]]), "h0": h, "c0": c})
            total -= float(p.reshape(-1)[nxt])
            tokens += 1
    return total / tokens


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--train", type=Path, required=True, help="one sentence per line")
    p.add_argument("--dev", type=Path, required=True, help="lhotse cuts or plain text")
    p.add_argument("--bpe-model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("lm_kab"))
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch-size", type=int, default=256, help="sentences per batch")
    p.add_argument("--epochs", type=int, default=30, help="at most this many")
    p.add_argument("--patience", type=int, default=3,
                   help="stop after this many epochs without improvement")  # fmt: skip
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if (args.out_dir / "best.pt").exists():
        raise SystemExit(f"{args.out_dir} already has a model; choose another --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sp = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    edge, unk = sp.piece_to_id("<sos/eos>"), sp.unk_id()
    if edge == unk:
        raise SystemExit(f"{args.bpe_model} has no <sos/eos> token")

    train_text, dev_text = read_sentences(args.train), read_sentences(args.dev)
    held = {sentence_key(t) for t in dev_text}
    leaked = sum(sentence_key(t) in held for t in train_text)
    if leaked:
        raise SystemExit(f"{leaked} dev sentences are in {args.train}; filter them out first")
    train, dev = sp.encode(train_text), sp.encode(dev_text)
    known = [t for t in train if unk not in t]
    if len(known) < len(train):
        logging.warning(f"Skipped {len(train) - len(known)} sentences with unknown letters")
    train = known
    if not train or not dev:
        raise SystemExit("Need at least one train and one dev sentence")
    dev_words = sum(len(t.split()) for t in dev_text)
    dev_tokens = sum(map(len, dev)) + len(dev)
    logging.info(f"train: {len(train)} sentences, {sum(map(len, train))} tokens; "
                 f"dev: {len(dev)} sentences; device: {args.device}")  # fmt: skip

    model = LM(sp.get_piece_size(), args.dim, args.layers, args.dropout).to(args.device)
    logging.info(f"{sum(x.numel() for x in model.parameters()) / 1e6:.1f} M parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=0)
    rng = random.Random(args.seed)

    best, best_epoch, bad = math.inf, 0, 0
    with open(args.out_dir / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "lr", "train_loss", "dev_loss", "dev_perplexity"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            start, total, tokens = time.time(), 0.0, 0
            lr = optimizer.param_groups[0]["lr"]
            for group in batches(train, args.batch_size, rng):
                x, y = collate(train, group, edge, args.device)
                count = (y != PAD).sum().item()
                loss = loss_sum(model, x, y)
                optimizer.zero_grad()
                (loss / count).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total, tokens = total + loss.item(), tokens + count
            dev_loss = evaluate(model, dev, edge, args.device)
            log.writerow([epoch, lr, f"{total / tokens:.4f}", f"{dev_loss:.4f}",
                          f"{math.exp(dev_loss):.2f}"])  # fmt: skip
            f.flush()
            better = dev_loss < best
            logging.info(
                f"epoch {epoch}: train loss {total / tokens:.4f}, dev loss {dev_loss:.4f}, "
                f"dev perplexity {math.exp(dev_loss):.2f}{' *best*' if better else ''}, "
                f"{time.time() - start:.0f} s"
            )
            schedule.step(dev_loss)
            if better:
                best, best_epoch, bad = dev_loss, epoch, 0
                torch.save({"model": model.state_dict(), "dim": args.dim, "layers": args.layers,
                            "epoch": epoch}, args.out_dir / "best.pt")  # fmt: skip
            else:
                bad += 1
                if bad >= args.patience:
                    logging.info("No more improvement on dev, stopping")
                    break

    model.load_state_dict(
        torch.load(args.out_dir / "best.pt", map_location=args.device, weights_only=True)["model"]
    )
    export(model, args.out_dir, edge)
    sample = random.Random(0).sample(dev, min(100, len(dev)))
    check = {"pytorch": evaluate(model, sample, edge, args.device)}
    for name in ("lm.onnx", "lm.int8.onnx"):
        check[name] = onnx_loss(args.out_dir / name, sample, edge)
    logging.info("Loss on 100 dev sentences: "
                 + ", ".join(f"{k} {v:.4f}" for k, v in check.items()))  # fmt: skip
    if abs(check["lm.onnx"] - check["pytorch"]) > 0.01 or check["lm.int8.onnx"] > check["pytorch"] + 0.05:
        logging.warning("The exported model does not match PyTorch; do not use it")

    shutil.copy(__file__, args.out_dir / "train_lm.py")
    report = {
        "best_epoch": best_epoch, "dev_loss_per_token": best,
        "dev_perplexity_per_token": math.exp(best),
        "dev_perplexity_per_word": math.exp(best * dev_tokens / (dev_words + len(dev))),
        "export_check": check,
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sha256": {str(x): sha256(x) for x in (args.train, args.dev, args.bpe_model)},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "numpy": np.__version__},
    }  # fmt: skip
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    logging.info(f"Best epoch {best_epoch}, dev perplexity {math.exp(best):.2f} per token. "
                 f"For sherpa-onnx: {args.out_dir / 'lm.int8.onnx'}")  # fmt: skip


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
